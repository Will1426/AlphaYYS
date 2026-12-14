"""Resolve ambiguous skill captions and inspect target-selection cues at native frame rate."""
from collections import Counter, defaultdict
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sqlite3
from contextlib import closing

import cv2 as cv
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from catalog import ROOT, DEFAULT_DB
from draft_nameplates import fill_missing
from replay_actions import SelectionReader, bind_target_names, title_actor
from replay_analyze import atomic_text, compact
from replay_viewport import FULL, read_frame, rect_for
from replay_vision import cjk, name_strips, read_name, read_gear, upscale


def refine_gear(measured, frames, hz, engine, cx, rect=FULL):
    names={x[0] for x in cx.execute("SELECT name FROM shikigami")}
    souls=cx.execute("SELECT name,effect_text FROM soul WHERE effect_pieces=4").fetchall()
    output=[]
    for r in measured:
        i,k=r["i"],r["scene"]
        if k not in ("detail","gear") or i%hz:continue
        frame=read_frame(frames, i, rect)
        data=read_gear(frame,k,engine,souls)
        if not data.get("four_piece_set") and len(data["attributes"])<2:continue
        actor=read_name(engine,name_strips(frame,38 if k=="gear" else 81,k),names)
        output.append({"type":"gear","time_s":i/hz,"form":actor["name"] if actor else None,**data})
    return output


def refine_title(event, measured, frames, hz, engine, cx, rect=FULL):
    if event["method"]!="caption_template":return
    short=event["name"]
    # Only explicit, named replacement abilities in the rules are alternatives.
    words=set()
    for (effect,) in cx.execute("SELECT effect FROM skill WHERE name=?",(short,)):
        words.update(w for w in re.findall(r"替换为[『「【]([^』」】]+)[』」】]",effect)
                     if w.endswith(short) and w!=short)
    if not words:return
    extended=[]
    for i in range(round(event["start_s"]*hz),round(event["end_s"]*hz)+1):
        match=measured[i].get("cast_match")
        if not match:continue
        x,y=match[:2];f=read_frame(frames, i, rect)
        for raw,sc in engine([upscale(f[max(0,y-1):y+20,max(0,x-w):x+37]) for w in (26,34,42)]):
            if len(cjk(raw))>=len(short)+2 and sc>=.32:extended.append(cjk(raw))
    if len(extended)>=2:
        compatible=[w for w in sorted(words) if any(len(w)==len(s) and w[-1]==s[-1] and
                     any(c in s[:-len(short)] for c in w[:-len(short)]) for s in extended)]
        event["wide_caption_ocr"]=extended
        if len(compatible)==1:
            event["name"]=compatible[0]
            event["base_skill"]=short
            event["method"]="caption_template_and_replacement_text"
        else:
            event["possible_skill_names"]=[short,*sorted(words)]
            event["name"]=None
            event["method"]="ambiguous_caption"


def finish(frames,video,out,db=DEFAULT_DB,refresh_gear=False):
    measured=[json.loads(x) for x in (out/"measurements.jsonl").read_text("utf-8").splitlines()]
    labels=[json.loads(x) for x in (out/"labels.jsonl").read_text("utf-8").splitlines()]
    stats=json.loads((out/"summary.json").read_text("utf-8"))
    hz=stats["video"]["sample_hz"]
    rect=stats["video"].get("viewport", FULL)
    if stats.get("nameplate_method")!="localized_vertical_ocr":
        labels=[e for e in labels if e.get("type")!="draft_name" or e.get("method")=="localized_vertical_ocr"]
        fill_missing(labels, measured, frames, hz, rect, db=db)
        stats.pop("nameplate_templates",None)
        stats["nameplate_method"]="localized_vertical_ocr"
    ocr=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
    engine=lambda crops:ocr.text_rec(crops)[0]
    with closing(sqlite3.connect(db)) as cx:
        if refresh_gear:
            labels=[e for e in labels if e["type"]!="gear"]+refine_gear(measured,frames,hz,engine,cx,rect)
        with np.load(ROOT/"data"/"replay-ui.npz") as ui,np.load(ROOT/"data"/"target-rings.npz") as rings:
            reader=SelectionReader(ui,rings)
        catalog_scopes=defaultdict(set)
        if cx.execute("SELECT 1 FROM sqlite_master WHERE name='decision_skill'").fetchone():
            for owner, name, scope in cx.execute("SELECT owner,name,scope FROM decision_skill"):
                catalog_scopes[owner,name].add(scope)
                catalog_scopes[None,name].add(scope)
        casts=[e for e in labels if e["type"]=="skill"]
        cut_ins=[e for e in labels if e["type"]=="costume" and e.get("side")=="cut_in"]
        decisions=defaultdict(list)
        todo=[]
        for e in casts:
            refine_title(e,measured,frames,hz,engine,cx,rect)
            match=e.get("base_skill") or e.get("name")
            e["skill_kinds"]=[r[0] for r in cx.execute("SELECT DISTINCT kind FROM skill WHERE name=?",(match,))]
            e["actor"]=title_actor(e,cut_ins)
            owner=(e.get("actor") or {}).get("name")
            scopes=catalog_scopes.get((owner,e.get("name")),set())
            e["selection_scope"]=next(iter(scopes)) if len(scopes)==1 else None
            e["target_candidate"]=None
            e["selected_target"]=None
            if not e["skill_kinds"] and e.get("display_kind"):
                e["skill_kinds"]=[e["display_kind"]]
            if e["skill_kinds"]==["被动"] or e.get("display_kind")=="幻境触发" or not e.get("name"):
                e["target_candidate"]=None
                continue
            todo.append(e)

        def review(block):
            found=[]
            cap=cv.VideoCapture(str(video),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
            try:
                if not cap.isOpened():raise IOError("Native recording unavailable for target review")
                fps=cap.get(cv.CAP_PROP_FPS)
                for e in block:
                    viewport=rect_for(rect,round(e["start_s"]*hz))
                    selection=reader.select(cap,e["start_s"],viewport,selection_scope=e["selection_scope"])
                    if selection:
                        found.append((e,selection,fps))
            finally:
                cap.release()
            return found

        from replay_gpu import analysis_workers
        with ThreadPoolExecutor(max_workers=analysis_workers(4)) as pool:
            block_size=max(1,(len(todo)+3)//4)
            blocks=[todo[i:i+block_size] for i in range(0,len(todo),block_size)]
            for e,selection,fps in (item for job in pool.map(review,blocks) for item in job):
                if selection and selection["state"]=="position":
                    decisions[round(selection["time_s"]*fps)].append((e,selection))
                elif selection:
                    e["target_candidate"]=selection
        # Two overlapping titles can follow the same selection, e.g. a chained action.
        # A single visible input must not be credited to both.
        seen=[]
        for index,bucket in sorted(decisions.items()):
            if seen and index-seen[-1][0]<=3:
                seen[-1][1].extend(bucket)
            else:
                seen.append((index,bucket))
        for _,bucket in seen:
            for e,selection in bucket:
                if len(bucket)==1:
                    e["selected_target"]=selection
                    e["target_candidate"]=None
                else:
                    e["target_candidate"]={**selection,"state":"candidate","ambiguity":"overlapping_titles"}
        load=lru_cache(maxsize=24)(lambda i:read_frame(frames,i,rect))
        bind_target_names(casts,measured,hz,load)
    labels.sort(key=lambda e:e.get("time_s",e.get("start_s")))
    atomic_text(out/"labels.jsonl",compact(labels))
    stats["labels"]=dict(Counter(e["type"] for e in labels))
    stats["distinct_draft_names"]=sorted({e["name"] for e in labels if e["type"]=="draft_name"})
    stats["skill_counts"]=dict(Counter(e["name"] for e in labels if e["type"]=="skill" and e["name"]))
    stats["target_candidates"]=sum(bool(e.get("target_candidate")) for e in labels)
    stats["named_actors"]=sum(bool(e.get("actor")) for e in casts)
    stats["actor_evidence"]=dict(Counter(e["actor"]["method"] for e in casts if e.get("actor")))
    stats["position_targets"]=sum(bool(e.get("selected_target")) for e in casts)
    stats["resolved_targets"]=sum(bool((e.get("selected_target") or {}).get("target_name")) for e in casts)
    atomic_text(out/"summary.json",json.dumps(stats,ensure_ascii=False,indent=2))
