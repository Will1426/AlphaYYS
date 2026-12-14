"""Annotate sampled game footage using the catalog and a calibrated 16:9 UI profile."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
import re
from pathlib import Path
import sqlite3
import tempfile

import cv2 as cv
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from catalog import DEFAULT_DB, ROOT
from decision_catalog import DecisionCatalog
from draft_nameplates import Nameplates
from replay_viewport import detect_viewport, read_frame
from replay_vision import captions, cjk, name_strips, pointer_candidate, read_gear, read_name, screen_state, search, upscale


def atomic_text(path, text):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,mode="w",encoding="utf-8",delete=False) as stream:
        stream.write(text)
    os.replace(stream.name,path)


def compact(rows):
    return "".join(json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n" for x in rows)


def find_events(points, gap):
    spans=[]
    for t,value in sorted(points,key=lambda p:p[0]):
        if spans and t-spans[-1]["end_s"]<=gap:
            spans[-1]["end_s"]=t
            spans[-1]["samples"]+=1
            if value.get("score",0)>spans[-1].get("score",0):
                spans[-1].update(value)
        else:
            spans.append({"start_s":t,"end_s":t,"samples":1,**value})
    return spans


def cast_events(points, hz):
    """Keep two actors using the same skill apart, including simultaneous captions."""
    tracks=[]
    for t,ob in sorted(points,key=lambda p:p[0]):
        anchor=ob["xy"]
        near=[e for e in reversed(tracks) if t-e["end_s"]<=min(.8,1.5/hz)+1e-5
              and np.hypot(anchor[0]-e["xy"][0],anchor[1]-e["xy"][1])<52]
        index=round(t*hz)
        if near:
            event=min(near,key=lambda e:np.hypot(anchor[0]-e["xy"][0],anchor[1]-e["xy"][1]))
            if index!=event["caption_frames"][-1]:
                event["caption_frames"].append(index)
            event["end_s"]=t
            event["samples"]=len(event["caption_frames"])
            if ob["score"]>event["score"]:
                event.update(ob)
        else:
            tracks.append({"start_s":t,"end_s":t,"samples":1,"caption_frames":[index],**ob})
    return tracks


def run(frames, out, db=DEFAULT_DB, workers=5):
    meta=json.loads((frames/"frames.json").read_text("utf-8"))
    hz=meta["sample_hz"]; total=meta["frames"]
    templates=dict(np.load(ROOT/"data"/"replay-ui.npz",allow_pickle=False))
    with np.load(ROOT/"data"/"viewport-anchors.npz",allow_pickle=False) as extra:
        templates.update(extra)
    meta["viewport"] = detect_viewport(frames, total)
    rect = meta["viewport"]
    conn=sqlite3.connect(db)
    revision=conn.execute("SELECT sha FROM active").fetchone()[0]
    catalog=DecisionCatalog(db)
    names={n for n,row in catalog.units.items() if row["role"]=="shikigami"}
    skill_owners=defaultdict(set)
    for owner,skills in catalog.skills.items():
        for skill in skills:
            skill_owners[cjk(skill['name'])].add((skill['name'],owner))
    souls=conn.execute("SELECT name,effect_text FROM soul WHERE effect_pieces=4").fetchall()
    conn.close()
    cv.setNumThreads(1)

    def load(i):
        if not 0<=i<total: return None
        return read_frame(frames, i, rect)

    def measure(i):
        f=load(i); kind,hud=screen_state(f,templates)
        record={"i":i,"scene":kind}
        if kind=="battle":
            record["hud"]=hud
            skin=search(f,templates["costume"],(624,85,837,278),.77)
            if skin:record["skin_score"]=skin[2]
            cast=search(f,templates["cast"],(125,91,735,383),.82)
            if cast:record["cast_match"]=cast
            boxes=captions(f,hud["bars"])
            if boxes:record["caption_boxes"]=boxes
        return record

    out.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        measured=list(pool.map(measure,range(total)))
    print("Visual scan",dict(Counter(x["scene"] for x in measured)),flush=True)
    atomic_text(out/"measurements.jsonl",compact(measured))
    ocr=RapidOCR(intra_op_num_threads=3,inter_op_num_threads=1,rec_batch_num=12)

    def recognize(crops):
        return ocr.text_rec(crops)[0]

    rows=[];groups=defaultdict(list)
    name_cache={}; gear_cache={}
    nameplates = Nameplates(ocr.text_rec,names)
    def signature(img):
        # Same text region over consecutive frames is common in paused menus.
        small=cv.resize(img,(16,24),interpolation=cv.INTER_AREA)
        return (cv.cvtColor(small,cv.COLOR_BGR2GRAY)//20).tobytes()
    def name_at(f,x,mode,y1,y2):
        key=(mode,signature(f[y1:y2,x-11:x+12]))
        if key not in name_cache:
            name_cache[key]=read_name(recognize,name_strips(f,x,mode),names)
        return name_cache[key]

    for row in measured:
        i=row["i"];t=i/hz;kind=row["scene"]
        if "skin_score" in row:
            groups[("costume","鬼王酒吞童子","无妄如执")].append((t,{"score":row["skin_score"],"method":"battle_cut_in_template"}))
        if "cast_match" in row:
            x,y,s=row["cast_match"]
            groups[("skill","焚天","")].append((t,{"score":s,"method":"caption_template","xy":[x,y],
                                                "title_box":[x,y,x+34,y+18]}))
        if kind in ("gear","detail"):
            if i%hz:continue
            f=load(i)
            x,y1,y2=(38,88,249) if kind=="gear" else (81,137,267)
            if kind == "gear":
                panel = f[270:381,466:744]
                paper = (panel.min(axis=2) > 120) & (panel[:,:,2] >= panel[:,:,0])
                if paper.mean() < .57:
                    continue
            patch=f[260:424,468:748] if kind=="gear" else f[68:204,624:771]
            key=(kind,signature(patch))
            if key not in gear_cache:gear_cache[key]=read_gear(f,kind,recognize,souls)
            data=gear_cache[key]
            if len(data["attributes"])>=2 or data["four_piece_set"]:
                owner=name_at(f,x,kind,y1,y2)
                rows.append({"time_s":t,"type":"gear","form":owner["name"] if owner else None,**data})
        elif kind=="draft" and i%hz==0:
            f=load(i)
            for side,result in nameplates.read_frame(f).items():
                rows.append({"time_s":t,"type":"draft_name","side":side,**result})
    print("Panels and visible nameplates",len(rows),flush=True)

    batch=[];owners=[];caption_cache={}
    def consume():
        if not batch:return
        for (idx,key,xy),(raw,sc) in zip(owners,recognize(batch)):
            caption_cache[key]=(raw,float(sc))
            record_caption(idx,xy,raw,float(sc))
        batch.clear();owners.clear()
    def record_caption(idx,box,raw,sc):
        clean=cjk(raw)
        if len(clean)<2 or clean not in skill_owners or sc<.88 or not re.fullmatch(r"[\u3400-\u9fff·・•‧\s]+",raw):
            return
        t=idx/hz
        for title in {p[0] for p in skill_owners[clean]}:
            groups[("skill",title,"")].append((t,{"score":round(sc,3),"method":"caption_ocr","xy":box[:2],
                                                 "title_box":box,"raw_title":raw}))

    for row in measured:
        boxes=row.get("caption_boxes",[])
        if not boxes:continue
        idx=row["i"];f=load(idx)
        for x,y,x2,y2 in boxes:
            patch=f[y:y2,x:x2]
            key=signature(patch)
            if key in caption_cache:
                raw,sc=caption_cache[key];record_caption(idx,[x,y,x2,y2],raw,sc)
            else:
                batch.append(upscale(patch));owners.append((idx,key,[x,y,x2,y2]))
            if len(batch)>=96:consume()
    consume()
    cached=lru_cache(maxsize=12)(load)
    for (kind,name,variant),points in groups.items():
        events=cast_events(points,hz) if kind=="skill" else find_events(points,1/hz+.01)
        for event in events:
            event.update(type=kind,name=name)
            if kind=="skill":
                event["owner_forms"]=sorted({o for _,o in skill_owners[cjk(name)]})
                event["target_candidate"]=pointer_candidate(cached,round(event["start_s"]*hz),templates)
                event["selected_target"]=None
            else:
                event["skin"]=variant
            rows.append(event)
    rows.sort(key=lambda x:x.get("time_s",x.get("start_s",0)))
    atomic_text(out/"labels.jsonl",compact(rows))
    summary={"catalog_revision":revision,"video":meta,"nameplate_method":"localized_vertical_ocr","scene_samples":dict(Counter(m["scene"] for m in measured)),
             "labels":dict(Counter(x["type"] for x in rows)),
             "distinct_draft_names":sorted({x["name"] for x in rows if x["type"]=="draft_name"}),
             "skill_counts":dict(Counter(x["name"] for x in rows if x["type"]=="skill")),
             "target_candidates":sum(bool(x.get("target_candidate")) for x in rows),
             "resolved_targets":sum(x.get("selected_target") is not None for x in rows)}
    atomic_text(out/"summary.json",json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--db",type=Path,default=DEFAULT_DB)
    parser.add_argument("--workers",type=int,default=5)
    opt=parser.parse_args()
    run(opt.frames,opt.out,opt.db,opt.workers)
