"""Read gold lettering on the brown combat title plaque in a second UI theme."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from catalog import ROOT, DEFAULT_DB
from decision_catalog import ensure_catalog
from replay_analyze import atomic_text, cast_events, compact
from replay_viewport import read_frame
from replay_vision import cjk, upscale


def plaques(frame):
    ox,oy=45,46
    src=frame[oy:448,ox:801]
    hsv=cv.cvtColor(src,cv.COLOR_BGR2HSV)
    h,s,v=cv.split(hsv)
    ink=cv.inRange(hsv,(16,66,108),(43,255,255))
    ink &= cv.compare(cv.subtract(v,cv.blur(v,(9,7))),13,cv.CMP_GT)
    # Bound the lettering rather than the ornament; the plaque width varies with the name.
    linked=cv.morphologyEx(ink,cv.MORPH_CLOSE,np.ones((3,7),np.uint8))
    warm=cv.inRange(hsv,(1,32,22),(37,255,172))
    choices=[]
    for x,y,w,d,area in cv.connectedComponentsWithStats(linked)[2][1:]:
        if not (18<=w<=165 and 8<=d<=20 and w>d*1.35 and area>=.37*w*d):
            continue
        a,b=max(0,x-3),max(0,y-3)
        c,e=min(src.shape[1],x+w+3),min(src.shape[0],y+d+3)
        base=warm[b:e,a:c]
        if base.size==0:
            continue
        brown=float((base>0).mean())
        gold=float((ink[y:y+d,x:x+w]>0).mean())
        if brown>=.49 and gold>=.16:
            choices.append((brown+.35*gold,(int(ox+a),int(oy+b),int(ox+c),int(oy+e))))
    projected=ornament_pairs(src,warm,ink,ox,oy)
    return list(dict.fromkeys([box for _,box in projected[:4]]+
                              [box for _,box in sorted(choices,reverse=True)[:6]]))


@lru_cache(maxsize=1)
def ends():
    path=ROOT/"data"/"title-caps.npz"
    if not path.is_file():
        return ()
    with np.load(path) as refs:
        return refs["left"],refs["right"]


def ornament_pairs(src,warm,ink,ox,oy):
    refs=ends()
    if not refs:
        return []
    gray=cv.cvtColor(src,cv.COLOR_BGR2GRAY)
    left,right=(cv.matchTemplate(gray,e,cv.TM_CCOEFF_NORMED) for e in refs)
    ys,xs=np.where((left>=.45)&(left==cv.dilate(left,np.ones((5,7),np.uint8))))
    results=[]
    for y,x in zip(ys,xs):
        lower=x+49;upper=min(right.shape[1],x+164)
        if lower>=upper:
            continue
        strip=right[max(0,y-1):y+2,lower:upper]
        _,score,_,(dx,dy)=cv.minMaxLoc(strip)
        if score<.44 or score+left[y,x]<1.03:
            continue
        end=lower+dx
        b,e=y+1,y+22
        a,c=x+11,end+2
        brown=float((warm[b:e,a:c]>0).mean())
        yellow=float((ink[b:e,a:c]>0).mean())
        if brown>=.43 and .055<=yellow<=.49:
            results.append((float(left[y,x])+score+brown+.5*yellow,
                            (int(ox+a),int(oy+b-1),int(ox+c),int(oy+e+1))))
    return sorted(results,reverse=True)


def action_dictionary(db, *, read_only=False):
    if not read_only:
        ensure_catalog(db)
    entries=defaultdict(list)
    with closing(sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro",uri=True)) as cx:
        rows=cx.execute("SELECT s.name,c.name,s.kind,s.effect FROM skill s JOIN shikigami c ON c.id=s.character_id")
        for title,owner,kind,effect in rows:
            entries[cjk(title)].append((title,owner,kind,None))
            for name in re.findall(r"替换为[『「]([^』」]{2,12})[』」]",effect):
                entries[cjk(name)].append((name,owner,kind,title))
            for name in re.findall(r"开启[『「]([^』」]{2,12})[』」]幻境",effect):
                entries[cjk(name)].append((name,owner,"幻境触发",title))
        # The bound decision table already includes applicable sourced overrides.
        # Reading a global title supplement here could resurrect a later patch.
        own=cx.execute("""SELECT s.name,s.owner,s.kind,s.base_name FROM decision_skill s
            JOIN decision_unit u ON u.name=s.owner WHERE s.availability NOT IN ('granted','summon')""")
        for title,owner,kind,base in own:
            item=(title,owner,kind,base)
            if item not in entries[cjk(title)]:entries[cjk(title)].append(item)
        for (name,) in cx.execute("SELECT DISTINCT name FROM soul WHERE name IS NOT NULL"):
            entries[cjk(name)].append((name,None,"御魂",None))
    return entries


def add_plaques(frames,out,db=DEFAULT_DB,workers=4):
    meta=json.loads((out/"summary.json").read_text("utf-8"))
    hz=meta["video"]["sample_hz"]
    viewport=meta["video"]["viewport"]
    measured=[json.loads(s) for s in (out/"measurements.jsonl").read_text("utf-8").splitlines()]
    labels=[json.loads(s) for s in (out/"labels.jsonl").read_text("utf-8").splitlines()]
    labels=[e for e in labels if e.get("method")!="gold_plaque_ocr"]
    dictionary=action_dictionary(db)
    points=defaultdict(list)
    rec=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1,rec_batch_num=16)
    ocr_images=[]
    positions=[]

    def consume():
        if not positions:
            return
        for (i,box),(raw,score) in zip(positions,rec.text_rec(ocr_images)[0]):
            clean=cjk(raw)
            if len(clean)<2 or score<(.91 if len(clean)==2 else .81) or not re.fullmatch(r"[\u3400-\u9fff·・•‧\s]+",raw):
                continue
            if clean not in dictionary:
                continue
            points[clean].append((i/hz,{"title_box":list(box),"xy":list(box[:2]),
                                       "score":round(float(score),3),"raw_title":raw}))
        positions.clear()
        ocr_images.clear()

    def crop(i):
        f=read_frame(frames,i,viewport)
        return [(i,box,upscale(f[box[1]:box[3],box[0]:box[2]])) for box in plaques(f)]

    todo=[r["i"] for r in measured if r["scene"]=="battle"]
    cv.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Keep image memory bounded even when OCR is slower than detection.
        for start in range(0,len(todo),96):
            for crops in pool.map(crop,todo[start:start+96]):
                for i,box,patch in crops:
                    positions.append((i,box));ocr_images.append(patch)
                    if len(positions)>=64:
                        consume()
        consume()
    existing=[e for e in labels if e["type"]=="skill"]
    for clean,observations in points.items():
        candidates=dictionary[clean]
        kinds={"soul_trigger" if item[2]=="御魂" else "skill" for item in candidates}
        title,_,kind,base=candidates[0]
        for e in cast_events(observations,hz):
            if e["score"]<.92 and e["samples"]<2:
                continue
            nearby=next((v for v in existing if cjk(v.get("name") or "")==clean and
                         v["start_s"]<=e["end_s"]+.05 and e["start_s"]<=v["end_s"]+.05 and
                         np.linalg.norm(np.array(v["xy"])-e["xy"])<48),None)
            if nearby:
                continue
            e.update(type=next(iter(kinds)) if len(kinds)==1 else "ambiguous_title",
                     name=title,display_kind=kind,method="gold_plaque_ocr",
                     owner_forms=sorted({r[1] for r in candidates if r[1]}),selected_target=None,target_candidate=None)
            if base:
                e["base_skill"]=base
            labels.append(e)
    labels.sort(key=lambda e:e.get("time_s",e.get("start_s")))
    atomic_text(out/"labels.jsonl",compact(labels))
