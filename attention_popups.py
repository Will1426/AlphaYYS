"""Re-read short-lived Chinese soul plaques at source resolution and keep their actual boxes."""
from bisect import bisect_left
from collections import defaultdict
from math import ceil, floor

import cv2 as cv
import numpy as np
from attention_readouts import LocalReads, location
from attention_focus import extended_owner
from replay_viewport import map_game_point, normalized, rect_for
from replay_vision import upscale


def source_patch(frame,box,rect):
    height,width=frame.shape[:2]
    p,q=[map_game_point(x,rect,(width,height))["xy_source_px"] for x in (box[:2],box[2:])]
    x,y=max(0,floor(p[0])),max(0,floor(p[1]))
    r,b=min(width,ceil(q[0])),min(height,ceil(q[1]))
    return frame[y:b,x:r]


def read_popups(video,raw,report,db,hz=2):
    from rapidocr_onnxruntime import RapidOCR
    fps=raw["fps"]
    stride=max(1,min(3,round(fps*.08)))
    samples=raw["samples"]
    if not samples:return
    by_mid=defaultdict(list)
    for s in samples:by_mid[s["match_id"]].append(s)
    times={mid:[s["frame"] for s in seq] for mid,seq in by_mid.items()}
    def neighbours(n,mid):
        i=bisect_left(times[mid],n)
        pool=by_mid[mid][max(0,i-1):i+1]
        if not pool:return []
        nearest=min(pool,key=lambda s:abs(s["frame"]-n))
        return nearest["seats"] if abs(nearest["frame"]-n)<=raw["sample_step"] else []
    plan=defaultdict(list)
    for mid,first in raw["matches_opening"].items():
        for n in range(first,first+round(2.5*fps)+1,stride):plan[n].append((int(mid),True,None))
    for r in raw["reads"]:
        if r["kind"]!="soul" or r["channel"]=="icon":continue
        n=r["frame"]
        available=[k for k,ts in times.items() if ts[0]<=n<=ts[-1]]
        if len(available)!=1:continue
        mid=available[0]
        for f in range(n-round(.22*fps),n+round(.22*fps)+1,stride):
            if times[mid][0]<=f<=times[mid][-1]:plan[f].append((mid,r["opening"],r["box"]))
    if not plan:return
    model=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,rec_batch_num=32)
    reader=LocalReads(db,model.text_rec)
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise OSError(video)
    last=-1000
    count=0
    try:
        for n,entries in sorted(plan.items()):
            if n<0:continue
            if n-last>fps:cap.set(cv.CAP_PROP_POS_FRAMES,n)
            else:
                for _ in range(last+1,n):cap.grab()
            ok,image=cap.read()
            last=n
            if not ok:continue
            count+=1
            rect=rect_for(report["viewport"],round(n*hz/fps))
            frame=normalized(image,rect)
            mid=entries[0][0]
            seats=neighbours(n,mid)
            opening=any(x[1] for x in entries)
            boxes={tuple(x[2]) for x in entries if x[2]}
            if any(x[2] is None for x in entries):
                # Also inspect vertical and square plaques that a horizontal skill reader omits.
                crop=frame[45:429,45:805]
                factor=2
                polys,_=model.text_det(cv.resize(crop,None,fx=factor,fy=factor,interpolation=cv.INTER_CUBIC))
                for poly in (() if polys is None else polys):
                    x,y,w,h=cv.boundingRect(np.asarray(poly,dtype=np.float32)/factor)
                    if min(w,h)<5 or max(w,h)>152 or not .28<=w/h<=7:continue
                    boxes.add((max(0,x+43),max(0,y+43),min(852,x+w+47),min(480,y+h+47)))
            for box in boxes:
                seat=extended_owner(box,seats)
                if seat is None and not opening:continue
                patch=source_patch(image,box,rect)
                if not patch.size:continue
                h,w=patch.shape[:2]
                meta=location(n,seat,box,"source_popup_text",opening)
                reader.queue(upscale(patch),meta,frame)
                # Tight and padded crops protect a clipped last glyph. OCR variants
                # from the same native frame are never independent observations.
                x,y,r,b=box
                padded=(max(0,x-2),max(0,y-1),min(852,r+2),min(480,b+1))
                patch2=source_patch(image,padded,rect)
                if patch2.size:reader.queue(upscale(patch2),meta,frame)
                if h>=1.5*w:
                    for nchar in range(2,5):
                        if .65<=h/nchar/w<=1.35:
                            slices=np.array_split(patch,nchar,axis=0)
                            line=np.hstack([cv.resize(s,(32,32),interpolation=cv.INTER_CUBIC) for s in slices])
                            reader.pending.append((line,{**meta,"channel":"vertical_popup_text"}))
                if len(reader.pending)>=32:reader.flush()
    finally:cap.release()
    reader.flush()
    raw["reads"].extend(r for r in reader.observations if r["kind"]=="soul")
    raw["popup_rescans"]={"source_frames":count,"stride_native_frames":stride}
