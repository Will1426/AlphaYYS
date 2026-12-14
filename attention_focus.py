"""Native-frame text and seat verification at opening, cast and response times."""
from bisect import bisect_right
from collections import defaultdict
from math import dist

import cv2 as cv
import numpy as np

from arena_seats import enemy_avatar_boxes, in_player_avatar, visible_bands
from attention_clock import pair_panels
from attention_readouts import LocalReads, Seats, location, owner_at
from replay_viewport import normalized, rect_for
from replay_vision import upscale
from equipment_icons import status_tile_at


def register(seats,snapshot):
    """Recover a single visible camp from at least two separated, same-view anchors."""
    known=snapshot.get("slots",())
    for side in ("ally","enemy"):
        rows=[r for r in seats if r["side"]==side and not r.get("projected")]
        ref=[s for s in known if s["side"]==side and s.get("bar_xy") and s.get("hp_anchor_observed")]
        if len(rows)<2 or len(ref)<2:continue
        points=np.array([r["xy"] for r in rows])
        anchors=np.array([s["bar_xy"] for s in ref])+np.array([33,2])
        dif=points[:,None,:]-anchors
        shifts=[(0,0)]+[tuple(d) for d in dif.reshape(-1,2) if abs(d[0])<=32 and abs(d[1])<=24]
        def fit(delta):
            dd=np.linalg.norm(dif-delta,axis=2)
            pairs=[]
            for i,ds in enumerate(dd):
                j=int(ds.argmin())
                if ds[j]<=11 and (np.sort(ds)[1]-ds[j]>=9) and np.argmin(dd[:,j])==i:
                    pairs.append((i,j))
            return pairs,sum(float(dd[i,j]) for i,j in pairs)+.35*np.linalg.norm(delta)
        models=[fit(shift) for shift in shifts]
        pairs,cost=min(models,key=lambda m:(-len(m[0]),m[1]))
        if len(pairs)<2 or max(dist(points[i],points[k]) for i,_ in pairs for k,_ in pairs)<48:continue
        alternatives=[dict(p) for p,c in models if len(p)==len(pairs) and c<=cost+6]
        for i,j in pairs:
            s=ref[j]
            if any(m.get(i)!=j for m in alternatives):continue
            if rows[i]["view"] not in (None,s.get("camera_view")) and len(pairs)<3:continue
            for other in rows:
                if other is not rows[i] and other["slot_id"]==s["slot_id"]:
                    other.update(slot_id=None,unit=None,registered=False)
            rows[i].update(slot_id=s["slot_id"],unit=s.get("unit"),generation=s.get("generation"),
                           name_source=s.get("name_source"),registered=True,view=s.get("camera_view"))


def extended_owner(box,seats):
    direct=owner_at(box,seats)
    if direct:return direct
    cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
    candidates=[(abs(cx-s["xy"][0])+.22*abs(cy-s["xy"][1]-48),i) for i,s in enumerate(seats)
                if abs(cx-s["xy"][0])<=42 and -40<=cy-s["xy"][1]<=100]
    candidates.sort()
    if candidates and (len(candidates)==1 or candidates[1][0]-candidates[0][0]>18):
        return seats[candidates[0][1]]
    return None


def native_focus(video,raw,report,db,history,hz=2):
    from rapidocr_onnxruntime import RapidOCR
    fps=raw["fps"]
    samples={s["frame"]:s for s in raw["samples"]}
    history_times=[s for s,m in history]
    def snapshot(f,mid):
        i=bisect_right(history_times,f/fps)-1
        return history[i][1] if i>=0 and history[i][1]["match_id"]==mid else {}
    for f,s in samples.items():register(s["seats"],snapshot(f,s["match_id"]))
    plans={}
    stride=max(1,min(3,round(fps*.09)))
    for mid,first in raw["matches_opening"].items():
        for n in range(first,first+round(2.5*fps)+1,stride):
            plans[n]=(int(mid),True,True,first)
    paired=pair_panels(raw["turns"],report["events"],fps)
    for j,t in enumerate(raw["turns"]):
        a,b=t["start_frame"],t["end_frame"]
        manual=paired.get(j,[])
        if t.get("manual_frame") is not None:
            f=t["manual_frame"]
        elif len(manual)==1:
            f=round(report["events"][manual[0]]["time_s"]*fps)
        else:
            # The current portrait can be held through a long input wait. Refine the observed
            # onset rather than assuming the animation occupies the first seconds of the turn.
            cues=[r["frame"] for r in raw["reads"] if a<=r["frame"]<b and r.get("kind")=="skill"
                  and not r.get("opening") and r.get("score",0)>=.80]
            f=max(a,min(cues)-round(.35*fps)) if cues else a
        pre={f-round(offset*fps) for offset in (.25,.14,.05)} if manual else set()
        for n in sorted(pre|set(range(f,min(b,f+round(2.5*fps)+1),stride))):
            if a<=n<b and n not in plans:plans[n]=(t["match_id"],False,n>=f,a)
    if not plans:return
    ocr=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,rec_batch_num=32)
    reader=LocalReads(db,ocr.text_rec)
    geo=Seats()
    last_mid=None
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise OSError(video)
    last=-2
    prior_turn=None
    previous_beam=None
    baseline=None
    try:
        for n,(mid,opening,read_text,turn_start) in sorted(plans.items()):
            if n-last>round(1.2*fps) or last<0:cap.set(cv.CAP_PROP_POS_FRAMES,n)
            else:
                for _ in range(last+1,n):cap.grab()
            ok,frame=cap.read()
            last=n
            if not ok:continue
            image=normalized(frame,rect_for(report["viewport"],round(n*hz/fps)))
            if prior_turn!=(mid,turn_start):
                baseline=image
                prior_turn=(mid,turn_start)
            if last_mid!=mid:geo=Seats()
            last_mid=mid
            snap=snapshot(n,mid)
            bands=visible_bands(image)
            seats=geo.read(image,bands,snap,n/fps)
            register(seats,snap)
            state=samples.setdefault(n,{"frame":n,"match_id":mid,"rail":[],"orbs":None})
            source=[{k:v for k,v in s.items() if k!="_icons"} for s in seats]
            state["seats"]=source
            from equipment_icons import beam_seat
            if previous_beam and previous_beam[0]==turn_start and n-previous_beam[1]<=stride:
                beam=beam_seat(previous_beam[2],image,source)
                if beam:state["target_beam"]=beam
            previous_beam=(turn_start,n,image)
            if not read_text:continue
            if not seats and not opening:continue
            # Dense OCR of the changing seat-local plaques and number boxes
            # complements the wider detector, including the full enemy window.
            reader.sample(n,image,seats,opening,fps)
            if (n-turn_start)//stride%4!=0:continue
            if opening or not seats:
                x,y,r,b=48,53,800,430
            else:
                x=max(40,min(s["xy"][0] for s in seats)-62)
                y=max(40,min(s["xy"][1] for s in seats)-48)
                r=min(803,max(s["xy"][0] for s in seats)+68)
                b=min(440,max(s["xy"][1] for s in seats)+94)
            if r<=x or b<=y:continue
            reader.scans.append(n)
            roi=image[y:b,x:r]
            scale=1.35
            polygons,_=ocr.text_det(cv.resize(roi,None,fx=scale,fy=scale))
            avatars=enemy_avatar_boxes(bands["enemy"])
            bar_starts=[bar for group in bands.values() for bar in group]
            for poly in (() if polygons is None else polygons):
                ix,iy,w,h=cv.boundingRect(np.asarray(poly,dtype=np.float32)/scale)
                if not (5<=h<=36 and 10<=w<=180 and w>=.90*h):continue
                box=(max(0,x+ix-2),max(0,y+iy-2),min(852,x+ix+w+2),min(480,y+iy+h+2))
                if in_player_avatar(box,avatars) or status_tile_at(image,box,bar_starts):continue
                seat=extended_owner(box,seats)
                if seat is None and not opening:continue
                a0,b0,a1,b1=box
                if not opening and baseline is not image:
                    origin=baseline[max(0,b0-2):min(480,b1+2),max(0,a0-2):min(852,a1+2)]
                    current=image[b0:b1,a0:a1]
                    if cv.matchTemplate(origin,current,cv.TM_CCOEFF_NORMED).max()>.92:continue
                m=location(n,seat,box,"localized_text_detector",opening)
                reader.queue(upscale(image[b0:b1,a0:a1]),m,image)
                if len(reader.pending)>=32:reader.flush()
    finally:cap.release()
    reader.flush()
    raw["samples"]=sorted(samples.values(),key=lambda s:s["frame"])
    raw["scans"]=sorted(set(raw["scans"])|set(reader.scans))
    raw["reads"].extend(reader.observations)
    raw["dense_scan"]={"stride_native_frames":stride,"opening_seconds":2.5,"response_seconds":2.5,
                       "planned_frames":len(plans),"ocr_frames":len(set(reader.scans))}
