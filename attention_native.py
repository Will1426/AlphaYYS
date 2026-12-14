"""Validate the clock, the battle opening and pre-cast HUD directly against source frames."""
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

import arena_motion
from arena_seats import track_bands
from cast_lifecycle import native_hud, rigid_bar_shift
from attention_clock import RailClock, rail_sample, reconcile_clock
from attention_readouts import LocalReads, Seats, location, owner_at
from replay_titles import action_dictionary
from replay_vision import cjk
from battle_hud import orb_counter
from catalog import ROOT
from decision_viewport import panel_strength
from match_tracker import IconIndex
from replay_viewport import normalized, rect_for
from replay_vision import legacy_scene


def refine_clock(video,raw,report,db,history,viewport_hz=2):
    from rapidocr_onnxruntime import RapidOCR
    fps,step=raw["fps"],raw["sample_step"]
    samples={s["frame"]:s for s in raw["samples"]}
    times=[t for t,_ in history]
    with np.load(ROOT/"data/replay-ui.npz") as ui,np.load(ROOT/"data/viewport-anchors.npz") as extra:
        hud={**dict(ui),**dict(extra)}
    faces=IconIndex(db,report.get("sha256"))
    clock=RailClock(fps,stable_seconds=.38)
    openings={}
    pending={}
    last_verified={}
    admitted=set()
    geom=Seats()
    focused=None
    previous_match=None
    previous_scene=None
    previous_bands=None
    # Existing local readouts can precede the first proven battle frame.
    # A separately verified opening is re-read at twice the normal sample rate.
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise OSError(video)
    try:
        windows=report.get("windows_s") or [(0,cap.get(cv.CAP_PROP_FRAME_COUNT)/fps)]
        for start,end in windows:
            first=max(0,round(start*fps))
            cap.set(cv.CAP_PROP_POS_FRAMES,first)
            for n in range(first,min(round(end*fps)+1,int(cap.get(cv.CAP_PROP_FRAME_COUNT)))):
                if not cap.grab():break
                i=bisect_right(times,n/fps)-1
                snap=history[i][1] if i>=0 else {}
                mid=snap.get("match_id",1)
                if mid!=previous_match:
                    geom=Seats()
                    previous_match=mid
                    clock.previous=[]
                opening=(mid in openings and 0<=n-openings[mid]<=round(2*fps))
                coarse=(n-first)%step==0
                if not coarse and not(opening and (n-first)%step==max(1,step//2)):continue
                ok,raw_frame=cap.retrieve()
                if not ok:continue
                image=normalized(raw_frame,rect_for(report["viewport"],round(n*viewport_hz/fps)))
                state=samples.get(n,{"frame":n,"match_id":mid,"seats":[],"rail":[],"orbs":None})
                # Draft and equipment screens also contain HP-coloured objects.
                # Positive native battle HUD or independent orb/field geometry
                # prevents a persistent draft plate from opening the round.
                if coarse and ((n-first)//step%3==0 or mid not in openings):
                    ui=legacy_scene(image,hud)
                    if ui in ("draft","gear","detail"):
                        last_verified.pop(mid,None)
                        pending.pop(mid,None)
                    elif ui=="battle" or (orb_counter(cv.cvtColor(image,cv.COLOR_BGR2GRAY),hud)>=.78 and
                                          len(state["seats"])>=3 and len(state["rail"])>=2):
                        last_verified[mid]=n
                        if mid not in openings:
                            prior=pending.get(mid)
                            if prior is not None and n-prior<=step*3:openings[mid]=prior
                            else:pending[mid]=n
                valid=n-last_verified.get(mid,-fps*20)<=fps*2
                if mid in openings and not valid and coarse and state["rail"] and len(state["seats"])>=3:
                    # Arena animations can hide the orb counter. Retain an
                    # already admitted arena while its rail and both camps persist.
                    valid={s["side"] for s in state["seats"]}=={"enemy","ally"} and n-last_verified.get(mid,-fps*20)<fps*5
                opening=mid in openings and 0<=n-openings[mid]<=2*fps
                if opening:
                    if focused is None:
                        rec=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,rec_batch_num=24)
                        focused=LocalReads(db,rec.text_rec)
                    seats=geom.read(image,track_bands(image),snap,n/fps)
                    focused.sample(n,image,seats,True,fps)
                if not coarse:continue
                if not valid:
                    clock.step(n,None,mid)
                    clock.previous=[]
                    if n in samples:state["rail"]=[]
                    continue
                admitted.add(n)
                roster={u for names in snap.get("roster",{}).values() for u in names}
                face,points=rail_sample(image,faces,roster,refine_rim=True)
                scene=arena_motion.thumbnail(image)
                current_bands=track_bands(image)
                if (previous_scene is not None
                        and previous_scene[:2]==(mid,n-step)):
                    pan=rigid_bar_shift(previous_bands,current_bands)
                    state["scene_motion"]={**(pan or arena_motion.measure(previous_scene[2],scene)),"from_frame":n-step}
                previous_bands=current_bands
                previous_scene=(mid,n,scene)
                state.pop("gear_badge",None)
                state["rail"]=clock.track(points,n)
                state["panel_ready"]=bool(face and not face.get("action_class") and panel_strength(image)>=.90)
                clock.step(n,face,mid)
                samples[n]=state
    finally:cap.release()
    raw["reads"]=[r for r in raw["reads"] if r["frame"] in admitted]
    for r in raw["reads"]:r["opening"]=False
    if focused:
        focused.flush()
        raw["reads"].extend(focused.observations)
        raw["scans"]=sorted(set(raw["scans"])|set(focused.scans))
    words=action_dictionary(db)
    available=sorted(admitted)
    for event in report["events"]:
        for observation in event["decision_evidence"].get("native_titles",()):
            word=cjk(observation.get("text") or "")
            box=observation.get("box")
            if word not in words or not box or observation.get("score",0)<.68:continue
            f=round((event["time_s"]+observation["offset"])*fps)
            i=bisect_right(available,f)-1
            if i<0 or f-available[i]>step:continue
            seat=owner_at(box,samples[available[i]]["seats"])
            if not seat:continue
            for kind in {"skill" for item in words[word] if item[2]!="御魂"}:
                raw["reads"].append({**location(f,seat,box,"native_banner",False),"kind":kind,"name":word,
                                     "score":observation["score"],"raw":observation["text"]})
    # All sources, including native high-rate manual crops, are clipped to
    # the verified battle interval and labelled against the same geometry.
    for mid,f in openings.items():
        frames=[s["frame"] for s in samples.values() if s["match_id"]==mid]
        if not frames:continue
        last=max(frames)
        for r in raw["reads"]:
            if f<=r["frame"]<=min(last,f+2*fps):r["opening"]=True
    raw["matches_opening"]=openings
    raw["samples"]=sorted(samples.values(),key=lambda s:s["frame"])
    rec=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,rec_batch_num=48)
    native_hud(video,raw,report,rec.text_rec)
    raw["turns"]=reconcile_clock(clock.finish(descriptors=True),report["events"],fps,
                                 [(round(a*fps),round(b*fps)+1) for a,b in windows],raw["hud_frames"])
    from attention_focus import native_focus
    native_focus(video,raw,report,db,history,viewport_hz)
    raw["popup_rescans"]={"method":"disabled_fixed_equipment_slot_only"}
    return raw
