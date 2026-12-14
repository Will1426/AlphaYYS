"""Read a single equipment observation per stable rail holder and retain changes within a match."""
from collections import Counter
from contextlib import closing
import sqlite3

import cv2 as cv
import numpy as np

from attention_clock import rail_sample
from attention_questions import bounds
from equipment_icons import EquipmentArt, circular_badge, equipment_bands, equipment_result, inner_vector
from replay_viewport import map_game_point, normalized, rect_for
from soul_review import ROOT


class OverlayMap:
    """A fixed sticker stays screen-locked across otherwise different frames of the recording."""
    def __init__(self,frames):
        self.variation=None
        if len(frames)<6:return
        stack=np.stack(frames)
        lo,hi=np.percentile(stack,[12,88],axis=0)
        self.variation=hi-lo

    def coverage(self,box):
        if self.variation is None:return "unknown"
        x,y,r,b=box
        area=self.variation[y:b,x:r]
        if not area.size:return "unknown"
        # A contiguous fixed patch across a fifth of the slot is large enough to hide the badge.
        stable=(area<9).astype(np.uint8)
        shapes=cv.connectedComponentsWithStats(stable)[2][1:]
        if any(c[4]>.17*area.size and min(c[2],c[3])>=6 for c in shapes):return "obscured"
        return "clear" if (area>18).mean()>=.73 else "unknown"

    @classmethod
    def from_video(cls,cap,report,fps):
        count=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if count<6:return cls([])
        windows=report.get("windows_s") or [(0,count/fps)]
        times=set()
        for a,b in windows:
            count_in_window=max(6,round(36*(b-a)*fps/count))
            times.update(round(f) for f in np.linspace(max(0,a*fps),min(count-1,b*fps),count_in_window))
        frames=[]
        for n in sorted(times):
            cap.set(cv.CAP_PROP_POS_FRAMES,n)
            ok,img=cap.read()
            if ok:
                image=normalized(img,rect_for(report["viewport"],round(2*n/fps)))
                frames.append(cv.cvtColor(image,cv.COLOR_BGR2GRAY))
        return cls(frames)


class EquipmentHistory:
    def __init__(self):
        self.confirmed = {}
        self.last_observation = {}

    def update(self, key, eq, vector):
        previous, previous_vector = self.last_observation.get(key, ({}, None))
        empty_sets = {"散件", "无生效套装"}
        previous_empty = previous.get("set") in empty_sets
        named = eq.get("status") in {"confirmed", "high-confidence"}
        similar = (vector is not None and previous_vector is not None
                   and float(vector @ previous_vector) >= .89)
        if eq.get("set") == "散件" and previous and previous.get("set") != "散件":
            eq.update(set="无生效套装", basis="previous_circle_now_clear", possible_cause="seal_or_set_removed")
        if not previous:
            origin = "first_observation" if named else "unidentified_circle"
        elif named and eq["set"] == previous.get("set"):
            origin = "unchanged"
        elif not named and similar:
            if previous.get("set") and not previous_empty:
                eq.update(set=previous["set"], status=previous["status"])
                origin = "unchanged"
            else:
                origin = "unchanged_appearance"
        elif named and similar and previous.get("set") is None:
            origin = "resolved_appearance"
        elif previous_empty or eq.get("set") in empty_sets or (named and previous.get("set")):
            origin = "soul_state_change"
        elif previous_vector is not None and vector is not None and float(vector @ previous_vector) < .70:
            origin = "soul_state_change"
        else:
            origin = "unidentified_circle"

        eq["state_origin"] = origin
        if origin == "soul_state_change":
            eq["previous_set"] = previous.get("set")
        self.last_observation[key] = (dict(eq), vector)
        if eq.get("set") and eq.get("status") in {"confirmed", "high-confidence"}:
            self.confirmed[key] = dict(eq)
        else:
            self.confirmed.pop(key, None)
        return origin not in {"unchanged", "unchanged_appearance"}


def rail_questions(video,report,evidence):
    if evidence.get("rail_equipment_scan"):return
    fps=evidence["fps"];default_stride=max(1,round(.10*fps))
    art=EquipmentArt(report["sha256"])
    with closing(sqlite3.connect((ROOT/"data/onmyoji.sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        roles=dict(db.execute("select name,role from decision_unit"))
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise OSError(video)
    stats=Counter();reasons=Counter();outcomes=Counter();proofs=[];changes=[]
    history=EquipmentHistory()
    size=report.get("source_size") or [852,480]
    try:
        overlays=OverlayMap.from_video(cap,report,fps)
        last=-10000
        for turn in evidence["turns"]:
            proof=turn["proof"];actor=proof.get("actor");side=proof.get("actor_side")
            guard=proof.get("guard_intercept")
            if guard:
                mid=int(turn["turn_id"].split("/")[0])
                held=history.confirmed.get((mid,guard["side"],guard["protector"]))
                if held and held.get("set")=="薙魂":guard["equipment_support"]="薙魂"
            proof.pop("equipment",None)
            if turn.get("phase") in {"exit_dialog","auto_to_manual"} or turn.get("action_class"):continue
            expected=turn.get("face_box")
            if not expected or side not in {"ally","enemy"} or not proof.get("actor_confirmed") or roles.get(actor)!="shikigami":continue
            outcomes["eligible_holders"]+=1
            start,end=turn["start_frame"],turn["end_frame"]
            stride=min(default_stride,max(1,(end-start)//10))
            clear_count=max(4,1+int(np.ceil(.18*fps/stride)))
            mid=int(turn["turn_id"].split("/")[0]);samples=[];pieces=[];anchor=None
            # One observation packet, at the first stable clean opportunity. Never reopen it in this turn.
            for n in range(start+stride,min(end,start+round(2.4*fps)+1),stride):
                if n<=last or n-last>fps:cap.set(cv.CAP_PROP_POS_FRAMES,n)
                else:
                    for _ in range(last+1,n):cap.grab()
                ok,frame=cap.read();last=n
                if not ok:break
                image=normalized(frame,rect_for(report["viewport"],round(2*n/fps)))
                face,_=rail_sample(image,refine_rim=True)
                if (not face or face.get("action_class") or any(a<=n<b for a,b in turn.get("unseen_intervals",()))
                    or abs(face["x"]-(expected[0]+expected[2])/2)>8 or abs(face["y"]-(expected[1]+expected[3])/2)>12
                    or turn.get("portrait_rim_colour") and face.get("colour")!=turn["portrait_rim_colour"]):
                    samples.clear();pieces.clear();anchor=None;continue
                b=circular_badge(image,face,equipment_bands(image))
                box=b.get("box") or b.get("region")
                coverage=overlays.coverage(box) if box else "unknown"
                if coverage=="obscured":b={"status":"obscured","reason":"静态遮挡"}
                b.pop("texture",None);b["frame"]=n
                kind=b["status"];stats[kind]+=1
                if b.get("reason"):reasons[b["reason"]]+=1
                if kind not in {"circle","background"} or kind=="background" and coverage!="clear":
                    samples.clear();pieces.clear();anchor=None;continue
                if samples and (samples[-1]["status"]!=kind or anchor is None or max(abs(a-c) for a,c in zip(anchor,box))>5):
                    samples.clear();pieces.clear()
                anchor=box
                if kind=="circle":
                    x,y,r,z=box
                    piece=cv.resize(image[y:z,x:r],(24,24),interpolation=cv.INTER_AREA)
                    v=inner_vector(piece)
                    if v is None:
                        samples.clear();pieces.clear();continue
                    if pieces and float(inner_vector(pieces[-1])@v)<.78:
                        samples.clear();pieces.clear()
                    pieces.append(piece)
                else:b["background_visible"]=True
                samples.append(b)
                if len(samples)>=(2 if kind=="circle" else clear_count):break
            if not samples or samples[-1]["status"]=="background" and len(samples)<clear_count:continue
            vector=None;choices=[]
            if samples[-1]["status"]=="circle":
                if len(pieces)<2:continue
                vectors=[inner_vector(v) for v in pieces]
                if any(v is None for v in vectors) or float(vectors[0]@vectors[-1])<.78:continue
                img=np.median(np.stack(pieces),axis=0).astype(np.uint8)
                vector=inner_vector(img);choices=art.nearest(img);match=art.read(img)
                if match:
                    for row in samples:row.update(name=match[0],score=match[1])
                outcomes["circle_packets"]+=1
            eq=equipment_result(samples,actor,"shikigami",True,stride)
            if not eq:continue
            if eq["set"]=="散件":eq["frames"]=[s["frame"] for s in samples]
            eq.update(unit=actor,side=side);proof["equipment"]=eq
            publish=history.update((mid,side,actor),eq,vector)
            outcomes[eq["state_origin"]]+=1
            if eq["state_origin"]=="soul_state_change":
                changes.append({"turn_id":turn["turn_id"],**eq})
            if eq["set"] in {"散件","无生效套装"}:outcomes[eq["set"]]+=1
            if not publish or vector is None:continue
            best=samples[-1];n=best["frame"];game=best["box"];rect=rect_for(report["viewport"],round(2*n/fps))
            xy=[map_game_point(v,rect,size)["xy_source_px"] for v in (game[:2],game[2:])]
            box=bounds(xy[0]+xy[1],*size);eq.update(peak_frame=n,bbox=box,bbox_game=game)
            confident=eq["status"]=="high-confidence"
            options=([{"value":eq["set"],"score":best["score"]}] if confident else
                     [{"value":name,"score":min(.69,score)} for name,score in choices])
            proofs.append(dict(field_type="御魂",turn_id=turn["turn_id"],match_id=mid,confidence=best.get("score",0),
                status=eq["status"],reason="rail_equipment_circle",candidates=options or [{"value":"无法辨认","score":0.}],
                frame_numbers=eq["frames"],keyframes={"before":max(start,n-stride),"highlight":n,"settlement":min(end-1,n+stride)},
                keyframe_evidence={"before":"context","settlement":"context"},bbox=box,bbox_game=game,
                bbox_space="source_video_pixels",bbox_source="observed_overlay",asset={"kind":"soul_icon","bbox":box,"frame":n},
                ocr_raw=None,calibration_probe=confident))
    finally:cap.release()
    evidence["ask_me"].extend(proofs)
    evidence["soul_state_changes"]=changes
    evidence["rail_equipment_scan"]={"native_regions":dict(stats),"exclusions":dict(reasons),"outcomes":dict(outcomes),
                                    "reviewable_circles":len(proofs),"stride":default_stride}
