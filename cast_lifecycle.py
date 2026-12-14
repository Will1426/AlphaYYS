"""Read the action HUD in normalized video pixels and delimit an observed cast within one holder's turn."""
from collections import defaultdict
from math import dist
import re

import cv2 as cv
import numpy as np

from decision_panel_fit import parameters, row_score
from decision_viewport import panel_strength
from panel_profile import OPEN_RIM, CLOSED_RIM
from decision_preclick_panel import _flare, _flank_light, _STRONG_FLANK
from replay_viewport import normalized, rect_for


def exit_dialog(frame):
    # The modal has a flat parchment panel and a red/orange pair of buttons.
    h,s,v=cv.split(cv.cvtColor(frame,cv.COLOR_BGR2HSV))
    def fraction(mask,box):
        x,y,r,b=box
        return float(mask[y:b,x:r].mean())
    parchment=(h>=7)&(h<=30)&(s>18)&(s<150)&(v>125)
    red=((h<9)|(h>171))&(s>100)&(v>88)
    amber=(h>=8)&(h<=32)&(s>90)&(v>130)
    return (fraction(parchment,(300,155,553,256))>.70 and
            fraction(red,(315,260,377,292))>.26 and fraction(amber,(446,260,520,292))>.25)


def rigid_bar_shift(previous,current):
    """Estimate the common displacement of multiple separated bars from both camps."""
    ds=[]
    for side in ("ally","enemy"):
        a=previous.get(side,[]); b=current.get(side,[])
        for x,y,w in a:
            ds.extend((xx-x,yy-y) for xx,yy,ww in b if abs(xx-x)<140 and abs(yy-y)<85)
    best=None
    for dx,dy in ds:
        if not 4<=np.hypot(dx,dy):continue
        votes=[]
        for side in ("ally","enemy"):
            old=previous.get(side,[]); new=current.get(side,[])
            if not old or not new:continue
            points=np.array([s[:2] for s in old])
            diff=points[:,None,:]+[dx,dy]-np.array([s[:2] for s in new])[None,:,:]
            d=np.linalg.norm(diff,axis=2)
            for i,j in enumerate(d.argmin(axis=1)):
                if d[i,j]<=3 and d[:,j].argmin()==i:
                    votes.append((side,old[i],np.subtract(new[j][:2],old[i][:2])))
        if (len(votes)<4 or len({v[0] for v in votes})<2 or np.ptp([v[1][0] for v in votes])<80
                or len(votes)<.65*min(sum(map(len,previous.values())),sum(map(len,current.values())))):continue
        if best is None or len(votes)>len(best):best=votes
    if best is not None:
        return {"kind":"camera_pan","delta_xy":np.median([v[2] for v in best],axis=0).tolist(),"bar_count":len(best)}


def auto_markers(image,seats):
    h,s,v=cv.split(cv.cvtColor(image,cv.COLOR_BGR2HSV))
    found=[]
    for side,kind,colour in (("enemy","focus",(h<7)|(h>172)),("ally","guard",(h>=40)&(h<=88))):
        mask=np.uint8(colour&(s>150)&(v>155))
        for cnt in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,ht=cv.boundingRect(cnt)
            if not (10<=w<=34 and .75*w<=ht<=1.6*w and y>42 and y+ht<426):continue
            hull=cv.approxPolyDP(cnt,.065*cv.arcLength(cnt,True),True)
            if not 3<=len(hull)<=5 or not .40<cv.contourArea(cnt)/(w*ht)<.77:continue
            tip=hull[:,0,:][hull[:,0,1].argmax()]
            if abs(tip[0]-x-w/2)>.22*w:continue
            near=[s for s in seats if s.get("side")==side and s.get("slot_id") and s.get("registered")
                  and abs(s["xy"][0]-x-w/2)<20 and -45<y+ht-s["xy"][1]<24]
            if len(near)==1:
                found.append({"kind":kind,"slot_id":near[0]["slot_id"],"unit":near[0].get("unit"),"box":[x,y,x+w,y+ht]})
    return found


class HudReader:
    def __init__(self,recognize):
        self.recognize=recognize
        self.pending=[]
        self.frames={}

    def sample(self,n,image,seats,coarse,event=None):
        p=panel_strength(image)
        row=self.frames[n]={"frame":n,"panel":True if p>=OPEN_RIM else False if p<=CLOSED_RIM else None}
        if event:
            closure=(event.get("decision_evidence") or {}).get("panel_closure") or {}
            fitted=closure.get("sampling_row") or closure.get("measured_row")
            before=closure.get("sampling_pre_scores") or (closure.get("verification") or {}).get("pre_rim_scores") or []
            after=closure.get("sampling_post_scores") or (closure.get("verification") or {}).get("post_rim_scores") or []
            if fitted and len(before)>=2 and len(after)>=2:
                opened=float(np.median(before)); closed=float(np.median(after))
                if opened>=.69 and opened-closed>=.16:
                    strength=row_score(image,parameters(fitted))
                    midpoint=(opened+closed)/2
                    row["panel"]=True if strength>=midpoint+.025 else False if strength<=midpoint-.025 else None
        def read(key,region):
            x,y,r,b=region
            self.pending.append((row,key,cv.resize(image[y:b,x:r],None,fx=2,fy=2,interpolation=cv.INTER_CUBIC)))
        if event and row["panel"] is True:
            light=_flank_light(image)
            for button in event.get("buttons") or ():
                if button.get("appearance")!="visible" or not button.get("slot") or button.get("kind")=="被动":continue
                names={s.get("name") for s in button.get("candidates") or [button]
                       if s.get("kind")!="被动" and s.get("status")!="disabled" and s.get("name")}
                if len(names)!=1:continue
                x=int(button["x"])
                strength=float(_flare(light,x))
                if strength>=_STRONG_FLANK:
                    row.setdefault("flares",[]).append([button["slot"],names.pop()])
                    read("slot_label"+str(button["slot"]),(x-23,459,min(852,x+24),480))
        if exit_dialog(image):
            read("modal",(342,190,513,232))
        read("timer",(640,315,707,369))
        if coarse:
            if event:read("possession",(640,366,844,423))
            read("toggle",(14,419,76,454))
            # In auto mode each separately selectable card has its own action label.
            if p<OPEN_RIM:
                for j,x in enumerate((535,601,667,733,799)):
                    read("card"+str(j),(x-22,440,min(852,x+23),474))
                row["markers"]=auto_markers(image,seats)
        if len(self.pending)>=64:self.flush()

    def flush(self):
        if not self.pending:return
        results=self.recognize([r[2] for r in self.pending])[0]
        for (row,key,_),(text,score) in zip(self.pending,results):
            if score<.70:continue
            text=text.strip().replace(" ","")
            if key=="timer":
                if re.fullmatch(r"(?:[1-9]|1[0-9]|20)",text):row["countdown"]=int(text)
            elif key=="modal":
                if "退出战斗" in text or ("退出" in text and "确认" in text):row["exit_dialog"]=True
            elif key.startswith("slot_label") and "被动" in text:
                row.setdefault("passive_slots",[]).append(int(key[9:]))
            elif key=="possession" and ("控制敌方" in text or "控制对方" in text):row["controlled_enemy"]=True
            elif key=="toggle" and text in ("手动","自动"):row["toggle"]=text
            elif key.startswith("card") and any(word in text for word in ("妖术","普攻","阵亡")):
                row.setdefault("auto_cards",[]).append(text)
        self.pending.clear()


def native_hud(video,raw,report,recognize):
    fps=raw["fps"];stride=raw["sample_step"]
    samples={s["frame"]:s for s in raw["samples"]}
    plans={n for n in samples if n%stride==0 or samples[n].get("rail")}
    editors={}
    for event in report["events"]:
        f=round(event["time_s"]*fps)
        native=range(max(0,f-round(.50*fps)),f+round(.40*fps)+1)
        plans.update(native)
        editors.update((n,event) for n in native)
    reader=HudReader(recognize)
    cap=cv.VideoCapture(str(video))
    try:
        prior=-10000
        for n in sorted(plans):
            if n-prior>max(40,fps*2):cap.set(cv.CAP_PROP_POS_FRAMES,n)
            else:
                for _ in range(prior+1,n):cap.grab()
            ok,image=cap.read()
            prior=n
            if ok:reader.sample(n,normalized(image,rect_for(report["viewport"],round(2*n/fps))),
                                samples.get(n,{}).get("seats",[]),n in samples,editors.get(n))
        reader.flush()
    finally:cap.release()
    raw["hud_frames"]=list(reader.frames.values())


MANUAL_RELEASES = {"observed_panel", "manual_panel_closed", "countdown_and_panel_closed"}


def manual_edges(hud,fps):
    """Witness an open row, the first closed frame and a second closed frame in the same HUD."""
    frames={r["frame"]:r for r in hud}
    auto=[r["frame"] for r in hud if r.get("toggle")=="自动" and len(r.get("auto_cards",()))>=2]
    dialogs=[r["frame"] for r in hud if r.get("exit_dialog")]
    for n,r in sorted(frames.items()):
        if r.get("panel") is not False or frames.get(n+1,{}).get("panel") is not False:continue
        if any(abs(n-f)<=fps*.65 for f in auto) or any(abs(n-f)<=fps for f in dialogs):continue
        last=n-1
        while last>=n-3 and last in frames and frames[last].get("panel") is None:last-=1
        a=frames.get(last,{})
        if a.get("panel") is not True:continue
        # One isolated bright ring in an animation is not a reopened manual panel.
        supported=any(frames.get(f,{}).get("panel") is True for f in range(last-3,last))
        if not (supported or a.get("countdown")):continue
        preceding = [frames[f]["countdown"] for f in range(last-max(2,round(.25*fps)),last+1)
                     if frames.get(f,{}).get("countdown")]
        closed_digits = [row["countdown"] for row in (r,frames[n+1]) if row.get("countdown")]
        # A stable 19 cannot become a 6 after two video frames. Impact numerals can
        # sweep across the timer ROI as the controls disappear.
        if closed_digits:
            stable_timer = len(preceding)>=2 and abs(preceding[-1]-preceding[-2])<=1
            if not stable_timer or any(value>=min(preceding[-2:])-1 for value in closed_digits):
                continue
        timed=bool(preceding)
        yield n,last,("countdown_and_panel_closed" if timed else "manual_panel_closed")


def observed_lifecycle(hud,local,reads,side,manual_frame,fps,step,*,bounds=None):
    result={"control_mode":"enemy" if side=="enemy" else "unknown","release_frame":None,
            "impact_frame":None,"settlement_frame":None,"auto_marks":[]}
    if not hud:return {**result,"phase":"unobserved","stages":[]}
    hud=sorted(hud,key=lambda r:r["frame"])
    auto=[r for r in hud if r.get("toggle")=="自动" and len(r.get("auto_cards",[]))>=2]
    if auto:
        result.update(control_mode="auto" if side!="enemy" else "enemy",
                      auto_marks=[dict(mark,frame=r["frame"]) for r in auto for mark in r.get("markers",[])])
    framed={r["frame"]:r for r in hud}
    if any(r.get("exit_dialog") and (manual_frame is None or abs(manual_frame-r["frame"])<=fps) for r in hud):
        return {**result,"phase":"exit_dialog","stages":[]}
    first=bounds[0] if bounds else hud[0]["frame"]
    waiting=next((r["frame"] for r in hud if r["frame"]>=first and (r.get("countdown") or r.get("panel") is True)),first)
    def finish(phase):
        start=result["release_frame"]; settled=result["settlement_frame"]
        # Frame intervals are half-open. An unobserved boundary stays open.
        stages=[{"stage":"pre_turn","start":first,"end":min(waiting,start) if start is not None else waiting},
                {"stage":"waiting","start":min(waiting,start) if start is not None else waiting,"end":start}]
        if start is not None:stages.append({"stage":"cast_animation","start":start,"end":settled})
        if settled is not None:stages.append({"stage":"post_turn","start":settled,"end":None})
        return {**result,"phase":phase,"stages":stages}
    if side!="enemy" or manual_frame is not None:
        for n,last,basis in manual_edges(hud,fps):
            if bounds and not bounds[0]<=n<bounds[1]:continue
            if manual_frame is not None and abs(n-manual_frame)>.52*fps:continue
            mode="manual"
            if side=="enemy":
                mode="controlled_enemy" if any(r.get("controlled_enemy") for r in hud) else "manual_side_unverified"
            result.update(control_mode=mode,release_frame=n,release_basis=basis)
            a=framed[last];prior=framed.get(last-1,{})
            fa=a.get("flares",[])
            if last==n-1 and len(fa)==1 and fa==prior.get("flares") and fa[0][0] not in a.get("passive_slots",[])+prior.get("passive_slots",[]):
                result["selected_border"]={"slot":fa[0][0],"skill":fa[0][1],"last_visible_frame":last,
                                          "first_closed_frame":n,"support_frames":2}
            break
    timers=[r["frame"] for r in hud if r.get("countdown")]
    if result["release_frame"] is None and side!="enemy" and not auto and (manual_frame is not None or timers):
        return finish("awaiting_input" if timers else "manual_cast_unverified")
    if manual_frame is not None and auto and result["release_frame"] is None:
        if any(r.get("panel") and r["frame"]>auto[-1]["frame"] for r in hud):return finish("auto_to_manual")
    seen={}
    impacts=[]
    stable=[]
    for sample in local:
        now={s["slot_id"]:(s.get("unit"),s.get("generation"),s.get("hp_ratio"),s.get("shield_ratio"))
             for s in sample["seats"] if s.get("slot_id") and s.get("registered")}
        shared=[k for k in now.keys()&seen.keys() if now[k][:2]==seen[k][:2] and None not in (now[k][2],seen[k][2])]
        if not sample.get("scene_motion",{}).get("kind") in ("camera_pan","field_motion") and len(shared)>=2:
            ds=[abs(now[k][2]-seen[k][2]) for k in shared]
            if max(ds)>=.06:impacts.append(sample["frame"])
            if max(ds)<.025:stable.append(sample["frame"])
        seen=now
    titles=sorted(r["frames"][0] for r in reads if r["kind"]=="skill" and side and r.get("side")==side and
                  r.get("active_title",True) and (r.get("status")=="high-confidence" or
                  r.get("localized_to_bar") and r.get("ocr_score",0)>=.9))
    beams=[s["frame"] for s in local if (s.get("target_beam") or {}).get("registered") and
           s.get("scene_motion",{}).get("kind") not in ("camera_pan","field_motion")]
    impacts += [r["frames"][0] for r in reads if r["kind"] in ("number","resist") and r.get("localized_to_bar")]
    start=result["release_frame"]
    if start is None:
        # Preturn damage, heals and post-turn passives can all move HP while the holder waits.
        # A command beam needs an independently observed impact. A title must belong to an active skill.
        strikes=[n for n in beams if any(0<=f-n<=.6*fps for f in impacts)]
        anchors=sorted(titles+strikes)
        if bounds:anchors=[n for n in anchors if bounds[0]<=n<bounds[1]]
        if not anchors:return finish("auto_queue_only" if auto else "no_cast_evidence")
        anchor=anchors[0]
        start=min((f for f in impacts if anchor-.22*fps<=f<=anchor),default=anchor)
        result.update(release_frame=start,release_basis="first_visible_impact" if start<anchor else
                      "localized_title" if anchor in titles else "registered_beam_and_impact")
    usable=sorted(n for n in impacts+beams if start<=n<=start+2.5*fps)
    result["impact_frame"]=min(usable,default=None)
    last=max(usable,default=start)
    result["settlement_frame"]=next((b for a,b in zip(stable,stable[1:]) if a>last and b-a<=2*step),None)
    return finish("cast")
