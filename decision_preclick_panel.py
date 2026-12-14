"""Native pre-click evidence for the resource counter and paired selected-skill flares."""
import re
from collections import Counter

import cv2 as cv
import numpy as np

from decision_evidence import _read_button, button_panel, repeated_banner
from decision_panel_fit import normalize_buttons, parameters
from decision_panel_geometry import panel_view
from panel_profile import BUTTON_RADIUS, BUTTON_X, BUTTON_Y, SLOT_QUADRANT, SLOT_RIM
from replay_viewport import FULL
from replay_vision import cjk


def selected_skill_proof(actor,selected,layout,prior,public,pre_s):
    choices=layout.get(selected,()) if actor and selected else ()
    if len(choices)!=1:
        return None
    skill=choices[0]
    if skill["owner"]!=actor:
        return None
    name=skill["name"]
    base={"unit":actor,"slot":selected,"skill":name}
    if any(hit["slot"]==selected and hit["name"]==name for hit in (public or {}).get("skills",())):
        return {**base,"source":"public_skill_art"}
    if skill["availability"]=="loadout":
        old=prior.get((actor,selected))
        if old and old["skill"]==name and old["available_s"]<pre_s:
            return {**base,"source":"prior_selected_slot_and_repeated_native_title",**old}
        return None
    return {**base,"source":"unique_catalog_display_slot"}


def remember_selected_title(prior,actor,name,slot,time,observations,fps):
    readings=[o for o in observations if o.get("text")==cjk(name) and o.get("offset",0)>0 and o.get("score",0)>=.75]
    if repeated_banner(readings,fps) and max(o["score"] for o in readings)>=.85:
        prior[actor,slot]={"skill":name,"source_time_s":round(time,3),
                           "available_s":round(time+max(o["offset"] for o in readings),3)}


def _resource_badge(frames, recognize):
    # The resource counter prints a literal +N under its end cap. A skill
    # costs unsigned fire or shows a passive/cooldown label.
    x, y, r = BUTTON_X[0], BUTTON_Y, BUTTON_RADIUS
    distinct = list({id(f):f for f in frames}.values())
    crops = []
    for frame in distinct:
        region = frame[round(y+.60*r):min(frame.shape[0],round(y+1.34*r)),
                       round(x-.075*r):round(x+.87*r)]
        crops.append(cv.resize(region,None,fx=3,fy=3,interpolation=cv.INTER_CUBIC))
    if len(crops) < 2:
        return None
    counts = Counter()
    for text, score in recognize(crops)[0]:
        label = text.strip().replace("＋","+")
        if score >= .83 and re.fullmatch(r"\+[0-9]",label):
            counts[label] += 1
    if len(counts) != 1:
        return None
    label, count = counts.most_common(1)[0]
    return {"text":label,"support_frames":count} if count >= max(2,(len(crops)+1)//2) else None


def _flare(light,x):
    # The selected frame has two inward-facing pale chevrons at the same
    # height. Compare each flank to the same rim immediately above and below:
    # a bright background or a bright circular icon alone is insufficient.
    r, y = BUTTON_RADIUS, light.shape[0]//2
    sides = []
    for direction in (-1,1):
        lo,hi = sorted((round(x+direction*.78*r),round(x+direction*1.10*r)))
        light_strip = light[:,lo:hi+1]
        middle = light_strip[y-2:y+3]
        surround = np.r_[light_strip[y-11:y-5],light_strip[y+6:y+12]]
        delta = np.percentile(middle,75)-np.percentile(surround,75)
        # Both an absolutely pale tip and a clear local contrast are required.
        sides.append(min(delta,float(np.median(middle))-92.))
    return min(sides)


def _flank_light(frame):
    hsv=cv.cvtColor(frame[round(BUTTON_Y)-12:round(BUTTON_Y)+13],cv.COLOR_BGR2HSV)
    return hsv[:,:,2].astype(np.float32)*(1-hsv[:,:,1].astype(np.float32)/320)


_STRONG_FLANK=34


def last_border_candidate(native, time, fps, rows, rectangle, registration, controls):
    """Read the last stable selection before a witnessed collapse. Only an ask-me hint."""
    if not native or len(rows)<2 or not all(r.get("slot") for r in rows):
        return None
    measured=(registration or {}).get("measured_row")
    source=controls.get("native_resource_end_cap",{}).get("coordinate_space")=="source"
    fit=parameters(registration.get("sampling_row",measured)) if measured and not source else None
    tail=[]
    for offset, raw in sorted(native.items()):
        if offset<-.25 or offset>.16:
            continue
        image=normalize_buttons(raw,fit) if fit else panel_view(raw,rectangle) if rectangle!=FULL else raw
        light=_flank_light(image)
        ranks=[]
        supported=0
        for row in rows:
            rim, quadrant=_read_button(image,row["x"])[:2]
            if rim>=SLOT_RIM and quadrant>=SLOT_QUADRANT:
                supported+=1
                if row["appearance"]=="visible" and not row.get("passive") and "被动" not in str(row.get("label","")):
                    ranks.append((_flare(light,row["x"]),row["slot"]))
        ranks.sort(reverse=True)
        present=True if supported>len(rows)//2 else False if not supported else None
        winner,contrast=None,0.
        if present and len(ranks)>=2 and ranks[0][0]>0>=ranks[1][0]:
            contrast,winner=ranks[0]
        tail.append((round((time+offset)*fps),present,winner,contrast))

    # A gap, ambiguous last frame, one-frame change of mind or brief occlusion
    # cannot establish what was selected at the truly observed end of the menu.
    if len(tail)<4 or any(b[0]!=a[0]+1 for a,b in zip(tail,tail[1:])):
        return None
    boundary=next((i for i,r in enumerate(tail) if r[1] is False),len(tail))
    if boundary<2 or len(tail)-boundary<2 or any(r[1] is not False for r in tail[boundary:]):
        return None
    slot=tail[boundary-1][2]
    if slot is None:
        return None
    support=[]
    for n,present,winner,contrast in reversed(tail[:boundary]):
        if not present or winner!=slot:
            break
        support.append((n,contrast))
    if len(support)<2 or max(v for _,v in support)<_STRONG_FLANK:
        return None
    return {"slot":slot,"last_visible_frame":support[0][0],"first_closed_frame":tail[boundary][0],
            "support_frames":len(support),"status":"uncertainty","source":"bilateral_border_before_collapse"}


def _flare_winner(frames,rows):
    eligible = [row for row in rows if row.get("slot") and row["appearance"]=="visible"]
    if not eligible or len(rows)<2:
        return None
    votes = []
    for frame in {id(f):f for f in frames}.values():
        light = _flank_light(frame)
        ranking = sorted(((_flare(light,row["x"]),row["x"]) for row in eligible),reverse=True)
        val, x = ranking[0]
        runner = max(0.,ranking[1][0]) if len(ranking)>1 else 0.
        if val >= _STRONG_FLANK and val-runner >= 22:
            votes.append((x,val,runner))
    if len(votes)<max(2,(len(frames)+1)//2) or len({v[0] for v in votes})!=1:
        return None
    x, strength, runner = min(votes,key=lambda v:v[1]-v[2])
    return {"x":x,"min_flank_contrast":round(float(strength),2),
            "next_contrast":round(float(runner),2),"support_frames":len(votes)}


def refine_panel(original, aligned, rectangle, rows, selected, recognize):
    """Keep the same frames for button texture, displayed cost and the selected ordinal."""
    if len(original)<2:
        return aligned,rectangle,rows,selected,{}
    details = {}
    same_view = aligned[0] is original[0]
    existing_three = [r["x"] for r in rows]==list(BUTTON_X[1:]) and selected is not None
    if not existing_three:
        for space in (("source",) if same_view else ("registered","source")):
            use_source = space=="source"
            views = original if use_source else aligned
            if use_source and not same_view:
                candidates, ordinal = button_panel(views,registered=True)
            else:
                candidates, ordinal = rows,selected
            true = [r.copy() for r in candidates if r["x"]!=BUTTON_X[0]]
            if [r["x"] for r in true]!=list(BUTTON_X[1:]) or min(r["rim_support"] for r in true)<.82:
                continue
            badge = _resource_badge(views,recognize)
            if not badge:
                continue
            active_x = next((r["x"] for r in candidates if ordinal and r["slot"]==ordinal),None)
            for i,row in enumerate(true,1):
                row.update(slot=i,is_basic_slot=i==1,y=BUTTON_Y,radius=BUTTON_RADIUS)
                if use_source:
                    row.update(observed_xy=[row["x"],BUTTON_Y],observed_radius_px=row["radius_px"])
                elif not row.get("observed_xy"):
                    left,top,w,h=rectangle
                    row.update(observed_xy=[round(left+row["x"]*w/FULL[2],2),round(top+BUTTON_Y*h/FULL[3],2)],
                               observed_radius_px=round(row["radius_px"]*h/FULL[3],2))
            selected=next((r["slot"] for r in true if r["x"]==active_x),None)
            rows,aligned=true,views
            if use_source:
                rectangle=FULL
            details["native_resource_end_cap"]={**badge,"coordinate_space":space}
            break
    flare = _flare_winner(aligned,rows)
    if flare and (selected is not None or len(rows) < len(BUTTON_X)):
        flare_slot = next(row["slot"] for row in rows if row["x"]==flare["x"])
        details["paired_selected_flares"] = {**flare,"slot":flare_slot}
        if selected is None or selected==flare_slot:
            selected = flare_slot
        else:
            details["conflicting_selection"] = [selected,flare_slot]
            selected = None
    if details:
        for row in rows:
            row["selected"] = (row.get("slot")==selected if selected is not None else
                               False if row["appearance"]=="dark" else None)
    return aligned,rectangle,rows,selected,details
