"""Measure the rightmost skill circle, inter-slot pitch, baseline and rim radius."""
from collections import deque
from functools import lru_cache

import cv2 as cv
import numpy as np

from panel_profile import BUTTON_X, BUTTON_Y, BUTTON_PITCH, BUTTON_RADIUS, BUTTON_RADII, BUTTON_HALF_WIDTH, BUTTON_TOP
from replay_viewport import SIZE, normalized,rect_for


CANONICAL=(float(BUTTON_X[-1]),BUTTON_PITCH,BUTTON_Y,BUTTON_RADIUS)
_ANGLES=np.linspace(0,2*np.pi,64,endpoint=False)
_RINGS=np.linspace(.78,1.17,9)[:,None]
_DX=_RINGS*np.cos(_ANGLES)
_DY=_RINGS*np.sin(_ANGLES)
_LEFT=round((BUTTON_X[0]-BUTTON_RADIUS)*.78)
_TOP=round((BUTTON_Y-BUTTON_RADIUS)*.73)
_KERNEL=np.ones((3,3),np.uint8)


def agrees(a,b):
    radius=min(a[3],b[3])
    return bool(np.all(np.abs(np.asarray(a)-b) <= radius*np.array([.32,.26,.32,.30])))


def near_canonical(row):
    # Small offsets are covered by the original native rim sampler. Preserve
    # its drop-in pixel registration when the measured centers agree with it.
    return bool(np.all(np.abs(np.asarray(row)-CANONICAL) <= [3.,2.,2.,3.]))


def edges_for(frame):
    gray=cv.cvtColor(frame[_TOP:,_LEFT:],cv.COLOR_BGR2GRAY)
    return gray,cv.dilate(cv.Canny(gray,48,114),_KERNEL)


def coverage(edge,row):
    x,pitch,y,radius=row
    centers=x-pitch*np.arange(len(BUTTON_X)-1,-1,-1)
    xx=np.rint(centers[:,None,None]-_LEFT+radius*_DX).astype(np.intp)
    yy=np.rint(y-_TOP+radius*_DY).astype(np.intp)
    legal=(xx>=0)&(xx<edge.shape[1])&(yy>=0)&(yy<edge.shape[0])
    on=(edge[np.clip(yy,0,edge.shape[0]-1),np.clip(xx,0,edge.shape[1]-1)]>0)&legal
    sector=on.reshape(len(centers),len(_RINGS),4,-1).mean(axis=-1)
    return (.72*sector.mean(axis=-1)+.28*sector.min(axis=-1)).max(axis=-1)


def row_score(frame,row):
    _,edge=edges_for(frame)
    fit=coverage(edge,row)[-3:]
    return supported_score(fit)


def supported_score(fit):
    # A disabled dark button may carry only a partial rim. Two independent
    # well-supported buttons carry the appearance score for a triplet fit.
    return float(np.mean(np.sort(fit)[-2:]))


def measure(frame,prior=None):
    gray,edge=edges_for(frame)
    circles=cv.HoughCircles(cv.GaussianBlur(gray,(5,5),1.1),cv.HOUGH_GRADIENT,1.1,
                            minDist=round(BUTTON_RADIUS*.78),param1=95,param2=23,
                            minRadius=round(BUTTON_RADIUS*.55),maxRadius=round(BUTTON_RADIUS*1.5))
    if circles is None:
        return None
    points=np.asarray(circles[0],float)+[_LEFT,_TOP,0]
    order=np.argsort(points[:,0])
    points=points[order]
    best=None
    for i,last in enumerate(points):
        if last[0]<SIZE[0]*.69 or last[1]<SIZE[1]*.69:
            continue
        for prev in points[:i]:
            gap=last[0]-prev[0]
            if not .58*BUTTON_PITCH<=gap<=1.26*BUTTON_PITCH or abs(last[1]-prev[1])>gap*.11:
                continue
            if not all(.24*gap<=r<=.58*gap for r in (last[2],prev[2])):
                continue
            third=points[(np.abs(points[:,0]-(prev[0]-gap))<=gap*.20)
                         &(np.abs(points[:,1]-last[1])<=gap*.13)
                         &(points[:,2]>=gap*.24)&(points[:,2]<=gap*.58)]
            if len(third)==0:
                continue
            first=min(third,key=lambda p:abs(p[0]-(prev[0]-gap))+abs(p[1]-last[1]))
            dx=(last[0]-first[0])/2
            r=float(np.median([last[2],prev[2],first[2]]))
            y=float(np.median([last[1],prev[1],first[1]]))
            right=float(np.mean([last[0],prev[0]+dx,first[0]+2*dx]))
            row=(right,float(dx),y,r)
            if not .28<=r/dx<=.52:
                continue
            fit=coverage(edge,row)[-3:]
            if min(fit)<.43 or np.mean(np.sort(fit)[-2:])<.78:
                continue
            regular=abs(2*prev[0]-first[0]-last[0])/dx + np.ptp([first[1],prev[1],last[1]])/dx
            merit=float(np.mean(fit)-.28*regular+.024*(right/SIZE[0]))
            if prior is not None and agrees(row,prior):
                merit+=.045
            if best is None or merit>best[0]:
                best=(merit,row)
    return best[1] if best else None


def descriptor(row):
    return dict(zip(("x_rightmost","dx","y","radius"),map(lambda v:round(float(v),3),row)))


def parameters(details):
    return tuple(details[key] for key in ("x_rightmost","dx","y","radius"))


def refine_open_row(frames,seed):
    """Fit fresh centers and radii around a seed on multiple pre-click images."""
    if len(frames)<2:
        return None
    hit=[]
    offsets=np.linspace(-.21,.21,5)*seed[3]
    ox,oy=np.meshgrid(offsets,offsets)
    ox,oy=ox.ravel(),oy.ravel()
    radii=seed[3]*_RINGS[:,0]
    edges=[edges_for(f)[1] for f in frames]
    for k in range(3):
        nominal=seed[0]-k*seed[1]
        ix=np.rint(nominal+ox[:,None,None]-_LEFT+seed[3]*_DX).astype(int)
        iy=np.rint(seed[2]+oy[:,None,None]-_TOP+seed[3]*_DY).astype(int)
        on=[]
        for edge in edges:
            good=(ix>=0)&(ix<edge.shape[1])&(iy>=0)&(iy<edge.shape[0])
            sample=(edge[np.clip(iy,0,edge.shape[0]-1),np.clip(ix,0,edge.shape[1]-1)]>0)&good
            quadrants=sample.reshape(len(ox),len(radii),4,-1).mean(axis=-1)
            on.append(.72*quadrants.mean(axis=-1)+.28*quadrants.min(axis=-1))
        stable=np.median(on,axis=0)
        rank=stable-.018*(np.abs(ox[:,None])+np.abs(oy[:,None]))/seed[3]-.015*np.abs(radii/seed[3]-1.)
        p,j=np.unravel_index(np.argmax(rank),rank.shape)
        hit.append((nominal+ox[p],seed[2]+oy[p],radii[j],stable[p,j]))
    qualities=np.array([r[3] for r in hit])
    if min(qualities)<.62 or np.median(qualities)<.82:
        return None
    dx=(hit[0][0]-hit[2][0])/2
    if abs((hit[0][0]+hit[2][0])/2-hit[1][0])>seed[3]*.3:
        return None
    row=(float(np.mean([r[0]+k*dx for k,r in enumerate(hit)])),float(dx),
         float(np.median([r[1] for r in hit])),float(np.median([r[2] for r in hit])))
    return row,float(qualities.mean())


def resolve_sampling(frames,record):
    """Materialize the one coordinate system used by rim, artwork, cost and ordinal reads."""
    from decision_evidence import button_panel
    observed=record.get("measured_row")
    seed=parameters(observed) if observed else None
    seeds=[seed] if seed else []
    if seed is None or abs(seed[0]-CANONICAL[0])<1.35*BUTTON_PITCH:
        seeds.append(CANONICAL)
    refined=[choice for candidate in seeds if (choice:=refine_open_row(frames,candidate))]
    if refined:
        row,quality=max(refined,key=lambda item:item[1])
        if seed is None:
            record["row_evidence"]={"source":"repeated_preclick_annular_fit"}
        record["measured_row"]=descriptor(row)
        record["preclick_ring_agreement"]=round(quality,3)
    elif seed is not None:
        row=seed
    else:
        return
    sampling=row
    if near_canonical(row):
        sampling=CANONICAL
    else:
        native,native_selected=button_panel(frames,registered=True)
        warped=[normalize_buttons(f,row) for f in frames]
        calibrated,_=button_panel(warped,registered=True)
        # Use the native grid if already completely corroborated at this
        # resolution. Choosing the weaker calibration can shift one whole slot.
        if (len(native)>=3 and all(b["slot"] for b in native) and native_selected is not None
                and len(native)>=len(calibrated) and min(b["rim_support"] for b in native)>=.83):
            sampling=CANONICAL
    record["sampling_row"]=descriptor(sampling)
    record["sampling_method"]="native_rim_agreement" if sampling==CANONICAL else "measured_slot_registration"


def normalize_buttons(frame,row):
    """Rectify each button separately; its measured radius is independent of pitch."""
    if near_canonical(row):
        return frame
    right,pitch,y,radius=row
    out=frame.copy()
    scale=radius/BUTTON_RADIUS
    for i,x in enumerate(BUTTON_X):
        cx=right-(len(BUTTON_X)-1-i)*pitch
        w=2*BUTTON_HALF_WIDTH+1
        h=SIZE[1]-BUTTON_TOP
        transform=np.float32([[scale,0,cx-scale*BUTTON_HALF_WIDTH],[0,scale,y-scale*(BUTTON_Y-BUTTON_TOP)]])
        patch=cv.warpAffine(frame,transform,(w,h),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
        left=x-BUTTON_HALF_WIDTH
        out[BUTTON_TOP:,left:left+w]=patch
    return out


def recent_measurement(frames):
    rows=[r for f in frames if (r:=measure(f)) is not None]
    for seed in rows:
        peers=[r for r in rows if agrees(r,seed)]
        if len(peers)>=2 and len(peers)>=len(frames)/2:
            return tuple(np.median(peers,axis=0))
    return None


def _field_thumbnail(frame):
    h,w=frame.shape[:2]
    part=frame[round(h*.12):round(h*.75),round(w*.17):round(w*.79)]
    return cv.resize(cv.cvtColor(part,cv.COLOR_BGR2GRAY),(24,14),interpolation=cv.INTER_AREA).astype(float)


def _different_view(a,b):
    ac,bc=a-a.mean(),b-b.mean()
    corr=float(np.sum(ac*bc))/max(1.,np.linalg.norm(ac)*np.linalg.norm(bc))
    return corr<.36 and np.median(np.abs(a-b))>28


@lru_cache(maxsize=1)
def native_templates():
    from catalog import ROOT
    with np.load(ROOT/"data"/"replay-ui.npz") as assets:
        return dict(assets)


def scan_causal(capture,fps,viewport,hz,start,end,scenes=None):
    """Only observations up to the last open frame can update its row calibration."""
    first=round(start*fps)
    stop=min(int(capture.get(cv.CAP_PROP_FRAME_COUNT)),round(end*fps))
    step=max(1,round(fps/15))
    capture.set(cv.CAP_PROP_POS_FRAMES,first)
    proposals=[]
    fits=deque(maxlen=9)
    match_rows=deque(maxlen=12)
    recent=deque(maxlen=5)
    prior_frames=deque(maxlen=3)
    prior=None
    last_seen=-100.
    view=None
    last_rect=None
    previous_scene=None
    cut_epoch=0
    match_epoch=0
    weak_count=0
    for i in range(first,stop):
        if not capture.grab():
            break
        if (i-first)%step:
            continue
        ok,raw=capture.retrieve()
        if not ok:
            break
        t=i/fps
        idx=round(t*hz)
        rect=tuple(rect_for(viewport,idx))
        frame=normalized(raw,rect)
        now=_field_thumbnail(frame)
        probe=(i-first)//step
        scene=(scenes or {}).get(idx)
        if scene is None:
            if probe%max(1,round(fps/(2*step)))==0:
                from replay_vision import scene as classify_scene
                scene=classify_scene(frame,native_templates())
            else:
                scene=previous_scene
        # Erase stale calibration at a known match boundary, viewport change,
        # intervening camera cut, or prolonged disappearance. Observe a closing
        # frame against the prior row before discarding it on a cast animation.
        boundary=(last_rect is not None and rect!=last_rect) or (scene in ("draft","gear") and scene!=previous_scene)
        if boundary:
            match_rows.clear()
            match_epoch+=1
        reset=boundary or (
            view is not None and _different_view(view,now))
        view,last_rect,previous_scene=now,rect,scene
        _,edge=edges_for(frame)
        detected=None
        hint=tuple(np.median(match_rows,axis=0)) if match_rows else None
        probe_row=hint if hint is not None else CANONICAL
        plausible=prior is None and supported_score(coverage(edge,probe_row)[-3:])>=.77
        if not reset and scene not in ("draft","gear") and (probe%3==0 or plausible or len(recent)==1):
            detected=measure(frame,prior if prior is not None else hint)
        if reset and not recent:
            fits.clear()
            prior=None
        if detected is not None:
            if prior is None or agrees(detected,prior) or t-last_seen>.6:
                if prior is None or not agrees(detected,prior):
                    fits.clear()
                    recent.clear()
                    for old_t,old_edge in prior_frames:
                        cov=coverage(old_edge,detected)[-3:]
                        old_score=supported_score(cov)
                        if old_score>=.78 and min(cov)>.43:
                            recent.append((old_t,old_score))
                        else:
                            recent.clear()
                fits.append((t,detected))
                prior=tuple(np.median([r for _,r in fits],axis=0))
                if len(fits)>=2 and (hint is None or agrees(detected,hint)):
                    from battle_hud import evidence
                    hud=evidence(frame,native_templates())
                    if len(hud["turn_portraits"])>=3 and (hud["orb_score"]>=.72 or len(hud["bars"])>=3):
                        match_rows.append(prior)
        if prior is not None:
            fit=coverage(edge,prior)[-3:]
            score=supported_score(fit)
            if score>=.78 and min(fit)>.43 and not reset and scene not in ("draft","gear"):
                recent.append((t,score))
                last_seen=t
                weak_count=0
            elif recent:
                peak=float(np.median([v for _,v in recent]))
                if score<min(.75,peak-.17):
                    if len(recent)>=2 and t-recent[-1][0]<=.22 and recent[-1][0]-recent[0][0]>=.055:
                        # Require at least one direct triplet measured for this
                        # layout; history predicts geometry, never menu presence.
                        proposals.append((t,prior,{"source":"causal_measured_circles",
                            "measurements":len(fits),"first_fit_s":round(fits[0][0],3),
                            "last_fit_s":round(fits[-1][0],3),"open_evidence_s":[round(a,3) for a,_ in recent],
                            "pre_rim_score":round(peak,3),"closed_rim_score":round(score,3),"camera_epoch":cut_epoch,
                            "match_epoch":match_epoch,"match_support":bool(hint is not None and agrees(prior,hint))}))
                    recent.clear()
                else:
                    weak_count+=1
                    if weak_count>=3:
                        recent.clear()
        if reset or t-last_seen>3.:
            fits.clear()
            recent.clear()
            prior=None
            if reset:
                cut_epoch+=1
                prior_frames.clear()
        if not reset:
            prior_frames.append((t,edge))
    return proposals
