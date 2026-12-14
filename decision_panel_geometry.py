"""Calibrate a skill-button row and corroborate short panel collapses with the action rail."""
from itertools import combinations
from functools import lru_cache

import cv2 as cv
import numpy as np

from battle_hud import health_bands, turn_order
from decision_viewport import panel_strength, rim_view
from panel_profile import (BUTTON_PITCH, BUTTON_RADII, BUTTON_RADIUS, BUTTON_X, BUTTON_Y,
                           CLOSED_RIM, MIN_RAIL_ICONS, OPEN_RIM, SLOT_QUADRANT, SLOT_RIM,
                           STRICT_QUADRANT, STRICT_RIM)
from replay_viewport import FULL, SIZE, normalized, rect_for
from decision_panel_fit import (descriptor, normalize_buttons, parameters, recent_measurement,
                                row_score, scan_causal, resolve_sampling, _field_thumbnail, _different_view)


_WIDTH,_HEIGHT = SIZE
_SCAN_HZ = 15
_PRE_OFFSETS = (round(-2/_SCAN_HZ,2),round(-1/_SCAN_HZ,3))
_POST_OFFSETS = (.10,.20,.33,.50,.67,.80)
_MIN_SCALE,_MAX_SCALE = .60,1.28
_GROUP_SIZE = 3
_MIN_CORNER_SCORE = CLOSED_RIM
_MIN_CORNER_MEMBER = .65
_STRONG_CORNER_MEMBER = .83
_CORNER_INDEPENDENT_RIM = .90
_PORTRAIT_STEADY_BEFORE,_PORTRAIT_STEADY_AFTER = .80,.83
_MAX_CROSS_PORTRAIT_SIMILARITY = .52


def panel_view(frame, rect):
    x,y,w,h = rect
    if x >= 0 and y >= 0 and x+w <= SIZE[0] and y+h <= SIZE[1]:
        return normalized(frame,rect)
    matrix = np.float32([[w/SIZE[0],0,x],[0,h/SIZE[1],y]])
    return cv.warpAffine(frame,matrix,SIZE,flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)


def _compatible(a,b):
    # Anchor jitter tolerance is proportional to the projected button diameter;
    # extent tolerances preserve a common x/y scale across the recording.
    unit = BUTTON_RADIUS*min(1.,max(a[2],b[2])/_WIDTH)
    tolerance = (unit*.49,unit*.32,unit*.64,unit*.38)
    return all(abs(x-y)<=tol for x,y,tol in zip(a,b,tolerance))


def _letterbox(frame):
    # A uniform outer matte supplies actual bounds. Keep all four sides and
    # validate the proposed game rectangle against its skill buttons and rail.
    span = max(2,round(BUTTON_RADIUS*.15))
    corners = [frame[y,x].reshape(-1,3) for x in (slice(0,span),slice(-span,None))
               for y in (slice(0,span),slice(-span,None))]
    medians = np.median(corners,axis=1)
    color = np.median(medians,axis=0)
    noise = float(np.median(np.abs(corners-medians[:,None,:])))
    if np.max(np.abs(medians-color))>max(9.,3*noise):
        return None
    active = np.any(np.abs(frame.astype(np.int16)-color)>max(20.,5*noise),axis=2)
    required = round(BUTTON_RADIUS*.60)
    xs,ys = np.flatnonzero(active.sum(axis=0)>required),np.flatnonzero(active.sum(axis=1)>required)
    if not xs.size or not ys.size:
        return None
    rect = tuple(map(int,(xs[0],ys[0],xs[-1]-xs[0]+1,ys[-1]-ys[0]+1)))
    x,y,w,h = rect
    if _compatible(rect,FULL) or not .95*_MIN_SCALE*_WIDTH<=w<=_WIDTH or abs(w-h*_WIDTH/_HEIGHT)>BUTTON_RADIUS*.2:
        return None
    return rect


_ANGLES = np.linspace(0,2*np.pi,64,endpoint=False)
_SCALES = np.r_[np.arange(_MIN_SCALE+.05,.951,.025),np.arange(1.075,_MAX_SCALE,.025)]
_PROBE_X = (np.array(BUTTON_X[-_GROUP_SIZE:])[None,:,None,None] +
            BUTTON_RADII[None,None,:,None]*np.cos(_ANGLES))
_PROBE_Y = BUTTON_Y + BUTTON_RADII[None,None,:,None]*np.sin(_ANGLES)
_PROBE_X = np.rint(_WIDTH+(_PROBE_X-_WIDTH)*_SCALES[:,None,None,None]).astype(int)
_PROBE_Y = np.rint(_HEIGHT+(_PROBE_Y-_HEIGHT)*_SCALES[:,None,None,None]).astype(int)
# Keep enough surrounding pixels for Canny and circle fitting even at the
# largest allowed zoom. All array offsets derive from the common HUD profile.
_ROI_LEFT = max(0,int(_PROBE_X.min()-2*BUTTON_RADIUS))
_ROI_TOP = max(0,int(_PROBE_Y.min()-BUTTON_RADIUS))
_PROBE_X -= _ROI_LEFT
_PROBE_Y -= _ROI_TOP


def _corner_panel(frame):
    # Sweep uniform UI scales around the bottom-right anchor without resizing
    # the decoded arena once per scale. Three independently supported circles
    # prevent a pair of scenery edges from calibrating the entire button row.
    gray = cv.cvtColor(frame[_ROI_TOP:,_ROI_LEFT:],cv.COLOR_BGR2GRAY)
    noise = float(np.median(cv.absdiff(gray,cv.medianBlur(gray,3))))
    low = 50+min(18.,max(0.,noise-2.)*2)
    edges = cv.dilate(cv.Canny(gray,low,2.3*low),np.ones((3,3),np.uint8))
    sampled = edges[_PROBE_Y,_PROBE_X].reshape(len(_SCALES),_GROUP_SIZE,len(BUTTON_RADII),4,-1)>0
    quadrant = sampled.mean(axis=-1)
    fit = (.65*quadrant.mean(axis=-1)+.35*quadrant.min(axis=-1)).max(axis=-1)
    score = .55*fit.min(axis=-1)+.45*fit.mean(axis=-1)
    for k in np.argsort(score)[::-1][:3]:
        if score[k]<_MIN_CORNER_SCORE or fit[k].min()<_MIN_CORNER_MEMBER or np.count_nonzero(fit[k]>=_STRONG_CORNER_MEMBER)<2:
            continue
        scale = _SCALES[k]
        w,h = round(_WIDTH*scale),round(_HEIGHT*scale)
        rect = (_WIDTH-w,_HEIGHT-h,w,h)
        if panel_strength(panel_view(frame,rect))>=_CORNER_INDEPENDENT_RIM and len(turn_order(cv.cvtColor(frame,cv.COLOR_BGR2GRAY)))>=MIN_RAIL_ICONS:
            return rect
    return None


def _discover(frame):
    # A paired orb counter and circular row, or three button rims and a rail,
    # estimate an arbitrary inset from independent controls.
    inset = _letterbox(frame)
    if inset:
        view = panel_view(frame,inset)
        if panel_strength(view)>=OPEN_RIM and len(turn_order(cv.cvtColor(view,cv.COLOR_BGR2GRAY)))>=MIN_RAIL_ICONS:
            return inset
    corner = _corner_panel(frame)
    if corner:
        return corner
    fitted = rim_view(frame)
    if fitted and not _compatible(fitted,FULL):
        return tuple(fitted)
    # The mobile HUD can resize its buttons while keeping its rail in place.
    # A tightly right-aligned, regularly spaced row of three circles provides
    # position and scale independently of artwork and background colors.
    left = max(0, round(_WIDTH-(_WIDTH-BUTTON_X[-_GROUP_SIZE]+1.5*BUTTON_RADIUS)*_MAX_SCALE))
    top = max(0, round(_HEIGHT-(_HEIGHT-BUTTON_Y+1.3*BUTTON_RADIUS)*_MAX_SCALE))
    gray = cv.cvtColor(frame[top:,left:],cv.COLOR_BGR2GRAY)
    circles = cv.HoughCircles(cv.GaussianBlur(gray,(5,5),1.1),cv.HOUGH_GRADIENT,1.2,round(.8*BUTTON_RADIUS),
                              param1=95,param2=round(.83*BUTTON_RADIUS),
                              minRadius=round(BUTTON_RADII[0]*_MIN_SCALE),maxRadius=round((BUTTON_RADII[-1]+1)*_MAX_SCALE))
    if circles is None:
        return None
    points = [(x+left,y+top,r) for x,y,r in circles[0]]
    for x,y,r in points:
        for a,b,r2 in points:
            scale = (x-a)/BUTTON_PITCH
            jitter = max(2.,r*.16)
            if not _MIN_SCALE<=scale<=_MAX_SCALE or abs(scale-1)<.065 or abs(y-b)>jitter or abs(r-r2)>1.25*jitter:
                continue
            expected_x = _WIDTH-(_WIDTH-BUTTON_X[-1])*scale
            expected_y = _HEIGHT-(_HEIGHT-BUTTON_Y)*scale
            if abs(x-expected_x)>1.5*jitter or abs(y-expected_y)>1.75*jitter or not BUTTON_RADII[0]-3<=r/scale<=BUTTON_RADII[-1]+3:
                continue
            if not any(abs(u-(a-BUTTON_PITCH*scale))<jitter and abs(v-y)<jitter and abs(rr-r)<1.25*jitter for u,v,rr in points):
                continue
            rect = (round(x-BUTTON_X[-1]*scale),round(y-BUTTON_Y*scale),round(_WIDTH*scale),round(_HEIGHT*scale))
            if panel_strength(panel_view(frame,rect))>=STRICT_RIM and len(turn_order(cv.cvtColor(frame,cv.COLOR_BGR2GRAY)))>=MIN_RAIL_ICONS:
                return rect
    return None


def _consensus(observations):
    if not observations:
        return None,[]
    groups = [[row for row in observations if _compatible(rect,row[1])] for _,rect in observations]
    best = max(groups,key=len)
    rect = tuple(np.rint(np.median([r for _,r in best],axis=0)).astype(int).tolist())
    return rect,best


def _distinct_offsets(sequence, offsets):
    """Offsets addressing the same decoded frame count once in an evidence group."""
    seen = set()
    selected = []
    for offset in offsets:
        if offset in sequence and id(sequence[offset]) not in seen:
            selected.append(offset)
            seen.add(id(sequence[offset]))
    return selected


def align_panel_frames(frames, registration=None):
    """Return pre-click images in a common button coordinate system, plus the chosen rectangle."""
    frames = list({id(frame): frame for frame in frames}.values())
    if registration and registration.get("measured_row"):
        row=parameters(registration.get("sampling_row",registration["measured_row"]))
        return [normalize_buttons(f,row) for f in frames],FULL
    if len(frames)<2 or sum(panel_strength(f)>=OPEN_RIM for f in frames) >= max(2,(len(frames)+1)//2):
        return frames,FULL
    matches = [(i,r) for i,f in enumerate(frames) if (r:=_discover(f))]
    rect,group = _consensus(matches)
    if len(group)<max(2,(len(frames)+1)//2):
        return frames,FULL
    return [panel_view(f,rect) for f in frames],rect


def _portrait(frame):
    from match_tracker import rail_face
    portrait,kind = rail_face(frame)
    if portrait is None or min(portrait.shape[:2]) < 12:
        return None
    image = cv.resize(portrait,(12,12),interpolation=cv.INTER_AREA).astype(np.float32)
    image -= image.mean(axis=(0,1))
    length = np.linalg.norm(image)
    return (kind,image/length) if length > 180 else None


def _verify(sequence,rail_sequence=None):
    from decision_evidence import _read_button
    pre = _distinct_offsets(sequence, _PRE_OFFSETS)
    post = _distinct_offsets(sequence, _POST_OFFSETS)
    if len(pre)!=2 or len(post)<2:
        return None
    common = set(BUTTON_X)
    for t in pre:
        visible = set()
        for x in BUTTON_X:
            coverage,weakest,*_ = _read_button(sequence[t],x)
            if coverage>=SLOT_RIM and weakest>=SLOT_QUADRANT:
                visible.add(x)
        common &= visible
    if not set(BUTTON_X[-2:]) <= common or sum(panel_strength(sequence[t])<=.78 for t in post[:3]) < 2:
        return None
    rail_sequence = sequence if rail_sequence is None else rail_sequence
    if len(turn_order(cv.cvtColor(rail_sequence[pre[-1]],cv.COLOR_BGR2GRAY)))<MIN_RAIL_ICONS:
        return None
    icons = {t:_portrait(rail_sequence[t]) for t in pre+post}
    a,b = (icons[t] for t in pre)
    if not a or not b or a[0]!=b[0] or float(np.vdot(a[1],b[1]))<_PORTRAIT_STEADY_BEFORE:
        return None
    for first,last in combinations(post,2):
        c,d = icons[first],icons[last]
        if not c or not d or c[0]!=d[0] or c[0]!=a[0] or last-first<.09:
            continue
        steady = float(np.vdot(c[1],d[1]))
        differs = max(float(np.vdot(early[1],late[1])) for early in (a,b) for late in (c,d))
        if steady>=_PORTRAIT_STEADY_AFTER and differs<=_MAX_CROSS_PORTRAIT_SIMILARITY:
            return {"button_x":sorted(common),"pre_offsets_s":pre,"changed_portrait_offsets_s":[first,last],
                    "portrait_kind":c[0],"post_agreement":round(steady,3),"pre_post_similarity":round(differs,3)}
    return None


def _samples(capture,fps,t,viewport,hz,rect,start,end):
    offsets = (-.25,-.18,-.10,-.05)+_PRE_OFFSETS+_POST_OFFSETS
    idx = {}
    for offset in offsets:
        if start <= t + offset < end:
            idx.setdefault(round((t + offset) * fps), []).append(offset)
    if not idx:
        return {},{}
    capture.set(cv.CAP_PROP_POS_FRAMES,min(idx))
    out,original = {},{}
    for i in range(min(idx),max(idx)+1):
        if not capture.grab():
            break
        if i in idx:
            ok,raw = capture.retrieve()
            if ok:
                canonical = normalized(raw,rect_for(viewport,round(i/fps*hz)))
                panel = panel_view(canonical,rect)
                for offset in idx[i]:
                    original[offset] = canonical
                    out[offset] = panel
    return out,original


def _frozen_field(sequence):
    """Only the button layer changed throughout the corroboration window."""
    if -.067 not in sequence or .67 not in sequence or .80 not in sequence:
        return False
    def field(frame):
        h,w = frame.shape[:2]
        region = frame[round(.095*h):round(.815*h),round(.10*w):round(.99*w)]
        return cv.resize(region,None,fx=.125,fy=.125,interpolation=cv.INTER_AREA).astype(np.int16)
    base = field(sequence[-.067])
    jitter = np.abs(field(sequence.get(-.13,sequence[-.067]))-base).max(axis=2)
    codec_floor = min(4.,float(np.median(jitter)))
    for t in (.20,.50,.67,.80):
        if t not in sequence:
            return False
        delta = np.abs(field(sequence[t])-base).max(axis=2)
        if np.mean(delta>10+codec_floor)>.005 or np.percentile(delta,95)>3+codec_floor:
            return False
    return True


def _sustained_mobile_row(sequence,original):
    # A repeated actor need not yield a different portrait. In that case demand
    # three stable menu icons (including disabled buttons), disappearance of the
    # whole row, and two independent battle indicators on the unscaled source.
    from decision_evidence import _read_button
    times = _PRE_OFFSETS+_POST_OFFSETS[:3]
    if any(t not in sequence for t in times) or _frozen_field(original):
        return None
    for t in times[:2]:
        for x in BUTTON_X[-3:]:
            fit,weak,*_ = _read_button(sequence[t],x)
            if fit<STRICT_RIM or weak<STRICT_QUADRANT:
                return None
    for x in BUTTON_X[-3:]:
        cy,interior = round(BUTTON_Y),round(BUTTON_RADIUS/2)
        patches=[cv.resize(sequence[t][cy-interior:cy+interior,x-interior:x+interior+1],(12,12),interpolation=cv.INTER_AREA)
                 for t in times[:2]]
        if np.mean(cv.absdiff(*patches))>13 or patches[0].std()<8:
            return None
    if any(panel_strength(sequence[t])>.77 for t in times[2:]):
        return None
    rail_counts = [len(turn_order(cv.cvtColor(original[t],cv.COLOR_BGR2GRAY))) for t in (-.067,.20)]
    bar_counts = [len(health_bands(original[t])) for t in (-.067,.20)]
    if min(rail_counts)<4 or min(bar_counts)<2:
        return None
    return {"stable_button_x":list(BUTTON_X[-3:]),"pre_offsets_s":list(times[:2]),"collapsed_offsets_s":list(times[2:]),
            "battle_hud_offsets_s":[-.067,.20],"visible_rail_icons":rail_counts,"visible_health_bars":bar_counts}


def _scan(capture,fps,viewport,hz,start,end,rect,discover=False,scenes=None):
    first = round(start*fps)
    last = min(int(capture.get(cv.CAP_PROP_FRAME_COUNT)),round(end*fps))
    step = max(1,round(fps/_SCAN_HZ))
    capture.set(cv.CAP_PROP_POS_FRAMES,first)
    reliable,short,layouts = [],[],[]
    began = high = None
    recent_layouts=[]
    local_rect=local_start=local_high=None
    previous_view=previous_rect=None
    for i in range(first,last):
        if not capture.grab():
            break
        if (i-first)%step:
            continue
        ok,raw = capture.retrieve()
        if not ok:
            break
        t = i/fps
        source_rect=tuple(rect_for(viewport,round(t*hz)))
        canonical = normalized(raw,source_rect)
        score = panel_strength(panel_view(canonical,rect))
        view=_field_thumbnail(canonical) if discover else None
        boundary=discover and ((previous_rect is not None and source_rect!=previous_rect) or
                               (scenes or {}).get(round(t*hz)) in ("draft","gear"))
        cut=discover and previous_view is not None and _different_view(previous_view,view)
        previous_view,previous_rect=view,source_rect
        if discover and not boundary and (i-first)%(step*7)==0 and (score<OPEN_RIM or local_rect):
            candidate = _discover(canonical)
            if candidate:
                recent_layouts=[(s,r) for s,r in recent_layouts if t-s<2 and _compatible(candidate,r)]
                recent_layouts.append((t,candidate))
                if len(recent_layouts)>=2:
                    fitted=tuple(np.median([r for _,r in recent_layouts],axis=0).round().astype(int).tolist())
                    if local_rect is not None and not _compatible(fitted,local_rect):
                        local_start=local_high=None
                    local_rect=fitted
        if local_rect is not None:
            value=panel_strength(panel_view(canonical,local_rect))
            if value>=OPEN_RIM and not boundary:
                local_start=t if local_start is None else local_start
                local_high=t
            elif value<=CLOSED_RIM and local_start is not None:
                if t-local_high<=.21 and local_high-local_start>=.04:
                    layouts.append((t,local_rect,local_high-local_start>=.15,
                                    {"source":"forward_repeated_hud_registration","first_fit_s":round(recent_layouts[0][0],3),
                                     "last_fit_s":round(recent_layouts[-1][0],3),"measurements":len(recent_layouts)}))
                local_start=local_high=None
            elif local_high is not None and t-local_high>.24:
                local_start=local_high=None
        if boundary or cut or recent_layouts and t-recent_layouts[-1][0]>1.25:
            recent_layouts=[]
            local_rect=local_start=local_high=None
        if score>=OPEN_RIM:
            if began is None:
                began=t
            high=t
        elif score<=CLOSED_RIM and began is not None:
            if t-high<=.21 and (not reliable or t-reliable[-1]>.45):
                if high-began>=.15:
                    reliable.append(t)
                elif high-began>=.04:
                    short.append(t)
            began=high=None
        elif high is not None and t-high>.24:
            began=high=None
    return reliable,short,layouts


@lru_cache(maxsize=1)
def _battle_templates():
    from catalog import ROOT
    with np.load(ROOT/"data"/"replay-ui.npz") as assets:
        return dict(assets)


def _fitted_closure(sequence,row):
    from battle_hud import evidence
    before=_distinct_offsets(sequence, _PRE_OFFSETS)
    after=_distinct_offsets(sequence, _POST_OFFSETS[:3])
    if len(before)!=2 or len(after)<2 or _frozen_field(sequence):
        return None
    pre_scores=[row_score(sequence[t],row) for t in before]
    post_scores=[row_score(sequence[t],row) for t in after]
    if min(pre_scores)<.69 or np.median(post_scores)>min(.75,np.median(pre_scores)-.16):
        return None
    # Check stable local button artwork in two different native instants and
    # its disappearance. A global cut or common circular scenery is insufficient.
    right,pitch,y,r=row
    span=max(5,round(r*.46))
    changed=0
    for x in [right-pitch*k for k in range(3)]:
        cx,cy=round(x),round(y)
        pieces=[cv.resize(sequence[t][cy-span:cy+span+1,cx-span:cx+span+1],(10,10),
                          interpolation=cv.INTER_AREA).astype(float) for t in before+after]
        if pieces[0].std()<8:
            continue
        noise=float(np.mean(abs(pieces[0]-pieces[1])))
        change=float(np.median([np.mean(abs(pieces[1]-p)) for p in pieces[2:]]))
        if noise<=15 and change>max(18.,2.1*noise):
            changed+=1
    if changed<2:
        return None
    frame=sequence[before[-1]]
    s=pitch/BUTTON_PITCH
    global_rect=(round(right-BUTTON_X[-1]*s),round(y-BUTTON_Y*s),round(SIZE[0]*s),round(SIZE[1]*s))
    for candidate in [frame,panel_view(frame,global_rect)]:
        hud=evidence(candidate,_battle_templates())
        rail,bars,orb=len(hud["turn_portraits"]),len(hud["bars"]),hud["orb_score"]
        if rail>=3 and orb>=.72 or rail>=5 and bars>=3:
            return {"visible_rail_icons":rail,"visible_health_bars":bars,"orb_score":orb,
                    "stable_icons_that_disappeared":changed,"pre_rim_scores":[round(v,3) for v in pre_scores],
                    "post_rim_scores":[round(v,3) for v in post_scores]}
    return None


def panel_closes(capture,fps,viewport,hz,start,end,diagnostics=None,scenes=None):
    """Keep the original sustained row detector. Extra closures require an independent portrait change."""
    initial,short,local_layouts = _scan(capture,fps,viewport,hz,start,end,FULL,True,scenes)
    measured=scan_causal(capture,fps,viewport,hz,start,end,scenes)
    accepted = []
    for t in initial:
        sequence,_ = _samples(capture,fps,t,viewport,hz,FULL,start,end)
        if not _frozen_field(sequence):
            accepted.append(t)
    candidates = [(t,FULL,False,{}) for t in short]+local_layouts
    for t,rect,sustained,layout_history in sorted(candidates,key=lambda row:row[0]):
        if any(abs(t-old)<=.45 for old in accepted):
            continue
        sequence,original = _samples(capture,fps,t,viewport,hz,rect,start,end)
        evidence = _verify(sequence)
        if not evidence and rect!=FULL:
            evidence = _verify(sequence,original)
        method = "button_row_and_acting_portrait_change"
        if not evidence and sustained and rect!=FULL and not _frozen_field(sequence):
            # A matte visible both before and after the collapse registers the
            # entire battle independently of the button row. A character can
            # retain the next turn; the ordinary sustained rule applies to this
            # calibrated viewport just as it does to a full-frame recording.
            checked = [dt for dt in (-.13,-.067,.20,.33) if dt in original and
                       (bounds:=_letterbox(original[dt])) and _compatible(bounds,rect)]
            if len(checked)==4 and len(turn_order(cv.cvtColor(sequence[-.067],cv.COLOR_BGR2GRAY)))>=MIN_RAIL_ICONS:
                method = "sustained_row_in_verified_letterbox"
                evidence = {"matte_observation_offsets_s":checked}
            else:
                evidence = _sustained_mobile_row(sequence,original)
                if evidence:
                    method = "sustained_scaled_row_and_battle_hud"
        if evidence:
            accepted.append(t)
            if diagnostics is not None:
                diagnostics[round(t,3)] = {"method":method,
                                            "panel_xywh":list(rect),**evidence}
                if layout_history:
                    diagnostics[round(t,3)]["registration_history"]=layout_history
    for t,row,observations in measured:
        previous=min(accepted,key=lambda x:abs(x-t),default=None)
        if previous is not None and abs(previous-t)<=.45:
            if abs(previous-t)<=.10 and diagnostics is not None:
                rec=diagnostics.setdefault(round(previous,3),{"method":"sustained_button_row"})
                if observations["last_fit_s"]<=previous:
                    rec.update(measured_row=descriptor(row),row_evidence=observations)
                    seq,_=_samples(capture,fps,previous,viewport,hz,FULL,start,end)
                    verification=_fitted_closure(seq,row)
                    if verification:
                        rec["verification"]=verification
            continue
        if observations["measurements"]<2 and not observations["match_support"]:
            continue
        seq,_=_samples(capture,fps,t,viewport,hz,FULL,start,end)
        check=_fitted_closure(seq,row)
        if check:
            accepted.append(t)
            if diagnostics is not None:
                diagnostics[round(t,3)]={"method":"measured_row_collapse_and_battle_hud","measured_row":descriptor(row),
                                         "row_evidence":observations,"verification":check}
    if diagnostics is not None:
        for t in accepted:
            existing=diagnostics.setdefault(round(t,3),{"method":"sustained_button_row"})
            seq,_=_samples(capture,fps,t,viewport,hz,FULL,start,end)
            if "measured_row" not in existing:
                fit=recent_measurement([seq[dt] for dt in _distinct_offsets(seq, _PRE_OFFSETS)])
                if fit:
                    existing.update(measured_row=descriptor(fit),row_evidence={"source":"two_local_preclick_fits",
                                    "last_fit_s":round(t+_PRE_OFFSETS[-1],3)})
            preclick = _distinct_offsets(seq, (-.25,-.18,-.10,-.05))
            resolve_sampling([seq[dt] for dt in preclick],existing)
            if existing.get("sampling_row"):
                row=parameters(existing["sampling_row"])
                existing["sampling_pre_scores"]=[round(row_score(seq[dt],row),3) for dt in _PRE_OFFSETS if dt in seq]
                existing["sampling_post_scores"]=[round(row_score(seq[dt],row),3) for dt in _POST_OFFSETS[:3] if dt in seq]
    return sorted(accepted)
