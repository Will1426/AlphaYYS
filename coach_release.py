"""Correlate a player's last visible choice with an observed manual release.

All coordinates are normalized viewport pixels. No input hooks or suggested
actions. A command target and the recipients of its effects are separate facts.
"""
from collections import deque
from math import dist

import cv2 as cv
import numpy as np

from decision_preclick_panel import _flare, _flank_light
from panel_profile import BUTTON_X, BUTTON_Y


def pointer(frame):
    """Arrow hotspot. Require a coloured dot AND a light wedge with a dark outline."""
    blue = cv.inRange(frame, (178, 70, 0), (255, 211, 95))
    orange = cv.inRange(frame, (0, 56, 172), (99, 188, 255))
    mask = blue | orange
    y, x = np.where((cv.blur(mask, (3, 3)) >= 105) & (mask != 0))
    valid = (x > 10) & (y > 14) & (x+7 < frame.shape[1]) & (y+5 < frame.shape[0])
    x, y = x[valid], y[valid]
    if not len(x) or len(x) > 48000:
        return None
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    def mean(offsets, scale):
        return np.mean([gray[y+round(dy*scale), x+round(dx*scale)] for dx, dy in offsets], axis=0)

    hits = []
    for scale in (1., .80):
        body = mean([(-4,-8),(-4,-6),(-4,-4),(-4,-2),(-2,-6),(-2,-4),(0,-4)], scale)
        edge = mean([(-6,-9),(-6,-6),(-6,-3),(-6,0),(-3,-10),(-1,-8),(1,-6),(3,-4),(3,-2),(2,1)], scale)
        score = body - edge
        for j in np.flatnonzero((body > 184) & (score >= 122)):
            hits.append((int(score[j]), (int(x[j])-round(5*scale), int(y[j])-round(11*scale))))
    if not hits:
        return None
    best, tip = max(hits)
    if any(s >= best-12 and dist(p, tip) > 10 for s, p in hits):
        return None
    return tip


def landing(samples, closed):
    """Require two consecutive hits. The pointer may depart during the last video frame."""
    for a, b in zip(samples[-2::-1], samples[::-1]):
        if closed-b["t"] > .55:
            break
        p, q = a["tip"], b["tip"]
        if p and q and 0 < b["t"]-a["t"] <= .42 and dist(p, q) <= 9:
            return b


def button_centres(count):
    return BUTTON_X if count == 4 else BUTTON_X[1:count+1]


def choice(samples, last):
    """Paired chevrons persist over the chosen skill, including on free casts."""
    row = samples[-1]["row"]
    xs = button_centres(row.get("command_count") or 3)
    blocked = set(row.get("disabled_buttons", ()))
    bright = np.array([s["lights"] for s in samples[-4:]])
    if len(bright) < 2:
        return None
    levels = np.median(bright, axis=0)
    i = int(levels.argmax())
    chosen = i+1 if (levels[i] >= 21 and np.count_nonzero(bright[:,i] >= 20) >= 2
                     and levels[i]-max(np.delete(levels, i), default=-100.) >= 9) else None
    on_button = None
    if last:
        on_button = next((idx for idx, x in enumerate(xs, 1)
                          if dist(last["tip"], (x, BUTTON_Y)) <= 26), None)
    if on_button and not chosen:
        # A just-changed selection must be visible on BOTH final samples.
        recent = bright[-2:]
        if (recent[-1,on_button-1] >= 34 and recent[-2,on_button-1] >= 15
                and all(int(a.argmax())+1 == on_button for a in recent)):
            chosen = on_button
    if chosen and on_button and chosen != on_button:
        return None
    slot = chosen or on_button
    if slot and slot not in blocked:
        return slot, bool(chosen), bool(on_button)


def selected_skill(row, slot, catalog, events, release):
    """Prefer the actual menu path. Fill a missed icon only for a unique, direct button."""
    paths = row.get("skill_paths") or {}
    if any(str(v).startswith(f"{slot}-") for v in paths.values()):
        return None
    owner = row["actor"]
    pool = [a for a in catalog.skills.get(owner, ()) if a.get("scope") != "passive"]
    all_skills = pool
    shown = {k for k, v in paths.items() if str(v) == str(slot)}
    if shown:
        pool = [a for a in pool if a["name"] in shown]
    else:
        pool = [a for a in pool if a.get("slot") == slot and a.get("availability") != "loadout"]
    # A dark third button alone is not evidence of the transformed basic.
    if owner == "鬼王酒吞童子" and slot == 1 and shown <= {"焚天"} and 3 in row.get("disabled_buttons", ()):
        # Appending the release to the rolling event deque can evict the
        # transformation itself. Merge the last panel snapshot by frame.
        history = {e["frame"]: e for source in (row.get("actions") or (), events)
                   for e in source if e.get("side") == "ally" and e.get("actor") == owner
                   and e.get("frame", release) < release}
        previous = [history[f] for f in sorted(history)]
        for e in reversed(previous[-2:]):
            if not e.get("confirmed"):
                break
            if e.get("skill") == "天火怒焱":
                enhanced = [a for a in all_skills if a["name"] == "烈焰焚天"]
                if enhanced:
                    pool = enhanced
                break
            if e.get("skill") != "烈焰焚天":
                break
    if len(pool) == 1:
        return pool[0]


def tone(area):
    return area[:,:,0].astype(np.float32)-area[:,:,2]


def ring_fade(frame, after, point, side):
    """Look for the friendly/enemy selector fading near the pointer, not for HP loss."""
    x, y = point
    if not (90 <= x <= 763 and 60 <= y <= 410):
        return None
    sign = 1 if side == "ally" else -1
    # Some recordings invert red and blue in the whole HUD.
    if tone(frame[423:464,15:57]).mean() > 55 and tone(frame[96:382,808:833]).mean() > 28:
        sign *= -1
    region = np.s_[y-43:y+26, x-36:x+37]
    old = sign*tone(frame[region])
    delta = old-sign*tone(after[region])
    # A cursor disappearing changes just a few pixels. Require a disk-sized area.
    score = cv.blur(np.minimum(delta.clip(0,100), (old+15).clip(0,100)), (17,17))
    _, strength, _, (u,v) = cv.minMaxLoc(score[10:-10,12:-12])
    if strength >= 17:
        return (x-24+u, y-33+v)


def point_target(row, side, tip, ring, faces):
    """Bind only if a single visible lane fits both points. Never pick a middle overlap."""
    if not ring or side not in ("ally", "enemy") or dist(tip, ring) > 37:
        return None
    slots = []
    for seat in row.get("slots", ()):
        if not seat["slot"].startswith(side+"-") or not seat.get("position"):
            continue
        x, y = seat["position"]
        if (abs(tip[0]-x) <= 37 and abs(ring[0]-x) <= 33 and 6 <= ring[1]-y <= 92
                and 2 <= tip[1]-y <= 104):
            slots.append(seat)
    if len(slots) != 1:
        return None
    seat = slots[0]
    if seat["slot"] in ("enemy-3", "enemy-4") and not all(
            s.get("position") for s in row["slots"] if s["slot"] in ("enemy-3", "enemy-4")):
        return None
    if (seat.get("conflict") or seat.get("life") == "dead"
            or seat.get("hp") == 0 or not seat.get("registered")):
        return None
    key = seat["slot"]
    target = dict(mode="select_unit", side=side, slot_id=key)
    name = faces.identity(row, key)
    if name:
        target["unit"] = name
    return target


def _accepted(row, side, key, faces, name=None):
    """A command records what was selected, never overrides a KO or a conflicting ID."""
    seat = next((s for s in row["slots"] if s["slot"] == key), None)
    if (not key.startswith(side+"-") or not seat or seat.get("conflict")
            or seat.get("life") == "dead" or seat.get("hp") == 0):
        return None
    known = faces.identity(row, key)
    if name and (known not in (None, name) or seat.get("unit") not in (None,name)):
        return None
    result = dict(mode="select_unit", side=side, slot_id=key)
    if known or name:
        result["unit"] = known or name
    return result


def blink_target(sample, side, ring, faces):
    """A pulse must agree with the same command's final stationary pointer and selector."""
    from coach_capsules import LAYOUTS
    row, tip = sample["row"], sample["tip"]
    hint = row.get("rail_blink") or {}
    key = hint.get("slot", "")
    if (not ring or not tip or not key.startswith(side+"-") or hint.get("cycles",0)<2
            or not -.025 <= sample["t"]-hint.get("returned",-100.) <= .85
            or dist(tip,ring)>37 or row.get("camera") != "ally_near"):
        return None
    seat = next((s for s in row["slots"] if s["slot"] == key), None)
    if not seat:
        return None
    # Logical command seats stay fixed after a death. Never compress the lanes.
    pos = seat.get("position")
    index = int(key[-1])-1
    lanes = [pos] if pos else [(layout[side][index][0]+33,layout[side][index][1]) for layout in LAYOUTS]
    if not any(abs(tip[0]-x)<=38 and abs(ring[0]-x)<=36
               and 0 <= tip[1]-y <=104 and 0 <= ring[1]-y <=95 for x,y in lanes):
        return None
    if not pos and not hint.get("unit"):
        return None
    return _accepted(row, side, key, faces, hint.get("unit"))


def _large_faces(frame):
    # The picker is independent of the waiting rail and the ground HP bars.
    gray = cv.cvtColor(frame[:151,310:560], cv.COLOR_BGR2GRAY)
    found = cv.HoughCircles(gray, cv.HOUGH_GRADIENT, 1, 27, param1=95, param2=25,
                            minRadius=30, maxRadius=42)
    if found is None:
        return []
    return [(310+int(round(x)),int(round(y))) for x,y,r in found[0] if y>=30]


def _large_id(frame, centre, side, faces, row, corroborate=None):
    from coach_blink import identify
    from coach_queue import disk
    x,y = centre
    views = np.stack([disk(frame,x+dx,y+dy,r) for dx in (-4,-2,0,2,4)
                      for dy in (-4,-2,0,2,4) for r in (20,24,28,32,35) if y+dy>=r])
    return identify(views,faces,side,row,large=True,corroborate=corroborate)


def central_target(samples, last, post, side, ring, picker, faces):
    """Disambiguate the two middle enemy seats with a disappearing, identified picker."""
    if side != "enemy" or not last or not last["tip"]:
        return None
    tip, row = last["tip"], last["row"]
    if row.get("camera") != "ally_near" or not 350<=tip[0]<=520:
        return None
    seats = {s["slot"]:s for s in row["slots"]}
    front, master = seats.get("enemy-3",{}), seats.get("enemy-4",{})
    if not picker:
        if not ring or not all(s.get("position") and s.get("registered")
                               and not s.get("conflict") and s.get("life") != "dead"
                               for s in (front,master)):
            return None
        fx,fy = front["position"]
        mx,my = master["position"]
        if (fy-my<15 or abs(fx-mx)>24 or dist(tip,ring)>27
                or not all(abs(u-fx)<=25 and 24<=v-fy<=74 and v-my>=63 for u,v in (tip,ring))):
            return None
    # A tap on the enlarged disk must be well inside ONE disk. A tap below it
    # can select the frontline only if the separate commander is positively ID'd.
    centres = _large_faces(last["frame"])
    if picker:
        nearby = sorted((dist(tip,c),c) for c in centres)
        if not nearby or nearby[0][0]>23 or (len(nearby)>1 and nearby[1][0]<42):
            return None
        centre = nearby[0][1]
    else:
        if len(centres)!=1 or abs(centres[0][0]-mx)>30 or centres[0][1]>=my-23:
            return None
        centre = centres[0]
    if any(dist(centre,c)<20 for c in _large_faces(post)):
        return None
    votes = []
    unbound = []
    for s in samples:
        if s["t"]>last["t"] or s["row"].get("actor")!=row.get("actor"):
            continue
        nearby=[c for c in _large_faces(s["frame"]) if dist(centre,c)<=12]
        if len(nearby)!=1:
            continue
        result = _large_id(s["frame"], nearby[0], side, faces, row)
        if result:
            votes.append(result)
        else:
            unbound.append((s["frame"],nearby[0]))
    if len(votes)==1 and picker and votes[0][0]=="enemy-4" and votes[0][1]:
        for im,c in unbound:
            if _large_id(im,c,side,faces,row,corroborate=votes[0][1])==votes[0]:
                votes.append(votes[0])
                break
    if len(votes)<2 or len(set(votes))!=1:
        return None
    key,name = votes[0]
    if not picker:
        if key!="enemy-4" or master.get("unit") not in (None,name):
            return None
        key,name = "enemy-3",None
    if key in ("enemy-3","enemy-4"):
        return _accepted(row,side,key,faces,name)


def beam(frame, side):
    """A tall, parallel-sided selection beam projected from the top of the court."""
    def edges(im):
        # Suppress the staircase and HUD lettering. Test both edges of the shaft.
        light = cv.cvtColor(im[:150], cv.COLOR_BGR2GRAY)
        return cv.Sobel(cv.blur(light,(3,7)),cv.CV_32F,1,0,ksize=3)/4.
    grad = edges(frame)
    use = (np.abs(grad)>8)
    found = []
    ys = np.arange(4,138,2)[:,None]
    xs = np.arange(4,800)
    strengths = np.sign(grad)*use
    for m in np.arange(-.33,.331,.015):
        x = xs + np.rint((ys-72)*m).astype(int)
        values = strengths[ys, x.clip(0,851)]
        scores = (values[:,1:]+values[:,:-1]).sum(axis=0)
        for j in np.flatnonzero(np.abs(scores)>=60):
            found.append((int(scores[j]),int(xs[j]),float(m)))
    if len(found)>180:
        return None
    pairs = []
    lo,hi = (52,124) if side=="ally" else (33,78)
    for a,l,u in found:
        for b,r,v in found:
            if a<=0 or b>=0 or not lo<=r-l<=hi or abs(u-v)>.084:
                continue
            x,m = (r+l)/2,(u+v)/2
            if abs(m+(x-426)*.00062)>.11:
                continue
            pairs.append((min(a,-b), x, m))
    if not pairs:
        return None
    best, x, m = max(pairs)
    if any(score>=.75*best and abs(x-p)>24 for score,p,q in pairs):
        return None
    return float(x),float(m)


def paired_flare(samples):
    """Two adjacent, individually dominant marks during the last selection pulse."""
    votes = []
    for s in samples[-4:]:
        values = s["lights"]
        i = int(np.argmax(values))
        level = values[i]
        rest = max(values[:i]+values[i+1:],default=-100.)
        votes.append(i+1 if level>=20 and level-rest>=9 else None)
    slots = {v for v in votes if v}
    if len(slots)!=1:
        return
    slot = next(iter(slots))
    if (slot not in samples[-1]["row"].get("disabled_buttons",())
            and any(a==b==slot for a,b in zip(votes,votes[1:]))):
        return slot,True,False


def pulse_landing(samples, last, side, ring, closing, faces):
    """A repeated named pulse can identify a covered flank, never a hover alone."""
    if not last or not last.get("tip") or last["row"].get("camera") != "ally_near":
        return None
    tip = last["tip"]
    seen = []
    for s in samples[-4:]:
        if s["row"].get("camera") != "ally_near":
            return None
        if s["t"] > last["t"] and s.get("tip") and dist(s["tip"],tip)>24:
            return None
        hint = s["row"].get("rail_blink") or {}
        if hint.get("unit") and -.03 <= s["t"]-hint.get("returned",-100.) <= .8:
            seen.append(hint)
    if not seen or len({(h["slot"],h["unit"],h["index"]) for h in seen}) != 1:
        return None
    h = max(seen,key=lambda v:v["returned"])
    key = h["slot"]
    if (not key.startswith(side+"-") or key[-1:] not in tuple("1256")
            or not -.32 <= last["t"]-h["returned"] <= 1.
            or (closing and (closing.get("index")!=h["index"] or closing.get("slot") not in ("",None,key)))):
        return None
    x,y = tip
    from coach_capsules import LAYOUTS
    u,v = LAYOUTS[0][side][int(key[-1])-1]
    if abs(x-u-33)>46 or not (-8 <= y-v <= (156 if side=="ally" else 85)):
        return None
    if ring and (dist(ring,tip)>37 or abs(ring[0]-u-33)>40):
        return None
    if max(a["cycles"] for a in seen) < (2 if ring else 3):
        return None
    return _accepted(samples[-1]["row"],side,key,faces,h["unit"])


def staggered_flare(samples, last):
    """At 4 Hz the two chevrons often alternate with blank frames."""
    if not last or not (80<=last["tip"][0]<=760 and 30<=last["tip"][1]<=450):
        return None
    peaks = []
    for s in samples[-5:]:
        values=s["lights"]
        i=int(np.argmax(values))
        if values[i]>=20:
            if values[i]-max(values[:i]+values[i+1:],default=-100.)<9:
                return None
            peaks.append((i+1,s["t"]))
    if (len(peaks)>=2 and len({n for n,_ in peaks})==1 and samples[-1]["t"]-peaks[-1][1]<=.52
            and peaks[-1][0] not in samples[-1]["row"].get("disabled_buttons",())):
        return peaks[-1][0], True, False


def target_disc(frame, tip, side):
    """Small coloured selection marker under the cursor, not an effect recipient."""
    x,y=tip
    if not (68<=x<=760 and 100<=y<=453):
        return None
    top=max(0,y-48)
    patch=frame[top:min(y+46,480),x-47:x+48]
    gray=cv.cvtColor(patch,cv.COLOR_BGR2GRAY)
    circles=cv.HoughCircles(gray,cv.HOUGH_GRADIENT,1,16,param1=65,param2=12,
                            minRadius=10,maxRadius=17)
    if circles is None:
        return None
    hsv=cv.cvtColor(patch,cv.COLOR_BGR2HSV)
    pts=[]
    for a,b,r in np.rint(circles[0]).astype(int):
        if not (r<=a<patch.shape[1]-r and r<=b<patch.shape[0]-r):
            continue
        pos=int(a+x-47),int(b+top)
        if dist(pos,tip)>26:
            continue
        h,s,v=hsv[b-r:b+r+1,a-r:a+r+1].transpose(2,0,1)
        yy,xx=np.ogrid[-r:r+1,-r:r+1]
        annulus=(xx**2+yy**2<=r*r)&(xx**2+yy**2>=(r-6)**2)
        hue=(h>=75)&(h<=108) if side=="ally" else (h<=24)|(h>=174)
        if np.mean((hue & (s>40) & (v>118))[annulus])>=(.26 if side=="ally" else .54):
            pts.append(pos)
    return pts[0] if len(pts)==1 else None


def repeated_disc(last, prior, after, side, faces):
    if not prior or last["row"].get("camera")!="ally_near":
        return None
    tip=last["tip"]
    a,b=(target_disc(p["frame"],tip,side) for p in (last,prior))
    if not a or not b or dist(a,b)>10 or target_disc(after,tip,side):
        return None
    row=last["row"]
    key=None
    if side=="ally" and min(tip[1],a[1])>=399 and abs(tip[0]-426)<34 and abs(a[0]-426)<32:
        # The commander is the only holder behind the allied frontline.
        key="ally-4"
    elif side=="ally" and 315<=a[1]<=404:
        for i,x in ((1,140),(2,295),(5,563),(6,715)):
            if abs(a[0]-x)<=32 and abs(tip[0]-x)<=38:
                key=f"ally-{i}"
    elif side=="enemy" and 144<=a[1]<=222:
        for i,x in ((1,585),(2,511),(5,351),(6,277)):
            if abs(a[0]-x)<=23 and abs(tip[0]-x)<=27:
                key=f"enemy-{i}"
    if key:
        seat=next((z for z in row["slots"] if z["slot"]==key),{})
        if not (seat.get("identity") or seat.get("registered")):
            return None
        if any(p.get("slot") and p["slot"]!=key for s in (last,prior)
               for p in [s["row"].get("rail_blink") or {}]):
            return None
        if any(z["slot"]!=key and z["slot"].startswith(side+"-") and z.get("registered")
               and z.get("position") and abs(z["position"][0]-a[0])<=30 and
               0<=a[1]-z["position"][1]<=86 for z in row["slots"]):
            return None
        return _accepted(row,side,key,faces)


def without_pointer(samples, post, side, closing, faces):
    """Only called at a confirmed panel release, never on a mouse hover."""
    if len(samples)<2 or any(s.get("tip") for s in samples[-2:]):
        return None
    a,b = samples[-2:]
    row = b["row"]
    if row.get("camera")!="ally_near" or a["row"].get("camera")!="ally_near":
        return None
    pulse = row.get("rail_blink") or {}
    if pulse and closing and (pulse.get("index")!=closing.get("index")
                             or closing.get("slot") and pulse["slot"]!=closing["slot"]):
        return None
    hint = pulse or closing or {}
    key = hint.get("slot","")
    if key and not key.startswith(side+"-"):
        return None
    anonymous = not key and hint.get("index")
    if anonymous:
        from coach_blink import side_at
        if any(side_at(s["frame"][62:312,798:843],anonymous-1)!=side for s in (a,b)):
            return None
    # A one-cycle return only counts when the ring on that specific
    # independently identified seat also disappears on release.
    anchored = key and not key.endswith("?")
    if not anchored:
        beam_pair = [beam(s["frame"],side) for s in (a,b)]
        if not all(beam_pair) or abs(beam_pair[0][0]-beam_pair[1][0])>9:
            return None
    previous = {s["slot"]:s for s in a["row"].get("slots",())}
    options = []
    for seat in row["slots"]:
        slot = seat["slot"]
        if not slot.startswith(side+"-") or (anchored and key!=slot):
            continue
        if not anchored and slot in ("enemy-3","enemy-4"):
            continue
        old = previous.get(slot,{})
        if any(s.get("conflict") or s.get("life")=="dead" or s.get("hp")==0 for s in (old,seat)):
            continue
        if all(s.get("position") and s.get("registered") for s in (old,seat)):
            pa, pb = old["position"],seat["position"]
        elif anonymous and old.get("lane_trace") and seat.get("lane_trace"):
            # A sliver can corroborate a beam + two fading rings + rail gap.
            # It is never used as a quantitative HP or revival observation.
            pa, pb = old["lane_trace"],seat["lane_trace"]
        else:
            continue
        if dist(pa,pb)>15:
            continue
        x,y = pb
        if not anchored and any(abs(u+m*(y+47-72)-x)>23 for u,m in beam_pair):
            continue
        focus = (round(x),round(y)+49)
        rings = [ring_fade(s["frame"],post,focus,side) for s in (a,b)]
        if (not all(rings) or dist(*rings)>13 or abs(rings[-1][0]-x)>22
                or not 20<=rings[-1][1]-y<=80):
            continue
        target = _accepted(row,side,slot,faces,hint.get("unit"))
        if target:
            options.append((target,rings[-1],"release_rail_ring" if anchored else "release_beam_ring"))
    if len(options)==1:
        return options[0]


def expanded_picker(before, after, tip):
    """A tap above overlapping units opens large portrait disks. Do not guess the recipient."""
    x, y = tip
    if not (110 <= x <= 734 and 20 <= y <= 270):
        return False
    left, top = x-64, max(0, y-60)

    def present(im):
        crop = cv.cvtColor(im[top:y+66, left:x+65], cv.COLOR_BGR2GRAY)
        circles = cv.HoughCircles(crop, cv.HOUGH_GRADIENT, 1, 27, param1=95, param2=25,
                                  minRadius=30, maxRadius=42)
        return circles is not None and any(dist((u+left,v+top), tip) < 24 for u,v,_ in circles[0])
    if present(before):
        return not present(after)
    # The cursor can occlude the edge of a disk near the crop boundary.
    # The larger crop must witness the same disappearance.
    if 351<=x<=511 and y<=118:
        return (sum(dist(c,tip)<23 for c in _large_faces(before))==1
                and not any(dist(c,tip)<29 for c in _large_faces(after)))
    return False


def flank_target(sample, prior, ring, faces):
    """Recover covered outer ally bars only with independent repeated lane evidence."""
    from coach_field import friendly_bars
    from arena_seats import track_bands
    x, y = sample["tip"]
    if not prior or not ring or dist((x, y), ring) > 37 or 245 < x < 645:
        return None
    ordinal = 1 if x <= 245 else 6
    key = f"ally-{ordinal}"
    row = sample["row"]
    for entry in (prior, sample):
        seat = next((s for s in entry["row"]["slots"] if s["slot"] == key), None)
        if not seat or seat.get("conflict") or seat.get("life") == "dead" or seat.get("hp") == 0:
            return None
        bars = friendly_bars(entry["frame"])
        if len(bars) < 3:
            return None
        if ordinal in bars:
            bx, by = bars[ordinal][:2]
            bx += 33
        elif seat.get("position"):
            bx, by = seat["position"]
            # Cut-in art can cover one end of the capsule. Require the colour
            # detector to find its other end at the same present-frame location.
            if not any(abs(u+33-bx) <= 6 and abs(v-by) <= 5 and w >= 20
                       for u,v,w in track_bands(entry["frame"])["ally"]):
                return None
        else:
            return None
        if (abs(bx-x) > 27 or abs(bx-ring[0]) > 27 or not 24 <= ring[1]-by <= 85
                or not 24 <= y-by <= 104):
            return None
    target = dict(mode="select_unit", side="ally", slot_id=key)
    name = faces.identity(row, key)
    if name:
        target["unit"] = name
    return target


def stable_changes(previous, current):
    result = {}
    for key, changes in current.items():
        last = previous.get(key, {})
        for attr, value in changes.items():
            if attr == "icons":
                value = sorted(set(value) & set(last.get(attr, ())))
                if not value:
                    continue
            elif value * last.get(attr, 0) <= 0:
                continue
            result.setdefault(key, {})[attr] = value
    return result


def impact(before, after):
    """Effect evidence only. New icons, splash damage and shields do not prove a click."""
    old = {s["slot"]:s for s in before.get("slots", ()) if s.get("registered") and not s.get("conflict")}
    changes = {}
    for s in after.get("slots", ()):
        key = s["slot"]
        if key not in old or s.get("conflict") or not s.get("registered"):
            continue
        a = old[key]
        if not a.get("unit") or a["unit"] != s.get("unit"):
            continue
        delta = {}
        for attr in ("hp", "shield"):
            if a.get(attr) is not None and s.get(attr) is not None:
                change = s[attr] - a[attr]
                if abs(change) > .035:
                    delta[attr] = round(change, 3)
        added = set(s.get("icon_keys", ())) - set(a.get("icon_keys", ()))
        if added:
            delta["icons"] = sorted(added)
        if s.get("dream_source") and s.get("dream_charges", 0) > (a.get("dream_charges") or 0):
            delta["dream"] = s["dream_charges"]
        if delta:
            changes[key] = delta
    return changes


class ManualRelease:
    def __init__(self):
        self.frames = deque(maxlen=8)
        self.closed = None

    def observe(self, frame, row, turns, catalog, faces):
        stamp = row["timestamp"]
        if (row.get("scene") != "battle" or not catalog or row.get("auto") or row.get("nonstandard")
                or frame.shape[:2] != (480,852)):
            self.frames.clear()
            self.closed = None
            return
        if row.get("panel"):
            owner = row.get("panel_owner") or row.get("release_owner")
            if (self.closed or not owner or row.get("side") != "ally"
                    or not row.get("actor") or row.get("skill_conflict")):
                self.frames.clear()
            self.closed = None
            if owner and row.get("side") == "ally" and row.get("actor") and not row.get("skill_conflict"):
                if self.frames:
                    prev = self.frames[-1]
                    if (not 0 < stamp-prev["t"] <= .52 or prev["row"]["actor"] != row["actor"]
                            or prev["row"].get("command_count") != row.get("command_count")):
                        self.frames.clear()
                self.frames.append(dict(t=stamp, frame=frame, row=row))
            return
        # Unknown is not a witnessed collapse. Allow one transition frame.
        if (not self.closed and row.get("panel") is None and self.frames
                and 0 < stamp-self.frames[-1]["t"] <= .32):
            return
        if self.closed is None:
            if len(self.frames) < 2 or not 0 < stamp-self.frames[-1]["t"] <= .52:
                self.frames.clear()
                return
            self.closed = {"at":stamp, "post":frame, "frames":0, "gap":row.get("release_gap")}
        state = self.closed
        if not 0 <= stamp-state["at"] <= 1.65:
            self.frames.clear()
            self.closed = None
            return
        state["frames"] += 1
        if state["frames"] < 2:
            return
        event = next((e for e in reversed(turns.events) if e.get("side") == "ally"
                      and ((e.get("basis") in ("manual_panel_closed", "countdown_and_panel_closed")
                            and abs(e["frame"]/turns.hz-state["at"]) < .12)
                           or (e.get("basis")=="localized_title" and e.get("confirmed") and e.get("skill")
                               and 0<=e["frame"]/turns.hz-state["at"]<=.30))), None)
        if not event or event.get("actor") != self.frames[-1]["row"]["actor"]:
            return
        if turns.events[-1] is not event:
            return
        if "selection" not in state:
            samples = [s for s in self.frames if state["at"]-s["t"] <= 1.25][-5:]
            for s in samples:
                s["tip"] = pointer(s["frame"])
                light = _flank_light(s["frame"])
                s["lights"] = [float(_flare(light,x)) for x in button_centres(s["row"].get("command_count") or 3)]
            state["samples"] = samples
            state["last"] = landing(samples, state["at"])
            state["prior"] = next((a for a, b in zip(samples, samples[1:]) if b is state["last"]), None)
            state["selection"] = choice(samples, state["last"])
            if not state["selection"] and not any(s.get("tip") for s in samples[-2:]):
                state["selection"] = paired_flare(samples)
                if not state["selection"]:
                    # Switched off a default button immediately before release.
                    # The final pair is usable only with separate payment/title evidence.
                    state["selection"] = paired_flare(samples[-2:])
                    state["switched"] = True
                state["require_support"] = True
            elif not state["selection"] and state["last"]:
                x,y = state["last"]["tip"]
                if 90<=x<=763 and 40<=y<=450:
                    state["selection"] = paired_flare(samples) or staggered_flare(samples,state["last"])
                    state["require_support"] = True
        if not state["selection"]:
            return
        slot, flare, button = state["selection"]
        pre = self.frames[-1]["row"]
        skill = selected_skill(pre, slot, catalog, turns.events, event["frame"])
        if not skill or event.get("skill") not in (None, skill["name"]):
            return

        side = skill.get("selection_scope") or skill.get("scope")
        chosen = side in ("enemy", "ally")
        last = state["last"]
        if last and chosen and flare and not button and "fusion_done" not in state:
            for post in (state["post"], frame):
                ring = ring_fade(last["frame"], post, last["tip"], side)
                if ring:
                    state["ring"] = ring
                    state["point"] = point_target(last["row"], side, last["tip"], ring, faces)
                    if side == "ally" and not state["point"]:
                        state["point"] = flank_target(last, state["prior"], ring, faces)
                    break
            if not state.get("point") and "picker" not in state:
                # A large circular body shield on the floor can also pass Hough.
                state["picker"] = ((side != "enemy" or last["tip"][1] < 151)
                                   and expanded_picker(last["frame"], state["post"], last["tip"]))
            blink = blink_target(last,side,state.get("ring"),faces)
            if blink:
                point = state.get("point")
                if point and point["slot_id"] != blink["slot_id"]:
                    state["point"] = None
                    state["method"] = "conflict"
                else:
                    state["point"] = blink
                    state["method"] = "rail_and_ring"
            elif not state.get("point"):
                resolved = central_target(state["samples"],last,state["post"],side,state.get("ring"),
                                          state.get("picker"),faces)
                if resolved:
                    state["method"] = "expanded_face" if state.get("picker") else "front_ring_separate_master"
                    state["point"] = resolved
            if not state.get("point") and not state.get("picker") and not state.get("method"):
                target = pulse_landing(state["samples"],last,side,state.get("ring"),state.get("gap"),faces)
                if target:
                    state.update(method="rail_and_landing",point=target)
                else:
                    target = repeated_disc(last,state["prior"],frame,side,faces)
                    if target:
                        state.update(method="disappearing_disc",point=target)
            if (not state.get("point") and not state.get("method") and side=="ally"
                    and abs(last["tip"][0]-426)<=29 and 414<=last["tip"][1]<=452
                    and last["row"].get("camera")=="ally_near" and state["prior"]):
                # Covered allied commander. The lower-centre click must be
                # accompanied by the blue selector disappearing on release.
                def lower_marker(image):
                    x,y=last["tip"]
                    b,g,r=cv.split(image[y-9:y+29,x-23:x+24].astype(np.int16))
                    return (b>138)&(g>123)&(b-r>24)&(g-r>16)
                mask=lower_marker(last["frame"]) & lower_marker(state["prior"]["frame"])
                if mask.sum()>=32 and np.count_nonzero(mask & ~lower_marker(frame))>=.7*mask.sum():
                    seat=next((s for s in pre["slots"] if s["slot"]=="ally-4"),{})
                    if (seat.get("unit") and not pre.get("rail_blink")
                            and all(z.get("slot")!="ally-3" or not z.get("position")
                                    or z["position"][1]<306 for z in pre["slots"])):
                        target=_accepted(pre,side,"ally-4",faces,seat["unit"])
                        if target:
                            state.update(method="lower_marker",point=target)
            state["fusion_done"] = True

        if chosen and not last and flare and "fusion_done" not in state:
            option = without_pointer(state["samples"],state["post"],side,state.get("gap"),faces)
            if option:
                state["point"],state["ring"],state["method"] = option
            state["fusion_done"] = True

        change = impact(pre, row)
        stable = stable_changes(state.get("impact", {}), change)
        state["impact"] = change
        before, after = ((r.get("orbs") or {}).get("ally") for r in (pre,row))
        if "wish_orbs" in pre or "wish_orbs" in row:
            if (pre.get("wish_owner") and pre.get("wish_owner")==row.get("wish_owner")
                    and before is not None and after is not None):
                before += pre["wish_orbs"]
                after += row["wish_orbs"]
            else:
                before = after = None
        cost = skill.get("cost")
        if cost and before is not None and after is not None and before-after == cost:
            state["spent"] = cost
        # A moving banner or passive hit alone never identifies the skill.
        art = np.s_[105:361:4, 100:760:4]
        motion = float(cv.absdiff(self.frames[-1]["frame"][art], frame[art]).mean())
        if skill["name"] == "美梦赐予":
            # Its night transition is visible even when no fire was spent.
            light = self.frames[-1]["frame"][art].mean()
            if light > 76 and max(state["post"][art].mean(), frame[art].mean()) < .78*light:
                state["night"] = True
        if motion > 15:
            state["animated"] = True
        point = state.get("point")
        effect = event.get("target")
        if (point and isinstance(effect, dict) and skill["name"] == "美梦赐予"
                and effect.get("slot_id") and effect["slot_id"] != point["slot_id"]):
            point = None
        proof = bool(event.get("skill") == skill["name"] and event.get("confirmed"))
        title = event.get("skill") == skill["name"] and not event.get("release_check")
        if chosen:
            hit = point and stable.get(point["slot_id"])
            release = title or state.get("spent") or state.get("night") or hit
            joint = point and (state.get("animated") or title) and state.get("method") in (
                "rail_and_landing","rail_and_ring","expanded_face","disappearing_disc","lower_marker")
            selected = state.get("picker") or state.get("ring") or joint
            support = flare and (selected and (release or state.get("animated") or joint)
                                 or release and state.get("animated"))
        else:
            direct_free = (cost == 0 and flare and state.get("animated")
                           and str(pre.get("skill_paths", {}).get(skill["name"])) == str(slot))
            support = button and (title or state.get("spent") or direct_free)
            if button and flare and state.get("animated") and state["prior"] and cost:
                # Resource generation can cancel a payment in the next reading.
                # Demand an actual switch to the clicked, identified direct skill.
                prior=state["samples"][:-2]
                changed=any(max(s["lights"])>=20 and int(np.argmax(s["lights"]))+1!=slot
                            for s in prior)
                if (changed and str(pre.get("skill_paths",{}).get(skill["name"]))==str(slot)
                        and all(s["lights"][slot-1]>=20 for s in state["samples"][-2:])):
                    support=True
            # A recording without cursor pixels still shows a selected icon,
            # an animation and the exact cost. Never guess between same-cost skills.
            if not button and flare and state.get("spent") and state.get("animated"):
                paid = [k for k in catalog.skills.get(pre["actor"],())
                        if k.get("cost")==cost and k.get("scope")!="passive"
                        and k.get("slot") not in pre.get("disabled_buttons",())]
                support = len(paid)==1 and paid[0]["name"]==skill["name"]
        # Confirming a skill does not require seeing its recipient. With an
        # uncertain button, however, do not promote generic animation to a cast.
        if state.get("switched"):
            support = bool(support and (title or state.get("spent")))
        elif chosen and state.get("require_support"):
            support = bool(support and (release or joint))
        if chosen and not last and point and not (proof or release):
            # A free hit may have no OCR and no name for a victim. A stable
            # button, a two-frame beam/ring pair and motion are all required.
            if not (cost == 0 and flare and state.get("animated")
                    and state.get("method") in ("release_beam_ring","release_rail_ring")
                    and not state.get("require_support")):
                point = None
        if (not proof and chosen and state.get("require_support") and point and state.get("ring")
                and state.get("animated") and state["prior"] and flare and not state.get("picker")
                and not state.get("switched") and state.get("method")!="conflict"):
            # Recover a weak alternating pulse only with a second independently
            # disappearing ring at this holder's stationary landing.
            old=ring_fade(state["prior"]["frame"],frame,last["tip"],side)
            if old and dist(old,state["ring"])<=13:
                state["method"]="paired_landing"
                support=True
        if not proof and not support:
            return
        if (point and state.get("method") is None and state.get("require_support") and not proof
                and not state.get("spent")):
            point=None
        if not proof:
            event.update(skill=skill["name"], confirmed=True, evidence="manual_release_crosscheck")
        if point and not event.get("command_target"):
            event["command_target"] = point
        audit = dict(event.get("release_check", {}), button=slot, flanks=flare, direct=button)
        if last:
            audit["pointer"] = last["tip"]
            if last["row"].get("rail_blink"):
                audit["rail_blink"] = dict(last["row"]["rail_blink"])
        if state.get("method"):
            audit["target_evidence"] = state["method"]
        if state.get("gap"):
            audit["release_gap"] = state["gap"]
        if state.get("night"):
            audit["night_transition"] = True
        if state.get("picker"):
            audit["portrait_picker"] = True
        if state.get("ring"):
            audit["ring"] = state["ring"]
        if state.get("spent"):
            audit["orb_drop"] = state["spent"]
        if state.get("animated"):
            audit["motion"] = True
        if stable:
            audit["changes"] = {**audit.get("changes", {}), **stable}
        event["release_check"] = audit
        for item in row.get("actions", ()):
            if item.get("turn") == event["turn"] and item.get("frame") == event["frame"]:
                item.update(event)
