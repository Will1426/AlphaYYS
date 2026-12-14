"""Character-independent button geometry and native-frame skill-title evidence."""
from collections import defaultdict
from functools import lru_cache
from math import dist

import cv2 as cv
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from action_semantics import SCOPED
from battle_hud import health_bands
from replay_titles import plaques
from replay_vision import captions, cjk, upscale
from panel_profile import (BRIGHT_MEDIAN, BRIGHT_P85, BRIGHT_SATURATION, BUTTON_CENTERS_IN_CROP,
                           BUTTON_CROP_HEIGHT, BUTTON_HALF_WIDTH, BUTTON_RADII, BUTTON_TOP, BUTTON_X, BUTTON_Y, BUTTON_RADIUS,
                           DARK_MEDIAN, DARK_P85, DARK_SATURATION, SIZE, SLOT_QUADRANT, SLOT_RIM)


_ANGLES = np.linspace(0, 2*np.pi, 112, endpoint=False)
_RADII = BUTTON_RADII
_CENTERS = BUTTON_CENTERS_IN_CROP
_RIM_X = np.rint(BUTTON_HALF_WIDTH + _RADII[:, None]*np.cos(_ANGLES)).astype(np.intp)
_RIM_Y = np.rint(_CENTERS[:, None, None] + _RADII[:, None]*np.sin(_ANGLES)).astype(np.intp)
_LOCAL_Y, _LOCAL_X = np.ogrid[:BUTTON_CROP_HEIGHT, :2*BUTTON_HALF_WIDTH+1]
_EDGE_KERNEL = np.ones((3, 3), np.uint8)


def _read_button(frame, x):
    patch = frame[BUTTON_TOP:, x-BUTTON_HALF_WIDTH:x+BUTTON_HALF_WIDTH+1]
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
    edges = cv.dilate(cv.Canny(gray, 45, 115), _EDGE_KERNEL)
    quadrants = (edges[_RIM_Y, _RIM_X] > 0).reshape(len(_CENTERS), len(_RADII), 4, -1).mean(axis=3)
    circumference = quadrants.mean(axis=2)
    # Prefer the outer decoration when nested edges cover the same fraction of the circle.
    best = np.argmax(circumference + _RADII[None, :] * 1e-5 + _CENTERS[:, None] * 1e-7)
    iy, ir = np.unravel_index(best, circumference.shape)
    cy, radius = int(_CENTERS[iy]), int(_RADII[ir])
    delta_y = _LOCAL_Y - cy
    distance = np.hypot(_LOCAL_X-BUTTON_HALF_WIDTH, delta_y)
    center = (distance < 16) & (delta_y < 12)
    median_luma, upper_luma = np.percentile(gray[center], [50, 85])
    saturation = np.median(hsv[:, :, 1][center])
    flank = (distance > 24) & (distance < 32) & (np.abs(delta_y) < 12)
    colors = hsv[flank]
    halo = np.mean((colors[:, 2] > 215) & (colors[:, 0] < 42) & (colors[:, 1] < 170))
    return circumference[iy, ir], quadrants[iy, ir].min(), radius, median_luma, upper_luma, saturation, halo


def button_panel(frames, *, registered=False, registration=None):
    """Read up to four right-aligned 852x480 slots in the caller's pre-click window."""
    frames = [f for f in frames if f is not None and f.shape[:2] == SIZE[::-1]]
    if len(frames) < 2:
        return [], None
    if not registered:
        from decision_panel_geometry import align_panel_frames
        frames, _ = align_panel_frames(frames,registration)
    rows = []
    for x in BUTTON_X:
        readings = np.asarray([_read_button(f, x) for f in frames])
        supported = (readings[:, 0] >= SLOT_RIM) & (readings[:, 1] >= SLOT_QUADRANT)
        if np.count_nonzero(supported) < max(2, (len(frames)+1)//2):
            continue
        strength, weakest, radius, median, upper, saturation, halo = np.median(readings[supported], axis=0)
        # Inter-frame photometric variation estimates measurement noise. Keep
        # the calibrated boundaries on stable native frames and abstain at an
        # uncertain boundary when compression or a moving effect changes it.
        luma_jitter = np.median(np.abs(readings[supported,3]-median))
        margin = min(6.,max(0.,luma_jitter-2.))
        if median < DARK_MEDIAN-margin and upper < DARK_P85-margin and saturation < DARK_SATURATION:
            appearance = "dark"
        elif upper >= BRIGHT_P85+margin or median >= BRIGHT_MEDIAN+margin or saturation >= BRIGHT_SATURATION:
            appearance = "visible"
        else:
            appearance = "unknown"
        rows.append({"x": x, "appearance": appearance, "rim_support": round(float(strength), 3),
                     "weakest_quadrant_support": round(float(weakest), 3),
                     "support_frames": int(np.count_nonzero(supported)), "sampled_frames": len(frames),
                     "radius_px": float(radius), "highlight": round(float(halo), 3),
                     "inner_luma_median": round(float(median), 1), "inner_luma_p85": round(float(upper), 1),
                     "inner_saturation_median": round(float(saturation), 1)})
    consecutive = bool(rows) and [r["x"] for r in rows] == list(BUTTON_X[-len(rows):])
    for index, row in enumerate(rows, start=1):
        row["slot"] = index if consecutive else None
        row["is_basic_slot"] = index == 1 if consecutive else None
        if registration and registration.get("measured_row"):
            fit=registration["measured_row"]
            offset=len(BUTTON_X)-1-BUTTON_X.index(row["x"])
            row.update(y=BUTTON_Y,radius=BUTTON_RADIUS,observed_xy=[
                round(fit["x_rightmost"]-offset*fit["dx"],2),fit["y"]],observed_radius_px=fit["radius"])
    visible = [row for row in rows if row["slot"] and row["appearance"] == "visible"]
    scores = sorted(((r["highlight"] + .055*(r["radius_px"]-25), r["slot"]) for r in visible), reverse=True)
    selected = None
    if len(scores) >= 2 and scores[0][0] > .19 and scores[0][0]-scores[1][0] > .13:
        selected = scores[0][1]
    for row in rows:
        row["selected"] = (row["slot"] == selected if selected is not None else
                           False if row["appearance"] == "dark" else None)
    return rows, selected


def button_actor_candidates(catalog, roster):
    """Conditional panel interpretations. Missing commander is one unfilled roster seat."""
    candidates = {name: "roster_ally" for name in roster.get("ally", ()) if name in catalog.units}
    if len(candidates) < 6 and not any(catalog.units[n]["role"] == "onmyoji" for n in candidates):
        for name, unit in catalog.units.items():
            if unit["role"] == "onmyoji":
                candidates[name] = "unconfirmed_onmyoji_slot"
    return candidates


@lru_cache(maxsize=16000)
def edits(a,b):
    prev = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row = [i]
        for j,y in enumerate(b,1):
            row.append(min(row[-1]+1, prev[j]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev[-1]


class NativeTitles:
    def __init__(self):
        self.ocr = RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1,rec_batch_num=24)

    def read(self, before, samples, history=()):
        patches,metadata=[],[]
        last={}
        # Titles commonly cross the bottom of the bar even when their ornament is obscured.
        # Detect the changing gold strokes; crop width follows the lettering, not a character.
        anchors=[(x+34,y) for x,y,*_ in health_bands(before)]
        for i,(offset,frame) in enumerate(samples):
            boxes=plaques(frame)+captions(frame)
            early=offset<=.12
            if i%4==1 or early:
                for cx,top in anchors:
                    left,right=max(0,cx-63),min(852,cx+64)
                    bottom=min(480,top+54)
                    area=frame[top+10:bottom,left:right]
                    hsv=cv.cvtColor(area,cv.COLOR_BGR2HSV)
                    strokes=cv.inRange(hsv,(10,45,100),(44,255,255))
                    contrast=cv.subtract(hsv[:,:,2],cv.GaussianBlur(hsv[:,:,2],(7,7),0))
                    strokes[contrast<12]=0
                    lines=cv.morphologyEx(strokes,cv.MORPH_CLOSE,np.ones((3,6),np.uint8))
                    for x,y,w,h,area_px in cv.connectedComponentsWithStats(lines)[2][1:]:
                        if 18<=w<=112 and 8<=h<=21 and w>1.35*h and abs(x+w/2-(cx-left))<14:
                            boxes.append((max(0,left+x-2),top+8+y,min(852,left+x+w+2),top+12+y+h))
            # Detect other title styles on spaced frames; the geometric plaque pass uses every frame.
            if i in {0,len(samples)//3,2*len(samples)//3,len(samples)-1} or early and i%2==0:
                area=frame[74:433,112:720]
                found,_=self.ocr.text_det(cv.resize(area,None,fx=1.6,fy=1.6))
                if found is not None:
                    for polygon in found:
                        x,y,w,h=cv.boundingRect(np.array(polygon,dtype=np.float32)/1.6)
                        if 17<=w<=161 and 6<=h<=28 and w>1.35*h:
                            boxes.append((x+110,y+72,x+w+115,y+h+77))
            for x,y,r,b in boxes:
                if b<=y or r<=x:
                    continue
                patch=frame[y:b,x:r]
                base=before[y:b,x:r]
                if not patch.size or cv.absdiff(patch,base).mean()<12:
                    continue
                key=(round((x+r)/14),round((y+b)/14),round((r-x)/9))
                sig=cv.resize(patch,(16,8))
                old=last.get(key)
                if old is not None and i-old[0]<4 and cv.absdiff(sig,old[1]).mean()<21:
                    continue
                last[key]=(i,sig)
                patches.append(upscale(patch))
                metadata.append((round(offset,3),list(map(int,(x,y,r,b))),i))
        out=[]
        for start in range(0,len(patches),48):
            texts,_=self.ocr.text_rec(patches[start:start+48])
            for (raw,score),(t,box,index) in zip(texts,metadata[start:start+48]):
                clean=cjk(raw)
                if 2<=len(clean)<=12 and score>=.60:
                    out.append({"text":clean,"offset":t,"box":box,"native_sample_index":index,
                                "score":round(float(score),3)})
        # Captions already visible before the native click window belong to
        # an earlier event. Check the same text and local motion, not timing alone.
        if history and out:
            old_patches=[]; locations=[]
            for frame in history:
                boxes=plaques(frame)+captions(frame)
                for x,y,r,b in set(map(tuple,boxes)):
                    if b>y and r>x:
                        old_patches.append(upscale(frame[y:b,x:r]))
                        locations.append((x,y,r,b))
            preceding=defaultdict(list)
            if old_patches:
                reads,_=self.ocr.text_rec(old_patches)
                for (text,score),box in zip(reads,locations):
                    if score>=.70 and len(cjk(text))>=2:preceding[cjk(text)].append(box)
            def seen_earlier(o):
                x,y,r,b=o["box"]
                return any(abs((ax+ar-x-r)/2)<.65*max(r-x,ar-ax)
                           and abs((ay+ab-y-b)/2)<2.5*max(b-y,ab-ay)
                           for ax,ay,ar,ab in preceding[o["text"]])
            out=[o for o in out if not seen_earlier(o)]
        return out


def scope_matches(scope, side):
    """Positive targeting rings constrain the primary target. Missing rings are inconclusive."""
    if side not in {"ally", "enemy"} or scope in {"unknown", "mixed"}:
        return True
    return scope in ({"ally", "self", "ally_multiple"} if side == "ally" else {"enemy"})


def active(skill):
    return skill["scope"] != "passive" and skill["kind"] not in {"被动", "passive"}


def grant_available(grant, actor, roster):
    if grant["owner"] not in roster.get("ally", ()):
        return False
    return not (actor == grant["owner"] and grant.get("grant_recipient") == "other_ally_non_summon")


@lru_cache(maxsize=4)
def title_owners(catalog):
    """Every source of the normalized OCR text, including passive and granted abilities."""
    sources = defaultdict(set)
    for owner, skills in catalog.skills.items():
        for skill in skills:
            sources[cjk(skill["name"])].add(owner)
    for skill in (*catalog.grants, *catalog.summons):
        sources[cjk(skill["name"])].add(None)
    return sources


def frame_distance(a,b,fps):
    if a.get("native_sample_index") is not None and b.get("native_sample_index") is not None:
        return abs(b["native_sample_index"]-a["native_sample_index"])
    return round(abs(b["offset"]-a["offset"])*fps)


def repeated_banner(observations, fps=30.):
    """An independently sampled copy of one moving title, not two crops of the same frame."""
    ordered = sorted((o for o in observations if o.get("box")), key=lambda o: o["offset"])
    for index, first in enumerate(ordered):
        left, top, right, bottom = first["box"]
        for second in ordered[index+1:]:
            if frame_distance(first,second,fps)<4:
                continue
            x, y, r, b = second["box"]
            width, height = max(right-left, r-x), max(bottom-top, b-y)
            # A cast title can rise by more than its own height during its animation.
            if (abs((left+right-x-r)/2) <= .65*width
                    and abs((top+bottom-y-b)/2) <= 2.5*height):
                return True
    return False


def display_skills(catalog, actor, panel, learned, roster):
    """Candidate skills per display ordinal; unresolved forms/loadout entries remain alternatives."""
    if not actor:
        return {}
    rows = [s for s in catalog.skills.get(actor, ()) if active(s)]
    base = sorted({s["slot"] for s in rows if s["availability"] == "base" and s["slot"]})
    all_base=sorted({s["slot"] for s in catalog.skills.get(actor,()) if s["availability"]=="base" and s["slot"]})
    loadout = [s for s in rows if s["availability"] == "loadout"]
    inserts = [s for s in rows if s["availability"] == "conditional" and s["slot"] is None]
    fixed_picks = {slot: name for slot, name in learned.items() if any(s["name"] == name for s in loadout)}
    has_extra = len(panel) > len(base)
    # Some clients also show the passive button between the attack and the
    # third skill. Preserve the catalog's ordinal when the full panel is
    # visible and a granted/inserted active cannot explain this extra button.
    passive_visible=(len(all_base)>len(base) and len(panel)==len(all_base) and
                     (any(b.get("passive_marker") for b in panel) or
                      (not inserts and not any(grant_available(s,actor,roster) for s in catalog.grants))))
    if passive_visible:
        base=all_base
        has_extra=False
    options = {}
    for button in panel:
        i = button["slot"]
        if i is None:
            continue
        # Seen active buttons are compacted when a catalog ordinal is passive.
        ordinal = base[i-1] if i <= len(base) else None
        candidates = [s for s in rows if ordinal is not None and s["slot"] == ordinal
                      and s["availability"] in {"base", "conditional"}]
        if loadout and i > 1:
            candidates.extend(s for s in loadout if all(
                s["name"] == name if other == i else s["name"] != name for other, name in fixed_picks.items()))
        if inserts and has_extra and base and i >= len(base):
            # An unlocked skill with an unspecified ordinal can precede or follow the final base button.
            for s in (*inserts, *(r for r in rows if r["slot"] == base[-1])):
                if s not in candidates:
                    candidates.append(s)
        if has_extra and i == len(panel):
            candidates.extend(s for s in catalog.grants if grant_available(s, actor, roster))
        options[i] = candidates
    return options


def infer_skill(catalog, visual_actor, roster, selected, side, titles, options, *, panel=None, roster_evidence=None,
                fps=30., target_confirmed=True):
    """Attribute manual actions using this side's roster, input geometry and actual title observations."""
    ally = set(roster.get("ally", ()))
    enemy = set(roster.get("enemy", ()))
    confirmed = ally if roster_evidence is None else {
        name for name, source in roster_evidence.get("ally", {}).items() if source != "draft_preview"}
    roles = {name: catalog.units.get(name, {}).get("role") for name in confirmed}
    room = {"shikigami": sum(r == "shikigami" for r in roles.values()) < 5,
            "onmyoji": "onmyoji" not in roles.values()}

    def can_be_ally(name):
        # An opposing copy can be mirrored, but the mirror must have its own
        # visual/roster evidence; its reacting title alone cannot establish that.
        if name in enemy and name not in ally and name != visual_actor:
            return False
        return name in ally or room.get(catalog.units.get(name, {}).get("role"), False)

    if visual_actor and not can_be_ally(visual_actor):
        visual_actor = None
    exact = defaultdict(list)
    fuzzy = defaultdict(list)
    for owner in ([visual_actor] if visual_actor else catalog.skills):
        if not can_be_ally(owner):
            continue
        for skill in catalog.skills.get(owner, ()):
            if active(skill):
                name = cjk(skill["name"])
                exact[name].append((owner, skill))
                if visual_actor or owner in ally:
                    fuzzy[len(name)].append((name, owner, skill))
    # Grantors describe the effect. Only an independently seen recipient can identify its actor.
    for skill in catalog.grants:
        if grant_available(skill, visual_actor, roster):
            exact[cjk(skill["name"])].append((visual_actor, skill))

    layouts = {visual_actor: options} if visual_actor else {}
    votes = defaultdict(list)
    actor_title_conflict = False
    for observation in titles:
        text = observation["text"]
        candidates = [(1., owner, s) for owner, s in exact.get(text, ())]
        if not candidates and len(text) >= 3:
            for length in range(len(text)-1, len(text)+2):
                for name, owner, s in fuzzy[length]:
                    if edits(name, text) == 1:
                        candidates.append((1 - 1/max(len(name), len(text)), owner, s))
            alternatives={(owner,s["name"]) for _,owner,s in candidates}
            if len(alternatives)>1 and any(len(cjk(n))>=5 for owner,n in alternatives):
                continue
        if not candidates and len(text)>=3:
            # A two-edit read must have one closest long ability across the
            # confirmed lineup, including the other forms of the same skill.
            matches=[(owner,skill) for owner in confirmed for skill in catalog.skills.get(owner,())
                     if active(skill) and len(cjk(skill["name"]))>=5
                     and abs(len(cjk(skill["name"]))-len(text))<=2
                     and edits(cjk(skill["name"]),text)<=2]
            if len(matches)==1 and (not visual_actor or matches[0][0]==visual_actor):
                owner,skill=matches[0]
                quality=1-1/max(len(cjk(skill["name"])),len(text))
                candidates.append((quality,owner,skill))
        for quality, owner, skill in candidates:
            explicit = quality == 1. and observation["score"] >= .85 and owner and owner == visual_actor
            untargeted=skill["scope"] in SCOPED
            if not untargeted and not scope_matches(skill["scope"], side):
                actor_title_conflict |= bool(explicit)
                continue
            if selected and owner not in layouts and panel and owner:
                layouts[owner] = display_skills(catalog, owner, panel, {}, roster)
            selected_skills = layouts.get(owner, {}).get(selected, ())
            matched_slot = bool(selected_skills and any(
                s["name"] == skill["name"] and s["owner"] == skill["owner"] for s in selected_skills))
            if not selected_skills and selected and panel and catalog.units.get(owner,{}).get("role")!="onmyoji":
                matched_slot=skill.get("slot")==selected and any(b.get("slot")==selected for b in panel)
            if len(text)<5 and quality<1 and edits(cjk(skill["name"]),text)==2 and not matched_slot:
                continue
            if selected and selected_skills and not matched_slot:
                actor_title_conflict |= bool(explicit)
                continue
            if skill["availability"] == "granted" and not owner and selected and panel:
                if selected != len(panel):
                    continue
                matched_slot = True
            outside = owner and not visual_actor and owner not in ally
            if outside and (quality != 1. or title_owners(catalog)[text] != {owner}):
                continue
            score = .62*quality + .29*observation["score"] + .08*matched_slot + .07*(owner in ally)
            if owner in confirmed and side and skill["scope"] in ("ally","enemy","ally_multiple"):
                score+=.04
            key = owner, skill["name"], skill["availability"]
            votes[key].append((score, observation, outside, skill["scope"], matched_slot))

    ranking = []
    for key, hits in votes.items():
        best, observation, outside, scope, matched_slot = max(hits, key=lambda hit: hit[0])
        reads=[hit[1] for hit in hits]
        repeated=repeated_banner(reads,fps)
        if outside:
            directional = side is not None and scope in {"ally", "ally_multiple", "enemy"}
            # Acquisition of an unknown actor requires two reads of one unique
            # title and independent pre-click slot or targeting-side evidence.
            mastery=(catalog.units.get(key[0],{}).get("role")=="onmyoji"
                     and observation["score"]>=.85 and title_owners(catalog)[cjk(key[1])]=={key[0]})
            if not (matched_slot or directional or mastery) or not repeated:
                continue
        ranking.append((best + .05*repeated, key, observation))
    ranking.sort(key=lambda result: -result[0])
    if ranking and ranking[0][0] >= .825 and (len(ranking) == 1 or ranking[0][0] - ranking[1][0] >= .035):
        _, (owner, name, availability), observation = ranking[0]
        method = "native_granted_title" if availability == "granted" else "native_title"
        return owner, name, method, observation
    if visual_actor and selected and not actor_title_conflict:
        candidates = [s for s in options.get(selected, ()) if scope_matches(s["scope"], side)
                      or s["scope"] in SCOPED]
        if len(candidates) == 1 and candidates[0]["availability"] in {"base", "loadout"}:
            return visual_actor, candidates[0]["name"], "selected_button_and_scope", None
    return visual_actor, None, None, None
