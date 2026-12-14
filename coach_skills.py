"""Resolve expanded button paths from the measured main row and its actual submenu portraits."""
from collections import deque
import base64
from functools import lru_cache

import cv2 as cv
import numpy as np

from decision_preclick_panel import _flank_light, _flare, _STRONG_FLANK
from decision_panel_fit import measure, normalize_buttons
from decision_evidence import BUTTON_X
from decision_public_icons import DEFAULT_PATH, OFFICIAL_PATH, PublicSkillIcons, _vector
from coach_command_menu import button_patches, command_menu, same_buttons


def unavailable_buttons(frame, count=3):
    """The grey veil, cooldown number and red slash can hide the original icon."""
    if count not in (2,3,4):
        return ()
    # Two-button commander menus end at the middle button.
    xs=BUTTON_X if count==4 else BUTTON_X[1:1+count]
    locked=[]
    for i,x in enumerate(xs,1):
        crop=frame[429:463,x-17:x+17]
        gray=cv.cvtColor(crop,cv.COLOR_BGR2GRAY)
        # A white number and the pointer cover only a small part of a shaded disk.
        if np.mean(gray<92)>.87 and np.median(gray)<61:
            locked.append(i)
    return tuple(locked)


def submenu_paths(parent, readings):
    """Number the full visible row by x. An unreadable sibling makes the whole row ambiguous."""
    if parent not in range(1,5) or not 2<=len(readings)<=5:
        return {}
    ordered=sorted(readings)
    if any(not name for _,name in ordered) or len({n for _,n in ordered})!=len(ordered):
        return {}
    return {n:f"{parent}-{i}" for i,(_,n) in enumerate(ordered,1)}


@lru_cache(maxsize=256)
def menu_reference(owner):
    """Use declared effects to check short functional labels when the portrait is unreadable."""
    from shikigami_registry import registry
    if owner not in registry.names:
        return {}
    result = {}
    for row in registry.skills_of(owner):
        tags = set()
        effects = list(row["effects"])
        for hook in row["triggers"]:
            effects.extend(hook["effects"])
        for effect in effects:
            kind = effect["type"]
            if kind in ("basic","damage"):
                tags.add("伤害")
            if kind=="aura" and effect.get("stat")=="taken" and effect["value"]<1:
                tags.add("减伤")
            if kind=="orbs" or effect.get("status",{}).get("orb_discount"):
                tags.add("鬼火")
            if kind=="heal":
                tags.add("治疗")
            if kind=="shield":
                tags.add("护盾")
            if kind=="status" and effect.get("status",{}).get("kind")=="control":
                tags.add("控制")
        result[row["name"]] = dict(name=row["name"],slot=row["slot"],kind=row["kind"],tags=tags)
    return result


def icon_levels(ref):
    if "mean_level" in ref:
        return ref["mean_level"], ref["bright_level"]
    patch = np.frombuffer(base64.b64decode(ref["luma_grid_b64"]), np.uint8).reshape(32,32)[7:25,7:25]
    return patch.mean(), np.percentile(patch, 90)


class SkillMenu:
    def __init__(self):
        self.art=None
        self.tried=False
        self.tail=deque(maxlen=2)
        self.paths={}
        self.last=-10.
        self.owner=None
        self.last_row=None
        self.panel_proof=None
        self.probe=None
        self.panel_ids=()
        self.panel_portraits={}

    def hold_buttons(self,frame,stamp):
        """A central tooltip can cover the arena while the same buttons remain visible."""
        if self.panel_proof:
            last,old,result=self.panel_proof
            if 0<stamp-last<=.65 and same_buttons(old,button_patches(frame)):
                self.panel_proof=stamp,old,result
            else:
                self.panel_proof=None

    def read_panel(self, frame, stamp, seats):
        """Prefer two matching on-screen buttons to a rail/skin guess, even without three rims."""
        patches=button_patches(frame)
        if self.panel_proof:
            last,old,result=self.panel_proof
            key,owner=result[:2]
            if (0<=stamp-last<=.65 and (owner==seats.get(key,owner if key=="ally-4" else None) or
                    key is None and owner not in seats.values() and sum(k!="ally-4" for k in seats)<5)
                    and same_buttons(old,patches)
                    and (len(self.panel_ids)!=1 or self._portrait_agrees(frame,owner))):
                self.panel_proof=stamp,old,result
                return result
        self.panel_proof=None
        self.panel_ids=()
        hit=command_menu(patches)
        if hit:
            owner,paths,count=hit
            result=("ally-4",owner,paths,count,())
        else:
            result=self._fixed_buttons(frame,seats) or self._unbound(frame, stamp, seats)
        if result:
            self.panel_proof=stamp,patches,result
        return result

    def lit_button(self,frame,owner,name,slot):
        """Require the named artwork *and* light. A greyed icon can still match by shape."""
        if not self.art or slot not in (1,2,3):
            return False
        x=BUTTON_X[slot]
        area=cv.cvtColor(frame[430:467,x-15:x+16],cv.COLOR_BGR2GRAY)
        if area.std()<20:
            return False
        for i,ref in enumerate(self.art.rows):
            if (ref["owner"],ref["name"])!=(owner,name):
                continue
            mean, bright = icon_levels(ref)
            for offset in (3,0,6):
                crop=area[offset:offset+31]
                if (crop.mean()>=.70*mean and (self.art.references[i] @ _vector(crop)).max()>=.78
                        and np.percentile(crop,90)>=.70*bright):
                    return True
        return False

    def _portrait_agrees(self, frame, owner):
        # The large holder at the foot of the rail is also present on tinted
        # turns where a colour-based rim detector cannot classify the side.
        from coach_casts import portrait
        if owner not in self.panel_portraits:
            return False
        face = portrait(frame)
        score = float(face @ self.panel_portraits[owner])
        other = max((float(face @ ref) for name,ref in self.panel_portraits.items()
                     if name!=owner),default=0.)
        return score>=.96 and score-other>=.09

    def _unbound(self, frame, stamp, seats):
        """A missing draft may hide the actor, but must never invent its seat."""
        if not self.art:
            return None
        from coach_client_index import client_index
        index = client_index()[0]
        if not index:
            return None
        crops = [cv.cvtColor(frame[433:464,x-15:x+16],cv.COLOR_BGR2GRAY) for x in BUTTON_X[1:]]
        scores = (self.art.references @ np.stack([_vector(c) for c in crops]).T).max(axis=1)
        hits = {}
        for slot, col in enumerate(scores.T, 1):
            best = int(col.argmax())
            ref = self.art.rows[best]
            owner, name = ref["owner"], ref["name"]
            icon, skill = ref.get("source_image_id"), str(ref.get("official_skill_id"))
            if (owner,name,icon,skill) not in index or menu_reference(owner).get(name,{}).get("slot")!=slot:
                continue
            second = max((x for x,r in zip(col,self.art.rows) if r["owner"]!=owner),default=0.)
            if col[best] < .75 or col[best]-second < .045:
                continue
            mean, _ = icon_levels(ref)
            dark = bool(crops[slot-1].mean() < .56*mean)
            hits.setdefault(owner,{})[icon] = (slot, name, float(col[best]), dark)
        winners = [(n,h) for n,h in hits.items() if len(h)>=2 and max(v[2] for v in h.values())>=.84]
        required = 2
        if not winners and len(hits)==1:
            # A stance change can replace slots 1 and 3 together. A single
            # unchanged icon never creates a portrait or resolves a new seat.
            owner, evidence = next(iter(hits.items()))
            if (len(evidence)==1 and next(iter(evidence.values()))[2]>=.80
                    and self._portrait_agrees(frame,owner)):
                required = 1
                winners = [(owner,evidence)]
        if len(winners)!=1:
            self.probe = None
            return None
        owner, evidence = winners[0]
        keys = [k for k,n in seats.items() if n==owner]
        if not keys and sum(k!="ally-4" for k in seats)>=5:
            return None
        prior = self.probe
        self.probe = stamp, owner, set(evidence)
        if not prior or not 0 < stamp-prior[0] <= .8 or prior[1]!=owner or len(prior[2]&set(evidence))<required:
            return None
        if required==2:
            from coach_casts import portrait
            self.panel_portraits[owner] = portrait(frame)
        self.panel_ids = tuple(sorted(evidence))
        paths = {name:str(slot) for slot,name,_,_ in evidence.values()}
        dark = tuple(slot for slot,_,_,disabled in evidence.values() if disabled)
        return (keys[0] if len(keys)==1 else None),owner,paths,3,dark

    def _fixed_buttons(self,frame,seats):
        if not self.art:
            return None
        owners={n for k,n in seats.items() if k!="ally-4"}
        indices=[i for i,r in enumerate(self.art.rows) if r["owner"] in owners and r["name"]]
        if not indices:
            return None
        crops=[cv.cvtColor(frame[433:464,x-15:x+16],cv.COLOR_BGR2GRAY) for x in BUTTON_X[1:]]
        scores=(self.art.references[indices] @ np.stack([_vector(c) for c in crops]).T).max(axis=1)
        hits={}
        dark={}
        for slot,col in enumerate(scores.T,1):
            best=int(col.argmax())
            ref=self.art.rows[indices[best]]
            owner,name=ref["owner"],ref["name"]
            other=max((v for i,v in zip(indices,col) if self.art.rows[i]["owner"]!=owner),default=0.)
            if col[best]<.82 or col[best]-other<.075 or menu_reference(owner).get(name,{}).get("slot")!=slot:
                continue
            hits.setdefault(owner,{})[name]=str(slot)
            mean, _ = icon_levels(ref)
            if crops[slot-1].mean()<.56*mean:
                dark.setdefault(owner,[]).append(slot)
        candidates=[(key,n,hits[n],3,tuple(dark.get(n,()))) for key,n in seats.items() if len(hits.get(n,{}))>=2]
        return candidates[0] if len(candidates)==1 else None

    def prepare(self,catalog):
        if not self.tried:
            self.tried=True
            if catalog and DEFAULT_PATH.is_file() and OFFICIAL_PATH.is_file():
                self.art=PublicSkillIcons(catalog)
            elif catalog:
                self.art = PublicSkillIcons.bundled(catalog)

    def identify(self, vision, frame, seats, badge=None, loadouts=None):
        """Identify the owner before reading its submenu. Never infer a seat from a shared kit alone."""
        if not seats:
            return None
        row = measure(frame, self.last_row)
        if not row:
            return None
        self.prepare(vision.catalog)
        by_name = vision.catalog.skills if vision.catalog else {}
        owners = set(seats.values())
        allowed = {}
        for name in owners:
            known = menu_reference(name)
            allowed[name] = dict(known)
            for skill in by_name.get(name, ()):
                allowed[name][skill["name"]] = {**known.get(skill["name"],{}), **skill}
        canonical = normalize_buttons(frame, row)
        art_hits = {}
        if self.art:
            indices = [i for i, ref in enumerate(self.art.rows) if ref.get("name") in allowed.get(ref.get("owner"), {})]
            if indices:
                vectors = [_vector(cv.cvtColor(canonical[433:464,x-15:x+16], cv.COLOR_BGR2GRAY)) for x in BUTTON_X]
                scores = (self.art.references[indices] @ np.asarray(vectors).T).max(axis=1)
                for j in range(len(vectors)):
                    ranked = sorted(zip(scores[:, j], indices), reverse=True)
                    best, idx = ranked[0]
                    ref = self.art.rows[idx]
                    other = max((v for v, i in ranked if self.art.rows[i]["owner"] != ref["owner"]), default=0)
                    if best >= .86 and best-other >= .075:
                        art_hits[j] = (ref["owner"], ref["name"])
        labels, passive = {}, set()
        # Two independent, seat-consistent artwork hits can also identify a skin without OCR.
        if len(set(art_hits.values())) < 2 and vision.rec:
            right, pitch, cy, radius = row
            xs = [round(right-(3-i)*pitch) for i in range(4)]
            crops = []
            for above in (True, False):
                y = cy-radius if above else cy+radius
                for x in xs:
                    crop = frame[max(0,round(y-10)):min(480,round(y+9)), max(0,x-22):min(852,x+23)]
                    crops.append(cv.resize(crop, None, fx=3, fy=3))
            words = vision.hud.recognize(crops)[0]
            labels = {i:w for i,(w,c) in enumerate(words[:4]) if c >= .80}
            passive = {i for i,(w,c) in enumerate(words[4:]) if w=="被动" and c >= .85}
        matches = []
        for key, owner in seats.items():
            commander = key.endswith("-4")
            start = 0 if commander else 1
            verified = {}
            tagged_slots = set()
            corroborated = False
            conflict = False
            for i in range(start,4):
                slot = i-start+1
                candidates = {n for n,s in allowed[owner].items() if commander or s["slot"]==slot}
                hit = art_hits.get(i)
                if hit and (hit[0]!=owner or hit[1] not in candidates):
                    conflict = True
                elif hit:
                    verified[hit[1]]=str(slot)
                if labels.get(i) in candidates:
                    verified[labels[i]]=str(slot)
                if any(labels.get(i) in allowed[owner][n].get("tags",()) for n in candidates):
                    tagged_slots.add(i)
                if i in passive:
                    if not any(allowed[owner][n]["kind"] in ("被动","passive") for n in candidates):
                        conflict = True
                    else:
                        corroborated = True
            if not commander and 0 in art_hits:
                conflict = True
            gear = (loadouts or {}).get(key, (loadouts or {}).get(owner, ()))
            gear_match = badge is not None and badge in gear
            strong_tags = len(tagged_slots)>=3 and corroborated and gear_match
            if commander and 0 not in art_hits and labels.get(0) not in allowed[owner]:
                continue
            if not conflict and (len(verified)>=2 or verified and corroborated and gear_match or strong_tags):
                matches.append((key, owner, verified, gear_match))
        if len(matches)>1 and badge:
            matches = [m for m in matches if m[3]]
        if len(matches)==1:
            key, owner, paths, _ = matches[0]
            self.paths.setdefault((key, owner), {}).update(paths)
            self.last_row = row
            return key, owner
        return None

    def observe(self,vision,frame,stamp,key,owner):
        if not owner or not key:
            self.tail.clear()
            return {}
        if (key,owner)!=self.owner:
            self.owner=key,owner
            self.tail.clear()
            self.last_row=None
        layout=self.paths.setdefault((key,owner),{})
        self.prepare(vision.catalog)
        if not self.art or stamp-self.last<.4:
            return dict(layout)
        self.last=stamp
        row=measure(frame,self.last_row)
        if row is None:
            self.tail.clear()
            return dict(layout)
        self.last_row=row
        right,pitch,y,radius=row
        self.tail.append((stamp,frame,row))
        if len(self.tail)<2:
            return dict(layout)
        previous,old,old_row=self.tail[0]
        if stamp-previous>1.2 or max(abs(a-b) for a,b in zip(row,old_row))>4:
            return dict(layout)
        four=key.endswith("-4")
        count=4 if four else 3
        canonical=[normalize_buttons(im,fit) for _,im,fit in self.tail]
        centers=BUTTON_X[-count:]
        for i,x in enumerate(centers,1):
            hit=self.art._match(canonical,dict(slot=i,x=x))
            if hit and hit["owner"]==owner:
                layout[hit["name"]]=str(i)
        votes=[]
        for im in canonical:
            strip=_flank_light(im)
            ranked=sorted(((_flare(strip,x),i) for i,x in enumerate(centers,1)),reverse=True)
            if ranked[0][0]>=_STRONG_FLANK and ranked[0][0]-max(0.,ranked[1][0])>=22:
                votes.append(ranked[0][1])
        if len(votes)!=2 or votes[0]!=votes[1]:
            return dict(layout)
        left=max(0,round(right-4.8*pitch))
        top=max(0,round(y-3.8*radius))
        bottom=round(y-1.05*radius)
        gray=cv.cvtColor(frame[top:bottom,left:],cv.COLOR_BGR2GRAY)
        circles=cv.HoughCircles(gray,cv.HOUGH_GRADIENT,1,max(14,round(radius*1.45)),param1=100,
                                param2=26,minRadius=max(10,round(radius*.68)),maxRadius=round(radius*1.2))
        if circles is None or not 2<=len(circles[0])<=5:
            return dict(layout)
        points=sorted((round(a)+left,round(b)+top,round(r)) for a,b,r in circles[0])
        gaps=np.diff([x for x,_,_ in points])
        if np.ptp([v for _,v,_ in points])>radius*.39 or min(gaps)<1.55*radius or max(gaps)>3.4*radius:
            return dict(layout)
        readings=[]
        for x,cy,r in points:
            patches=[]
            for _,im,_ in self.tail:
                half=round(r*.61)
                crop=im[cy-half:cy+half+1,x-half:x+half+1]
                if not crop.size:
                    return dict(layout)
                sprite=np.zeros((464,31,3),np.uint8)
                sprite[433:464]=cv.resize(crop,(31,31),interpolation=cv.INTER_AREA)
                patches.append(sprite)
            hit=self.art._match(patches,dict(slot=votes[0],x=15))
            readings.append((x,hit["name"] if hit and hit["owner"]==owner else None))
        layout.update(submenu_paths(votes[0],readings))
        return dict(layout)
