"""Local atlas reader. Only corroborated observations enter the decision state."""
from functools import lru_cache

import cv2 as cv
import numpy as np

from coach_client_index import compatible_title


# Narrow allowlist, not a lookup of the first entry in a shared icon group.
SINGLE = {"status_seal_both":"双封", "status_seal_passive":"被动封印", "status_disarm":"缴械",
          "status_control_guard":"免控", "status_deep_sleep":"深度睡眠", "status_asleep":"沉睡"}
LINKS = {"status_mirror_guard":("禅心云外镜","万法皆空","神镜庇佑"),
         "status_dream":("神无月","美梦赐予","入梦"),
         "status_serpent_bond":("八岐大蛇","不洁之力","不洁之力"),
         "status_king_guard":("鬼王酒吞童子","天火怒焱","免控")}
# Shared graphics with more than one possible control type need a named cast.
CONTROL = {"status_stun":("眩晕","晕眩"),"status_freeze":("冰冻",),"status_sleep":("睡眠",),
           "status_silence":("沉默",),"status_confusion":("混乱",)}
WANTED = SINGLE.keys() | LINKS.keys() | CONTROL.keys()


def vectors(cells):
    # Ignore the numeric corner badges. Preserve colour contrast and remove
    # per-channel offsets caused by tint, transparency and the stage background.
    values = cells[:,1:-1,1:-1].astype(np.float32)
    values[:,:4,-4:] = values[:,4:10,4:10].mean((1,2),keepdims=True)
    values = values.reshape(len(values),-1,3)
    values -= values.mean(1,keepdims=True)
    values = values.reshape(len(cells),-1)
    return values / np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1.)


@lru_cache(maxsize=1)
def atlas():
    from vision_reference import bank, vectors
    if not bank():
        return None
    names = bank()["conditions"].tolist()
    wanted = np.array([i for i, key in enumerate(names) if key in WANTED])
    return names, vectors("states"), wanted


def locate(frame, seats, bank):
    names, refs, wanted = bank
    boxes = []
    for seat in seats:
        x,y = seat["position"]
        for j in range(3):
            for i in range(4):
                a,b = x-29+round(19.5*i), y-14-round(19.5*j)
                if 10<=a<frame.shape[1]-10 and 10<=b<frame.shape[0]-10:
                    boxes.append((seat["slot"],a,b))
    if not boxes:
        return {}
    # Reject smooth background, then check the shortlist against the *entire*
    # atlas. Using only wanted states would force every blue icon into a class.
    xy = np.array([(a,b) for _,a,b in boxes])
    x,y = xy.T
    centers = frame[y,x].astype(np.int16)
    keep = np.maximum.reduce([np.abs(frame[y+j,x+i]-centers).max(1)
                              for i,j in ((5,0),(-5,0),(0,5),(0,-5))]) > 35
    ix = np.flatnonzero(keep)
    if not len(ix):
        return {}
    patches = np.stack([frame[y[i]-10:y[i]+10,x[i]-10:x[i]+10] for i in ix])
    offsets = ((2,2),(1,2),(3,2),(2,1),(2,3),(0,2),(4,2),(2,0),(2,4))
    views = np.concatenate([patches[:,j:j+16,i:i+16] for i,j in offsets])
    v = vectors(views)
    short = cv.gemm(v,refs[wanted],1.,None,0.,flags=cv.GEMM_2_T)
    best = short.max(1).reshape(len(offsets),-1)
    hits = np.flatnonzero(best.max(0)>=.815)
    output = {}
    if not len(hits):
        return output
    rows = hits+best[:,hits].argmax(0)*len(ix)
    scores = cv.gemm(v[rows],refs,1.,None,0.,flags=cv.GEMM_2_T)
    for h, score in zip(hits,scores):
        i = int(score.argmax())
        if i not in wanted or score[i]-np.partition(score,-2)[-2]<.045:
            continue
        slot,a,b = boxes[ix[h]]
        if any(other!=slot and abs(a-u)<10 and abs(b-vv)<10 for other,u,vv in boxes):
            continue
        output.setdefault(slot,set()).add(names[i])
    return output


@lru_cache(maxsize=256)
def declared_controls(owner, name):
    from shikigami_registry import registry
    if owner not in registry.names:
        return set()
    return {effect["status"]["name"] for skill in registry.skills_of(owner) if skill["name"]==name
            for effect in skill["effects"] if effect.get("status",{}).get("kind")=="control"}


class StatusReader:
    def __init__(self):
        self.last = None
        self.previous = {}
        self.stable = {}
        self.last_turn = None
        self.history = {}
        self.seen = set()
        self.mirror_input = None
        self.confirmed_cast = None
        self.dream_panel = None
        self.dream_hit = None

    def resolve(self, icon, seat, slots, stamp):
        if icon in SINGLE:
            return SINGLE[icon], None
        side = seat["slot"].split("-")[0]
        if icon in LINKS:
            owner, skill, label = LINKS[icon]
            sources = [s["slot"] for s in slots if s.get("unit")==owner and s.get("identity")
                       and s["slot"].startswith(side+"-") and not s.get("conflict") and s.get("life")!="dead"]
            if len(sources)!=1 or not 0<=stamp-self.history.get((side,owner,skill),-1000)<=35:
                return None,None
            if (icon=="status_king_guard" and sources[0]!=seat["slot"] or
                    icon=="status_serpent_bond" and (sources[0]==seat["slot"] or seat["slot"].endswith("-4"))):
                return None,None
            return label,sources[0]
        if icon in CONTROL:
            matches = {tag for (team,owner,name),when in self.history.items()
                       if team!=side and 0<=stamp-when<=8
                       for tag in declared_controls(owner,name) if tag in CONTROL[icon]}
            if len(matches)==1:
                return matches.pop(),None
        return None,None

    def confirm_mirror(self, row, seen):
        """A release + a group HP conversion + the newly visible specific icon.

        Both of the mirror's active skills cost three orbs. The cost alone
        does not distinguish them and an enemy cast is never an ally label.
        """
        now = row["timestamp"]
        before = self.mirror_input
        bars = {s["slot"]:s["hp"] for s in row["slots"] if s["slot"].startswith("ally-")
                and s.get("registered") and not s.get("conflict") and s.get("hp")}
        if row.get("panel") and row.get("side")=="ally":
            if row.get("actor")=="禅心云外镜" and row.get("panel_owner"):
                self.mirror_input = (now,row["turn"],bars,{k for k,v in seen.items() if "status_mirror_guard" in v})
            return
        if not before or not 0<now-before[0]<=5 or self.last is None or not 0<now-self.last<=.8:
            return
        _,turn,old,existing = before
        stable = {token[0] for token,keys in seen.items()
                  if token[0].startswith("ally-") and "status_mirror_guard" in keys & self.previous.get(token,set())
                  and token not in existing}
        dropped = {k for k,h in bars.items() if k in old and old[k]>.35 and .35<=h/old[k]<=.60}
        # The marked ally can also take a hit during the conversion animation.
        # Three clean conversions are still mandatory on this same side.
        harmed = {k for k in stable if k in old and k in bars and old[k]>.35 and bars[k]<=.60*old[k]}
        if len(dropped)<3 or not harmed:
            return
        event = next((e for e in row.get("actions",()) if e.get("turn")==turn and e.get("side")=="ally"
                      and e.get("actor")=="禅心云外镜"),None)
        if not event or event.get("skill") not in (None,"万法皆空"):
            return
        event.update(skill="万法皆空",confirmed=True,evidence="release_hp_conversion_and_status_mirror_guard")
        self.history["ally","禅心云外镜","万法皆空"] = now
        self.confirmed_cast = event
        self.mirror_input = None

    def confirm_dream(self, row):
        """Link a newly visible two-charge mark to one observed release, never a click."""
        stamp = row["timestamp"]
        allies = {s["slot"]:s for s in row["slots"] if s["slot"].startswith("ally-")
                  and s.get("identity") and not s.get("conflict") and s.get("life")!="dead"}
        marked = {(k,s["unit"]) for k,s in allies.items() if s.get("dream_source")}
        if row.get("panel") and row.get("side")=="ally":
            self.dream_hit = None
            if row.get("actor")!="神无月" or not row.get("panel_owner"):
                self.dream_panel = None
                return
            source = row.get("actor_slot")
            if source not in allies or allies[source].get("unit")!="神无月":
                self.dream_panel = None
                return
            clean = {(k,s["unit"]) for k,s in allies.items() if s.get("registered")} - marked
            previous = self.dream_panel
            if previous and previous[:2]==(row["turn"],source) and 0<stamp-previous[2]<=.8:
                clear = previous[3] & clean
                marked |= previous[5]
            else:
                clear = set()
            self.dream_panel = row["turn"],source,stamp,clean,clear,marked
            return
        if not self.dream_panel:
            return
        turn,source,last,_,clear,existing = self.dream_panel
        if not 0<stamp-last<=3.5 or len(marked)!=1 or existing:
            self.dream_hit = None
            return
        key,name = token = next(iter(marked))
        seat = allies[key]
        if (token not in clear or source not in allies or allies[source].get("unit")!="神无月"
                or seat.get("dream_source")!=source or not seat.get("registered")
                or seat.get("dream_charges")!=2):
            self.dream_hit = None
            return
        prior = self.dream_hit
        self.dream_hit = stamp,token
        if not prior or prior[1]!=token or not 0<stamp-prior[0]<=.8:
            return
        event = next((e for e in row.get("actions",()) if e.get("turn")==turn and
                      e.get("side")=="ally" and e.get("actor")=="神无月"),None)
        if not event or event.get("skill") not in (None,"美梦赐予") or event.get("target"):
            return
        event.update(skill="美梦赐予", confirmed=True, evidence="release_new_dream_charges",
                     target=dict(side="ally",unit=name,slot_id=key))
        self.confirmed_cast = event
        self.dream_panel = self.dream_hit = None

    def observe(self, frame, row, reads):
        self.confirmed_cast = None
        self.confirm_dream(row)
        bank = atlas()
        if not bank:
            return
        stamp = row["timestamp"]
        for event in (*row.get("actions",()),*reads):
            owner = event.get("actor") or event.get("title_owner")
            name = event.get("skill") or event.get("name")
            side = event.get("side")
            if (not owner or not name or side not in ("ally","enemy") or
                    not (event.get("confirmed") or event.get("active_title") and event.get("ocr_score",0)>=.96)
                    or not compatible_title(owner,name)):
                continue
            token = (side,owner,name,event.get("turn",row.get("turn")))
            if token not in self.seen:
                self.history[side,owner,name] = stamp
                self.seen.add(token)
        seats = [s for s in row["slots"] if s.get("registered") and s.get("position")
                 and not s.get("conflict") and s.get("life")!="dead"]
        if self.last is None or not 0<=stamp-self.last<.18 or row.get("turn")!=self.last_turn:
            hits = locate(frame,seats,bank)
            seen = {(s["slot"],s.get("unit")):hits[s["slot"]] for s in seats if s["slot"] in hits}
            self.confirm_mirror(row,seen)
            self.stable = {}
            if self.last is not None and 0<stamp-self.last<=.80:
                self.stable = {k:v & self.previous.get(k,set()) for k,v in seen.items()}
            self.last,self.previous,self.last_turn = stamp,seen,row.get("turn")
        # At live frame rates reuse only matches with the same turn, seat
        # and actor. Revalidate the source even between template scans.
        row["observed_states"] = {}
        for seat in seats:
            key = seat["slot"]
            token = key,seat.get("unit")
            if token not in self.previous:
                continue
            seat["icon_keys"] = sorted(self.previous[token])
            stable = self.stable.get(token,())
            labels = []
            for icon in sorted(stable):
                label,source = self.resolve(icon,seat,row["slots"],stamp)
                if not label:
                    continue
                labels.append(label)
                if label=="神镜庇佑" and seat.get("shield"):
                    seat["mirror_source"]=source
                if label=="不洁之力":
                    seat["serpent_source"]=source
                # Charges cannot be read from the unnumbered 入梦 graphic.
            if labels:
                row["observed_states"][key] = seat["observed_states"] = labels
