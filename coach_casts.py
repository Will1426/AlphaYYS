"""Short cast banners, revival and source-timed protection in a live match."""
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np


@lru_cache(maxsize=1)
def glyph_bank():
    # High-pass text silhouettes in normalized viewport pixels, no player portraits.
    path=Path(__file__).with_name("coach_cast_text.npz")
    if not path.is_file():
        from vision_reference import bank, levels
        return {k[6:]: levels(k, 8) for k in bank() if k.startswith("glyph_")}
    with np.load(path,allow_pickle=False) as data:
        return {name:data[name] for name in data.files}


def banner(frame, name, bounds):
    ref=glyph_bank().get(name)
    if ref is None:
        return False
    x,y,right,bottom=bounds
    gray=cv.cvtColor(frame[y:bottom,x:right],cv.COLOR_BGR2GRAY)
    high=cv.subtract(gray,cv.GaussianBlur(gray,(7,7),1.6))
    score=cv.minMaxLoc(cv.matchTemplate(high,ref,cv.TM_CCORR_NORMED))[1]
    return score>=(.79 if name=="息吹" else .70)


@lru_cache(maxsize=1)
def dream_icons():
    path=Path(__file__).with_name("coach_dream_icons.npz")
    if not path.is_file():
        from vision_reference import levels
        refs = levels("dream")
        return () if refs is None else tuple(refs)
    with np.load(path,allow_pickle=False) as data:
        return tuple(data["refs"])


def read_dream(frame,row,bars):
    """Read one unique 入梦 tile above a confirmed friendly bar, never the suggested recipient."""
    sources=[s for s in row["slots"] if s["slot"].startswith("ally-") and s.get("unit")=="神无月"
             and s.get("life")!="dead" and not s.get("conflict")]
    if len(sources)!=1 or not dream_icons():
        return
    hits=[]
    for seat in row["slots"]:
        key=seat["slot"]
        if not key.startswith("ally-") or key[-1] not in "123456" or seat.get("life")=="dead" or seat.get("conflict"):
            continue
        lane=bars.get(int(key[-1]))
        if not lane or not seat.get("registered"):
            continue
        x,y,_,_=lane
        roi=frame[y-64:y-4,x-8:x+78]
        scores=[cv.minMaxLoc(cv.matchTemplate(roi,ref,cv.TM_CCOEFF_NORMED))[1] for ref in dream_icons()]
        if max(scores)>.84:
            hits.append((seat,2 if scores[1]>scores[0]+.08 else 1))
    if len(hits)==1:
        seat,charges=hits[0]
        seat.update(dream_source=sources[0]["slot"],dream_charges=charges)


def portrait(frame):
    # Central area of the acting portrait, excluding its animated rim.
    patch=cv.resize(frame[318:352,803:837],(16,16),interpolation=cv.INTER_AREA)
    v=patch.astype(np.float32).ravel()
    v-=v.mean()
    return v/max(1.,np.linalg.norm(v))


def frozen_markers(frame, seats):
    """Blue target discs on a selected revival skill, restricted to fallen allies."""
    found=set()
    for slot,x in ((1,143),(2,294),(3,425),(5,552),(6,712)):
        key=f"ally-{slot}"
        seat=seats.get(key,{})
        if seat.get("life")!="dead" or seat.get("conflict"):
            continue
        b,g,r=cv.split(frame[189:398,x-42:x+42].astype(np.int16))
        mask=((b>r+18)&(g>r+22)&(b>=g-12)&(g>75)).astype(np.uint8)
        _,_,stats,_=cv.connectedComponentsWithStats(mask)
        for left,top,w,h,size in stats[1:]:
            if (19<=w<=32 and 19<=h<=32 and abs(w-h)<=6 and
                    size>=.42*w*h and abs(left+w/2-42)<22):
                found.add(key)
                break
    return frozenset(found)


class LiveCasts:
    def __init__(self):
        self.pending=None
        self.protection={}
        self.spring=set()
        self.last_input=None
        self.last_event=set()
        self.mirrors={}
        self.gust={}
        self.fields={}
        self.markers=None
        self.eligible=None

    def track_effects(self,row,slots,events):
        """Carry confirmed casts over a camera change. Never substitute guesses for clicks."""
        t=row["timestamp"]
        turn=row.get("turn")
        active=row.get("actor_slot")
        for event in events:
            side=event.get("side")
            skill=event.get("skill") or event.get("name")
            owner={"万法皆空":"禅心云外镜","通灵·疾风":"神乐","积重难返":"御怨般若"}.get(skill)
            if (side not in ("ally","enemy") or not owner or event.get("actor") not in (None,owner)
                    or event.get("confirmed") is False or not (event.get("confirmed") or
                    (event.get("ocr_score") or 0)>=.92)):
                continue
            keys=[k for k,s in slots.items() if k.startswith(side+"-") and s.get("unit")==owner
                  and not s.get("conflict")]
            source=side+"-4" if owner=="神乐" else keys[0] if len(keys)==1 else None
            token=(source,skill,event.get("turn") if event.get("turn") is not None else turn)
            if not source or token in self.last_event:
                continue
            self.last_event.add(token)
            if skill=="通灵·疾风":
                self.gust[side]=dict(at=t,turn=turn,blocked_turn=None)
            elif skill=="积重难返":
                self.fields[source]=dict(at=t,turn=turn,masks=9)
            else:
                self.mirrors[side]=dict(at=t,source=source,turn=turn,remaining=2,hp={},broken=set())

        for side,state in list(self.gust.items()):
            key=side+"-4"
            seat=slots.get(key,{})
            if not seat.get("conflict") and seat.get("unit") is None:
                seat.update(unit="神乐",identity=True)
            if (state["blocked_turn"] is not None and turn!=state["blocked_turn"]
                    or not 0<=t-state["at"]<50 or seat.get("life")=="dead"):
                del self.gust[side]
            elif active==key and turn!=state["turn"]:
                state["blocked_turn"]=turn
        if self.gust:
            row["gust_cooldown"]=tuple(self.gust)

        for key,state in list(self.fields.items()):
            seat=slots.get(key,{})
            if active and turn!=state["turn"]:
                state["turn"]=turn
                if key.split("-")[0]!=active.split("-")[0]:
                    state["masks"]-=1
            if (seat.get("unit")!="御怨般若" or seat.get("life")=="dead" or state["masks"]<=0 or
                    not 0<=t-state["at"]<45 or (active==key and row.get("hannya_ready"))):
                del self.fields[key]
            else:
                seat["hannya_masks"]=state["masks"]

        for side,state in list(self.mirrors.items()):
            source=state["source"]
            if active==source and turn!=state["turn"]:
                state.update(turn=turn,remaining=state["remaining"]-1)
            if (slots.get(source,{}).get("unit")!="禅心云外镜" or not state["remaining"] or
                    not 0<=t-state["at"]<30):
                del self.mirrors[side]
                continue
            for key,seat in slots.items():
                if not key.startswith(side+"-") or seat.get("conflict") or key in state["broken"]:
                    continue
                hp=seat.get("hp") if seat.get("registered") else None
                old=state["hp"].get(key)
                # The cast itself changes HP. Wait for it to settle before
                # treating further health loss as proof the shield broke.
                if (seat.get("life")=="dead" or seat.get("shield")==0 or
                        (old is not None and hp is not None and hp<old-.035)):
                    state["broken"].add(key)
                    continue
                if hp is not None and (t-state["at"]>=1.2 or turn!=state["turn"]):
                    state["hp"][key]=hp
                seat.update(mirror_source=source,mirror_turns=state["remaining"])

    def watch(self,frame,row,reads):
        t=row["timestamp"]
        slots={s["slot"]:s for s in row["slots"]}
        self.track_effects(row,slots,(*reads,*row.get("actions",())))
        snow_menu=(row.get("actor")=="蝉冰雪女" and row.get("side")=="ally" and row.get("panel")
                   and row.get("camera")=="ally_near" and not row.get("auto"))
        if snow_menu and 2 not in row.get("disabled_buttons",()):
            marked=frozen_markers(frame,slots)
            if marked and self.markers and self.markers[0]==marked and 0<t-self.markers[1]<1.:
                self.eligible=marked
            self.markers=marked,t
            if self.eligible:
                for key,seat in slots.items():
                    if key.startswith("ally-") and seat.get("life")=="dead":
                        seat["revivable"]=key in self.eligible
        elif not row.get("panel") or row.get("actor") not in (None,"蝉冰雪女"):
            self.markers=self.eligible=None
        if row.get("panel") and row.get("actor_slot") and row.get("side")=="ally":
            self.last_input=(t,row["turn"],row["actor_slot"],row["actor"])
        def unique(side,name):
            keys=[k for k,s in slots.items() if k.startswith(side+"-") and s.get("unit")==name
                  and not s.get("conflict")]
            return keys[0] if len(keys)==1 else None
        def recent_input(name):
            return self.last_input and self.last_input[3]==name and 0<=t-self.last_input[0]<3.
        def observe_input(name):
            # This is a title, not an inferred target. Keep that distinction in the archive.
            _,turn,key,unit=self.last_input
            if (turn,unit,name) not in self.last_event:
                self.last_event.add((turn,unit,name))
                row["actions"].append(dict(turn=turn,actor=unit,skill=name,side="ally",
                                            confirmed=True,evidence="local_banner"))
        if not row.get("panel") and recent_input("蝉冰雪女") and banner(frame,"息吹",(65,162,785,400)):
            self.spring.add(self.last_input[2])
            observe_input("息吹")
        if not row.get("panel") and recent_input("笼梦祸津神") and banner(frame,"祸茧结成",(65,160,785,400)):
            observe_input("祸茧结成")
        for event in (*reads,*row.get("actions",())):
            side=event.get("side")
            if side not in ("ally","enemy") or not (event.get("confirmed") or event.get("ocr_score",0)>=.92):
                continue
            name=event.get("name") or event.get("skill")
            if name=="息吹" and (owner:=unique(side,"蝉冰雪女")):
                self.spring.add(owner)
            if name=="不洁之力" and (source:=unique(side,"八岐大蛇")):
                target=event.get("command_target") or event.get("target") or {}
                key=target.get("slot_id") if isinstance(target,dict) else None
                if key in slots and (source,event.get("turn"),key) not in self.last_event:
                    self.last_event.add((source,event.get("turn"),key))
                    self.protect(source,key,None)
        for k in self.spring:
            if k in slots and slots[k].get("unit")=="蝉冰雪女":
                slots[k]["spring_spent"]=True
        snake=unique("enemy","八岐大蛇")
        if snake and not row.get("panel") and row.get("camera")=="ally_near":
            if banner(frame,"不洁之力",(162,66,689,270)):
                self.pending=(snake,t,portrait(frame))
            if self.pending:
                source,cast,face=self.pending
                victim=unique("enemy","茨木童子")
                if t-cast>12 or source!=snake:
                    self.pending=None
                elif victim and banner(frame,"地狱之手",(160,66,690,274)):
                    self.protect(snake,victim,face)
                    self.pending=None
                elif row.get("side")=="enemy" and row.get("actor_slot") not in (None,source):
                    self.protect(snake,row["actor_slot"],face)
                    self.pending=None
        elif row.get("panel") and row.get("countdown"):
            self.pending=None
        for key,mark in list(self.protection.items()):
            source=mark["source"]
            if (key not in slots or source not in slots or slots[key].get("life")=="dead" or
                    slots[source].get("unit")!="八岐大蛇" or slots[source].get("life")=="dead"):
                del self.protection[key]
                continue
            back=row.get("actor_slot")==source or (mark["face"] is not None and
                                                    float(portrait(frame)@mark["face"])>.90)
            if back:
                if mark["away"]>=3 and not mark["active"]:
                    mark["hits"]+=1
                    if mark["hits"]>=2:
                        mark.update(active=True,away=0)
                if mark["active"]:
                    mark["away"]=0
            else:
                mark["hits"]=0
                mark["away"]+=1
                if mark["active"] and mark["away"]>=3:
                    mark["active"]=False
                    mark["turns"]-=1
            if not mark["turns"]:
                del self.protection[key]
                continue
            slots[key].update(serpent_source=source,serpent_turns=mark["turns"])

    def protect(self,source,key,face):
        if source==key or key.endswith("-4") or source.split("-")[0]!=key.split("-")[0]:
            return
        self.protection[key]=dict(source=source,turns=2,active=False,away=0,hits=0,face=face)
