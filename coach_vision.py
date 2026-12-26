from collections import Counter, deque
import re
import cv2 as cv
import numpy as np
from attention_clock import rim_side
from decision_draft_portraits import DraftPortraits
from decision_state import hud_balance, read_orbs, wish_crescents
from coach_skills import SkillMenu, unavailable_buttons
from coach_command_menu import button_patches, same_buttons
from coach_field import FriendlyLife
from coach_gust import read_queue
from coach_casts import LiveCasts
from coach_queue import QueueFaces
from coach_blink import RailWitness
from coach_release import ManualRelease
from live_manual import player_menu
from equipment_icons import circular_badge, equipment_bands
from match_tracker import LOCAL_IDENTITY_SOURCES, PICK_SEAT, PORTRAIT_MASK, patch, signature



def _queued_portrait(frame,point,icons,allowed):
    """Forecast only. Search the closest portrait within the already revealed roster."""
    if point.get("unit") in allowed:
        return point["unit"]
    if not allowed or not hasattr(icons,"vectors") or point.get("action_class"):
        return None
    ids=np.flatnonzero(np.isin(icons.names,list(allowed)))
    if not len(ids):
        return None
    x,y,r=point["x"],point["y"],point["radius"]
    samples=[]
    # Overlaps move the measured circle by a pixel or two.
    for radius in (round(.65*r),round(.75*r),round(.83*r)):
        for dx,dy in ((0,0),(0,-1),(0,1),(0,-2),(0,2),(-1,0),(1,0)):
            vector=signature(patch(frame,(x+dx,y+dy),radius))
            if vector is not None:
                samples.append(vector)
    if not samples:
        return None
    refs=icons.vectors[ids]
    observed=np.stack(samples)
    def winner(a,b,threshold,margin):
        scores=np.einsum("ij,kj->ik",a,b).max(axis=1)
        i=int(scores.argmax())
        name=icons.names[ids[i]]
        others=scores[icons.names[ids]!=name]
        if scores[i]>=threshold and (not others.size or scores[i]-others.max()>=margin):
            return str(name)
    full=winner(refs,observed,.74,.09)
    if full:
        return full
    # Re-centre colour independently on the visible half. Reject conflicting
    # halves rather than attributing the overlapping neighbour to this seat.
    def half(a,mask):
        part=a.reshape(len(a),-1,3)[:,mask,:]
        part=(part-part.mean(axis=1,keepdims=True)).reshape(len(a),-1)
        return part/np.maximum(1e-6,np.linalg.norm(part,axis=1,keepdims=True))
    top=np.nonzero(PORTRAIT_MASK)[0]<8
    matches={winner(half(refs,mask),half(observed,mask),.86,.10) for mask in (top,~top)}
    matches.discard(None)
    if len(matches)==1:
        return matches.pop()



def forecast_rail(frame,face,points,icons,locked):
    if not face or face.get("action_class"):
        return None,None
    small=[p for p in points if p is not face and rim_side(p.get("colour"))=="ally"
           and p.get("radius",0)<18 and p.get("y",0)<face.get("y",0)]
    if not small:
        return None,None
    first=max(small,key=lambda p:p["y"])
    ally=_queued_portrait(frame,first,icons,set(locked["ally"].values()))
    enemy=None
    if ally and rim_side(face.get("colour"))=="enemy":
        enemy=_queued_portrait(frame,face,icons,set(locked["enemy"].values()))
    return ally,enemy
SIDES = ("ally", "enemy")
BAN_WORD = re.compile(r"禁用|禁选|禁用式神|禁选式神|禁止选用|禁用中|BAN", re.I)



class BanReader:
    """Read names only beside a ban label, never from the two circular account avatars."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.bans = {}
        self.seen = False
        self.previous = {}
        self.last = -10.
        self.last_marker = -10.
        self.last_prompt = -10.
        self.locked = False

    def ingest(self, annotations):
        hit = {}
        for side, text, score, name in annotations:
            if score < .82 or not BAN_WORD.search(text):
                continue
            self.seen = True
            if side in SIDES and name:
                hit[side] = name
        for side,name in hit.items():
            if self.previous.get(side) == name:
                self.bans[side] = name
        self.previous = hit

    def duel_prompt(self, frame, rec, names, nameplates):
        """852x480 duel screen. Read the seal's first line and the confirmation button."""
        if frame.shape[:2] != (480,852):
            return False
        button = frame[381:418,753:815]
        # Ignore fades and the dimmed screen behind a modal dialog.
        if cv.mean(button)[1] < 72:
            return False
        crops = (frame[19:45,404:449], button, frame[201:234,534:665])
        values = rec([cv.resize(c, None, fx=2, fy=2) for c in crops])[0]
        if len(values) != 3:
            return False
        (title,ts),(action,cs),(status,ss) = [(s.replace(" ",""),score) for s,score in values]
        title_ok = title in ("禁选","禁用") and ts >= .85
        button_ok = action in ("禁选","禁用","已禁选","已禁用") and cs >= .82
        waiting = ("对方禁选中" in status or "对方禁用中" in status) and ss >= .75
        if sum((title_ok,button_ok,waiting)) < 2:
            return False
        if button_ok and action.startswith("已"):
            self.locked = True
        # Initial selection can be the previous ban. Ignore the preview until
        # the button confirms it, then require the same plaque on two scans.
        hits = nameplates(frame) if self.locked and nameplates else {}
        annotations = [(None,"禁选",1.,None)]
        for side,hit in hits.items():
            if side == "enemy" and waiting:
                continue
            if hit and hit.get("name") in names:
                annotations.append((side,"已禁选",.92,hit["name"]))
        self.ingest(annotations)
        return True

    def scan(self, frame, stamp, rec, names, icons, nameplates=None):
        if rec is None or stamp - self.last < (.4 if self.last_prompt >= 0 else .85):
            return
        self.last = stamp
        if self.duel_prompt(frame,rec,names,nameplates):
            self.last_prompt = self.last_marker = stamp
            return
        if self.last_prompt >= 0:
            self.last_prompt = self.last_marker = -10.
            self.previous.clear()
        # Horizontal labels in opening and top HUD. Candidate strips come from text pixels,
        # so a themed skin or translated icon does not define a fixed account-portrait box.
        band = frame[:185]
        gray = cv.cvtColor(band, cv.COLOR_BGR2GRAY)
        ink = cv.inRange(gray, 155, 255)
        ink = cv.morphologyEx(ink, cv.MORPH_CLOSE, np.ones((3,9), np.uint8))
        boxes = []
        for c in cv.findContours(ink, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h = cv.boundingRect(c)
            if 20 <= w <= 245 and 8 <= h <= 33 and w/h > 1.25:
                boxes.append((x,y,w,h))
        boxes = sorted(boxes, key=lambda b:(b[1],-b[2]))[:22]
        if not boxes:
            return
        crops = [cv.resize(band[max(0,y-2):min(185,y+h+2),max(0,x-3):x+w+3], None, fx=2,fy=2)
                 for x,y,w,h in boxes]
        values = rec(crops)[0]
        annotations = []
        for (raw, score), (x,y,w,h) in zip(values,boxes):
            text = raw.replace(" ", "")
            if not BAN_WORD.search(text):
                continue
            cx = x+w/2
            side = "ally" if cx<355 else "enemy" if cx>497 else None
            if "我方" in text: side = "ally"
            if "敌方" in text or "对方" in text: side = "enemy"
            candidates = [name for name in names if name in text]
            if side and not candidates:
                # Adjacent localized text or card with its own ban caption.
                for (word, confidence),(a,b,v,k) in zip(values,boxes):
                    if confidence>=.88 and abs(a+v/2-cx)<55 and abs(b-y)<47 and word in names:
                        candidates.append(word)
                if not candidates and icons:
                    for size in (38,48):
                        a,b=int(cx-size/2),y-size
                        if a<0 or b<0 or a+size>852 or (b<55 and 306<cx<545):
                            continue
                        card=band[b:y,a:a+size]
                        match=icons.read(card)
                        if match and match["score"]>=.87:
                            candidates.append(match["unit"])
            name = max(candidates,key=len) if candidates and all(n in max(candidates,key=len) for n in candidates) else None
            annotations.append((side,text,float(score),name))
        confirmed=any(any(token in word for token in ("已禁用","已禁选","禁选结果","双方确认"))
                      and conf>=.88 for word,conf in values)
        if confirmed and nameplates and any(score>=.82 for _,_,score,_ in annotations):
            for side,hit in nameplates(frame).items():
                if hit and hit.get("name") in names:
                    annotations.append((side,"已禁选",.92,hit["name"]))
        self.ingest(annotations)
        if any(score>=.82 for _,_,score,_ in annotations):
            self.last_marker=stamp



class SealReader:
    words={"御魂封印":True,"封印御魂":True,"御魂封印解除":False,"御魂恢复":False}

    def __init__(self):
        self.last=-10.
        self.votes={}

    def scan(self,frame,stamp,seats,recognize):
        if stamp-self.last<.38:
            return {}
        self.last=stamp
        bars=[s for s in seats if s.get("registered") and s.get("slot_id") and s.get("xy")]
        boxes=[]
        for s in bars:
            x,y=s["xy"]
            if s["side"]!="enemy" or s["slot_id"].endswith("-4"):
                continue
            # Text must be nearest a single registered bar. Never infer a seal from a generic square buff.
            if any(other is not s and abs(other["xy"][0]-x)<64 and abs(other["xy"][1]-y)<38 for other in bars):
                continue
            region=frame[max(0,y+6):min(480,y+35),max(0,x-53):min(852,x+54)]
            if min(region.shape[:2])<18:
                continue
            hsv=cv.cvtColor(region,cv.COLOR_BGR2HSV)
            ink=((hsv[:,:,1]>55)&(hsv[:,:,2]>115)&((hsv[:,:,0]<34)|(hsv[:,:,0]>76))).astype("uint8")
            for c in cv.findContours(cv.dilate(ink,np.ones((2,6),np.uint8)),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
                l,t,w,h=cv.boundingRect(c)
                if 34<=w<=103 and 8<=h<=23 and w>=2.7*h:
                    crop=region[max(0,t-1):t+h+1,max(0,l-1):l+w+1]
                    boxes.append((s["slot_id"],cv.resize(crop,None,fx=2,fy=2)))
        out={}
        if boxes:
            for (key,_),(word,conf) in zip(boxes,recognize([im for _,im in boxes])[0]):
                if word in self.words and conf>=.91:
                    state=self.words[word]
                    previous=self.votes.get(key)
                    if previous and previous[0]==state and 0<stamp-previous[1]<=1.3:
                        out[key]=state
                    self.votes[key]=state,stamp
        return out



def settlement_read(frame, ocr, mid, stamp, last_battle):
    from types import SimpleNamespace
    from decision_tiers import MatchResults, _anchored_settlement, _star_settlement
    result=MatchResults()
    # Share the original full-frame OCR between the existing three settlement layouts.
    full=None
    def read(image):
        nonlocal full
        if image is not frame:return ocr(image)
        if full is None:full=ocr(image)
        return full
    result.settlement_ocr=read
    result.observe(SimpleNamespace(match_id=mid,last_battle=last_battle,phase="battle"),stamp,frame,"other",read)
    if result.reads[mid]:
        return result.reads[mid][-1]["result"]
    hit=_star_settlement(frame,read) or _anchored_settlement(frame,read)
    return hit.get("result") if hit else None



class RefereeClock:
    """Only the current hexagon counts. A mid-game start yields a lower bound."""
    def __init__(self):
        self.laps = 0
        self.anchored = self.inside = self.started = False
        self.last = self.away = None

    def observe(self, row, face):
        stamp = row["timestamp"]
        if row["scene"]=="draft" and not self.started:
            self.anchored = True
        if row["scene"]!="battle":
            return
        if self.started and (stamp < self.last or stamp-self.last > 2.0):
            self.anchored = False
        self.started, self.last = True, stamp
        current = bool(face and face.get("action_class")=="duel_referee")
        if current:
            if not self.inside:
                self.laps += 1
            self.inside, self.away = True, None
        elif face and self.inside:
            if self.away is None:
                self.away = stamp
            elif stamp-self.away >= .35:
                self.inside = False
        row.update(referee_seen=current, referee_delta=self.laps,
                   referee_laps=self.laps if self.anchored else None)



class CoachReads:
    def __init__(self, loadouts=None, corrections=None):
        self.loadouts = loadouts or {}
        self.corrections = corrections
        self.mid = None
        self.ban = BanReader()
        self.seals = SealReader()
        self.gallery = DraftPortraits()
        self.menu = SkillMenu()
        from coach_reactive import ReactiveGear
        self.reactive = ReactiveGear()
        from coach_impacts import Opening
        self.opening = Opening()
        from coach_enemy import EnemyCasts
        self.enemy_casts = EnemyCasts()
        self.friendly = FriendlyLife()
        self.casts = LiveCasts()
        self.queue_faces = QueueFaces()
        self.rail_witness = RailWitness()
        self.manual_release = ManualRelease()
        self.actor_portraits = {}
        self.referee = RefereeClock()
        from coach_state_icons import StatusReader
        self.status_reader = StatusReader()
        self.last_menu = False
        self.last_buttons = None
        self.holder_probe = None
        self.seen_commander = None
        self.samples = deque(maxlen=3)
        self.actor_votes = deque(maxlen=3)
        self.turn = None
        self.confirmed_actor = None
        self.menu_face = None
        self.menu_seat = None
        self.previous_bars = {}
        self.hp_hits = deque(maxlen=24)
        self.last_orbs = (-10., None)
        self.balance_probe = None
        self.wish_probe = None
        self.result_probe=(-100.,None)
        self.result_match=None
        self.last_battle=None

    def start_match(self, mid, *, keep_settlement=False):
        art = self.menu.art
        tail = (self.last_battle, self.result_probe, self.result_match)
        self.__init__(self.loadouts, self.corrections)
        self.menu.art, self.menu.tried = art, art is not None
        self.mid = mid
        if keep_settlement:
            self.last_battle, self.result_probe, self.result_match = tail

    def identify_portrait(self, mid, face):
        from coach_client_index import portrait_owner
        alias = portrait_owner(face)
        if alias and face.get("unit") in (None,face.get("skin"),face.get("model_key"),face.get("portrait_key")):
            face["unit"] = alias
        if (mid!=self.mid or face.get("unit") or face.get("vector") is None
                or rim_side(face.get("colour"))!="ally"):
            return
        # Match-only anchors learned from the owner's own skill row. Never
        # borrow an enemy's copy, or promote an anonymous skin to a floor seat.
        scores = sorted(((float(v @ face["vector"]), n) for n,v in self.actor_portraits.items()),reverse=True)
        if scores and scores[0][0]>=.90 and (len(scores)==1 or scores[0][0]-scores[1][0]>=.09):
            face["unit"]=scores[0][1]

    def scan_ban(self, vision, frame, stamp, scene, face):
        if scene=="draft" or scene=="other" and not face:
            names = vision.catalog.units.keys() if vision.catalog else ()
            self.ban.scan(frame,stamp,getattr(vision,"roster_rec",vision.rec),names,vision.icons,
                          vision.draft.read_frame if vision.draft else None)
        return self.ban.last_marker == stamp or stamp - self.ban.last_prompt < .4

    def settlement(self, vision, frame, stamp, scene):
        if scene=="battle":
            self.last_battle,self.result_match=stamp,self.mid
        elif scene=="draft":
            self.last_battle=None
        elif (scene in ("other","result","lobby") and self.last_battle is not None
              and 0<stamp-self.last_battle<=15 and stamp-self.result_probe[0]>=.6 and vision.ocr):
            label=settlement_read(frame,vision.ocr,self.result_match,stamp,self.last_battle)
            last_time,last_label=self.result_probe
            self.result_probe=stamp,label
            if label and label==last_label and stamp-last_time<=4:
                self.last_battle=None
                return self.result_match,label
        return None

    def hp_drops(self, seats, stamp):
        current = {s["slot_id"]:(s["unit"],stamp,s["hp_ratio"],s.get("shield_ratio"))
                   for s in seats if s.get("slot_id","") and s["slot_id"].startswith(("enemy-","ally-"))
                   and s.get("unit") and s.get("registered") and not s.get("projected")
                   and s.get("shield_ratio") in (0,None) and s.get("hp_ratio") is not None}
        drops = {}
        for key,(unit,_,hp,shield) in current.items():
            old = self.previous_bars.get(key)
            if old and old[0]==unit and 0<stamp-old[1]<=.65 and hp>0 and old[2]-hp>=.035:
                drops[key]=(unit,old[2]-hp,old[3] is None or shield is None)
        self.previous_bars=current
        return drops

    def record_hp_numbers(self, drops, numbers, motion):
        if motion in ("camera_pan","field_motion"):
            return
        for key,(unit,fraction,shield_unknown) in drops.items():
            if not key.startswith("enemy-"):
                continue
            hits=[r for r in numbers if r.get("slot_id")==key and r.get("unit")==unit]
            if len(hits)==1 and hits[0].get("score",0)>=.94:
                amount=hits[0]["name"].strip().lstrip("-−")
                if amount.isdecimal() and int(amount)>0:
                    self.hp_hits.append((key,unit,int(amount),fraction,shield_unknown))

    def observe_casts(self,vision,frame,row,reads):
        # Both panel ownership and the registered HP lanes must be resolved
        # before recording the pre-cast baseline, including on the last frame.
        self.status_reader.observe(frame,row,reads)
        cast = self.status_reader.confirmed_cast
        if cast:
            for event in vision.turns.events:
                if (event["turn"]==cast["turn"] and event.get("actor")==cast["actor"]
                        and event.get("side")==cast["side"] and event.get("skill") in (None,cast["skill"])):
                    event.update(cast)
        self.casts.watch(frame,row,reads)

    def stable_balance(self, turn, stamp, reading):
        """Do not lock a transient digit during the opening fire animation."""
        if reading is None:
            self.balance_probe = None
            return None
        token = turn, reading["current"]
        prev = self.balance_probe
        if not prev or prev[0] != token or not 0 <= stamp - prev[1] <= 1.25:
            self.balance_probe = token, stamp
            return None
        if stamp - prev[1] < .30:
            return None
        self.balance_probe = token, stamp
        return reading

    def push_rail(self, strip, stamp):
        self.rail_witness.push(strip, stamp)

    def enrich(self, vision, frame, row, snap, seats, points, face, hud, reads=()):
        self._enrich(vision, frame, row, snap, seats, points, face, hud, reads)
        self.queue_faces.observe(frame, row)
        self.rail_witness.observe(frame, row, self.queue_faces)
        self.friendly.banner(frame,row,self.queue_faces.cards)
        self.friendly.verify_rail(row, snap.get("declared_life") or ())
        self.friendly.settle_sparse(frame,row,snap.get("declared_life") or ())
        self.friendly.respect_announcements(row)
        self.manual_release.observe(frame, row, vision.turns, vision.catalog, self.queue_faces)
        if row.get("panel_owner") and self.queue_faces.learned:
            self.queue_faces.backfill(row, vision.turns.events)

    def _enrich(self, vision, frame, row, snap, seats, points, face, hud, reads):
        mid,stamp = snap["match_id"], row["timestamp"]
        if mid != self.mid:
            self.start_match(mid)
        self.menu.prepare(vision.catalog)
        scene = row["scene"]
        self.referee.observe(row,face)
        if self.hp_hits:
            row["hp_hits"]=tuple(self.hp_hits)
        if scene=="draft":
            self.gallery.observe(mid,stamp,frame)
        locked = {side:{int(i):name for i,name in snap.get("locked_picks",{}).get(side,{}).items()
                        if str(i).isdigit() and int(i) in PICK_SEAT} for side in SIDES}
        if vision.draft and vision.draft.match_id == mid:
            # This advances after the card row is stable, even when a nameplate was covered.
            row["revealed_rounds"]=getattr(vision.draft,"last_count",None)
            for (ordinal,side),name in vision.draft.confirmed.items():
                locked[side][ordinal] = name
        manual, commander, *gear_by_seat = self.corrections(mid) if self.corrections else ({}, None)
        gear = {**self.loadouts, **gear_by_seat[0]} if gear_by_seat else self.loadouts
        locked["ally"].update({int(i):name for i,name in manual.items() if str(i).isdigit() and int(i) in PICK_SEAT})
        row.update(match_id=mid, picks=locked, bans=dict(self.ban.bans), ban_seen=self.ban.seen, ban_locked=self.ban.locked,
                   ban_phase=row.get("match_stage")!="battle" and scene!="battle" and stamp-self.ban.last_marker<1.5,
                   camera=vision.geom.view, auto=hud.get("toggle") in ("自动","auto") and bool(hud.get("auto_cards")), actor_slot=None,
                   rail=[], orbs={}, orb_progress=None, soul_seals={},
                   nonstandard=bool(hud.get("controlled_enemy") or
                                    any(r.get("kind")=="system" and r.get("name")=="时之隙" for r in reads)))
        observed = {s["slot_id"]:s for s in seats if s.get("slot_id")}
        originals = {s["slot_id"]:s for s in snap.get("slots",())}
        conflicts = {s.get("slot_id") for s in snap.get("identity_conflicts",())}
        for s in row["slots"]:
            key=s["slot"]
            local=observed.get(key,{})
            known=originals.get(key,{})
            side,_,ordinal=key.partition("-")
            pick = next((name for i,name in locked.get(side,{}).items() if str(i).isdigit() and str(PICK_SEAT.get(int(i)))==ordinal),None)
            consistent=not (pick and s["unit"] and s["unit"]!=pick)
            s["unit"]=pick or s["unit"]
            if key=="ally-4" and (commander or self.seen_commander):
                s["unit"] = commander or self.seen_commander
            state = snap.get("declared_life",{}).get(key) or known.get("life_state") or s.get("life")
            s.update(life={"defeated":"dead","visible_with_hp":"alive"}.get(state,state), position=local.get("xy"), identity=bool(
                consistent and key not in conflicts and (pick or known.get("name_source") in LOCAL_IDENTITY_SOURCES
                or known.get("name_source") in {"confirmed_master","commander_lock","master_skill"})),
                conflict=not consistent or key in conflicts)
        # Resolve a duplicate's equipped set only when the visual evidence is seat-specific.
        for side in SIDES:
            counts=Counter(s["unit"] for s in row["slots"] if s["slot"].startswith(side+"-") and s["unit"])
            for s in row["slots"]:
                if s["slot"].startswith(side+"-") and counts[s["unit"]]>1:
                    s["equipment"]=None
        row["rail"],row["rail_front"]=read_queue(frame,points,face,row["slots"])
        if scene=="battle":
            self.friendly.update(frame,row,reads)
            if getattr(getattr(vision,"gear",None),"art",None) is not None:
                self.reactive.observe(frame,row,vision.gear.art)
        if scene=="battle" and row.get("side")=="enemy" and not hud.get("panel") and not row["auto"]:
            row["queue_candidate"],row["queue_enemy"]=forecast_rail(frame,face,points,getattr(vision,"icons",None),locked)
        row["natural_opening"]=scene=="battle" and not face and not vision.turns.active and not reads and not hud.get("panel")
        if scene != "battle" or not (face or player_menu(hud)):
            if scene=="battle":
                self.observe_casts(vision,frame,row,reads)
            self.last_menu=False
            self.last_buttons=None
            self.menu.panel_proof=self.menu.probe=None
            self.samples.clear()
            return
        if vision.rec:
            row["soul_seals"]=self.seals.scan(frame,stamp,seats,vision.hud.recognize)
        turn = (mid,row["turn"])
        if turn != self.turn:
            self.turn, self.confirmed_actor, self.menu_seat = turn,None,None
            self.menu_face = None
            self.last_orbs=(-10.,None)
            self.actor_votes.clear()
            self.samples.clear()
        if row["phase"] in ("pre_turn","waiting") and row["side"]=="ally" and not self.confirmed_actor:
            self.samples.append(frame)
        open_menu = row["side"]=="ally" and player_menu(hud) and row["phase"] in ("pre_turn","waiting")
        if open_menu and not self.last_menu:
            self.last_orbs=(-10.,None)
            self.balance_probe = self.wish_probe = None
        self.last_menu=open_menu
        portrait = face if face and face.get("vector") is not None and not face.get("action_class") else None
        if (open_menu and self.confirmed_actor and self.menu_face is not None and portrait
                and not vision.turns.clock.same(self.menu_face, portrait)):
            # The existing clock can bridge a cut-in. An accepted menu belongs to its portrait.
            previous = self.confirmed_actor[1]
            self.menu_face = self.menu_seat = self.confirmed_actor = None
            self.last_orbs=(-10.,None)
            self.actor_votes.clear()
            self.samples.clear()
            vision.turns.player_actor = None
            if row.get("actor")==previous:
                row["actor"] = vision.turns.actor = None
        candidates = {f"ally-{PICK_SEAT[int(i)]}":name for i,name in locked["ally"].items() if name}
        for seat in row["slots"]:
            if (seat.get("identity") and seat.get("unit") and not seat.get("conflict")
                    and seat["slot"].startswith("ally-") and seat["slot"]!="ally-4"):
                candidates.setdefault(seat["slot"],seat["unit"])
        master = next((s for s in row["slots"] if s["slot"]=="ally-4" and s["unit"] and
                       (s["identity"] or commander)),None)
        if master:
            candidates["ally-4"] = master["unit"]
        panel=self.menu.read_panel(frame,stamp,candidates) if open_menu else None
        if panel and panel[0]=="ally-4" and commander and commander!=panel[1]:
            panel=None
        if not open_menu:
            self.menu.probe=None
            self.menu.panel_proof=None
            self.last_buttons=None
        elif not panel and self.last_buttons and not self.confirmed_actor:
            last,key,owner,buttons=self.last_buttons
            if (0<stamp-last<=.8 and candidates.get(key)==owner and row.get("actor") in (None,owner)
                    and row.get("countdown") and same_buttons(buttons,button_patches(frame))):
                self.confirmed_actor=(key,owner)
        if panel:
            key,owner,paths,count,disabled=panel
            if key=="ally-4":
                self.seen_commander=owner
                candidates[key]=owner
                for seat in row["slots"]:
                    if seat["slot"]==key:
                        seat.update(unit=owner,identity=True,conflict=False)
                row["command_count"]=count
            row.update(skill_paths=dict(paths),disabled_buttons=disabled,panel_owner=True)
            if self.menu.panel_ids:
                row.update(icon_actor=owner,panel_evidence=self.menu.panel_ids)
            if portrait and rim_side(portrait.get("colour"))=="ally" and key!="ally-4":
                self.actor_portraits[owner] = portrait["vector"].copy()
            self.confirmed_actor=(key,owner)
            self.menu_seat=None
        if (self.confirmed_actor and self.confirmed_actor[0] is not None
                and candidates.get(self.confirmed_actor[0])!=self.confirmed_actor[1]):
            self.confirmed_actor = self.menu_seat = None
            vision.turns.player_actor = None
        if open_menu and not self.confirmed_actor:
            learned = vision.tracker.menu_actor(face, candidates) if vision.tracker else None
            if learned:
                self.confirmed_actor = learned
            else:
                badge_name = None
                if face and gear and vision.gear.art:
                    badge = circular_badge(frame, face, equipment_bands(frame))
                    if badge.get("status")=="circle":
                        x,y,r,b = badge["box"]
                        recognized = vision.gear.art.read(cv.resize(frame[y:b,x:r], (24,24)))
                        if recognized:
                            badge_name = recognized[0]
                hit = self.menu.identify(vision,frame,candidates,badge_name,gear)
                if hit:
                    self.confirmed_actor = self.menu_seat = hit
        if not open_menu:
            self.holder_probe=None
        elif not panel and not self.confirmed_actor and portrait and candidates:
            from coach_queue import disk, client_faces
            # Compare against all skins, including unlabelled rivals, before
            # intersecting a single winning holder with the locked roster.
            bank=client_faces()
            found=None
            if bank is not None:
                labels,refs=bank
                query=np.stack([disk(frame,820,y,r) for y in (333,334,335) for r in (17,19,21)])
                scores=np.einsum("ij,kj->ik",refs,query).max(axis=1)
                i=int(scores.argmax())
                name=str(labels[i])
                keys=[k for k,v in candidates.items() if v==name]
                if (name and len(keys)==1 and scores[i]>=.9 and row.get("actor") in (None,name)
                        and scores[i]-scores[labels!=name].max(initial=0.)>=.075):
                    found=(keys[0],name)
            local = self.queue_faces.draft_holder(frame, row, candidates)
            if found and local and found != local:
                found = None
            else:
                found = found or local
            old=self.holder_probe
            self.holder_probe=(turn,stamp,found,button_patches(frame))
            if (found and old and old[0]==turn and old[2]==found and 0<stamp-old[1]<=.85
                    and same_buttons(old[3],self.holder_probe[3])):
                self.confirmed_actor=found
        if open_menu and self.menu_seat and vision.tracker and face and not face.get("action_class"):
            clock = vision.turns.clock
            if clock.active and clock.same(clock.active["anchor"],face):
                vision.tracker.remember_menu(self.menu_seat,face,frame)
                self.menu_seat = None
        if not self.confirmed_actor and len(self.samples)>=2 and row["side"]=="ally" and row["phase"] in ("pre_turn","waiting"):
            hit=self.gallery.identify(mid,stamp,tuple(self.samples),locked)
            if hit and locked["ally"].get(hit["ordinal"])==hit["unit"]:
                self.confirmed_actor=(f"ally-{PICK_SEAT[hit['ordinal']]}",hit["unit"])
        actor=row["actor"]
        if open_menu and self.confirmed_actor:
            actor = vision.turns.actor = vision.turns.player_actor = self.confirmed_actor[1]
            row["actor"] = actor
        if row["side"]=="ally" and row["phase"] in ("pre_turn","waiting") and hud.get("panel") and vision.tracker and not self.confirmed_actor:
            hit=vision.tracker.actor(frame)
            name=hit.get("unit")
            self.actor_votes.append(name)
            if name and self.actor_votes.count(name)>=2 and actor in (None,name):
                picks=[i for i,n in locked["ally"].items() if n==name]
                if len(picks)==1:
                    self.confirmed_actor=(f"ally-{PICK_SEAT[int(picks[0])]}",name)
        if self.confirmed_actor and row["side"]=="ally" and actor in (None,self.confirmed_actor[1]):
            row["actor_slot"],row["actor"]=self.confirmed_actor
            if open_menu and portrait and self.menu_face is None:
                self.menu_face = portrait
        else:
            keys=[s["slot"] for s in row["slots"] if s["unit"]==actor and actor and row["side"] and
                  s["slot"].startswith(row["side"]+"-") and not s["conflict"]]
            if len(keys)==1:
                row["actor_slot"]=keys[0]
        if not row.get("command_count") and hud.get("panel") and row["side"]=="ally" and row["phase"] in ("pre_turn","waiting"):
            paths=self.menu.observe(vision,frame,stamp,row["actor_slot"],row["actor"])
            # Keep alternate/submenu choices without overriding the live button positions.
            row["skill_paths"]={**paths,**row.get("skill_paths",{})}
        else:
            self.menu.tail.clear()
        if open_menu and (row.get("actor_slot") or panel):
            if (row.get("actor") and row["actor_slot"]!="ally-4" and
                    candidates.get(row["actor_slot"])==row["actor"]):
                patches=button_patches(frame)
                # Wish/cooldown overlays can obscure every cost badge. A repeated
                # holder on its own locked card + unchanged button interiors is
                # sufficient to buffer a release, never to infer a selected skill.
                if self.last_buttons and self.confirmed_actor and not panel:
                    last,key,owner,old=self.last_buttons
                    if (0<stamp-last<=.55 and (key,owner)==self.confirmed_actor
                            and row["actor_slot"]==key and same_buttons(old,patches)
                            and not row.get("skill_conflict") and not row.get("nonstandard")
                            and not row.get("auto") and any(
                                s["slot"]==key and s.get("unit")==owner and s.get("identity")
                                and not s.get("conflict") and s.get("life")!="dead" for s in row["slots"])):
                        row["release_owner"]=True
                self.last_buttons=stamp,row["actor_slot"],row["actor"],patches
            if row["actor_slot"]:
                self.friendly.actor(row)
            disabled=set(row.get("disabled_buttons",()))
            shaded=unavailable_buttons(frame,row.get("command_count",3))
            disabled.update(shaded)
            if (row.get("actor") and row.get("actor_slot") and row["actor_slot"]!="ally-4"
                    and row.get("countdown") and not row.get("auto") and row.get("side")=="ally"):
                lit=tuple(self.menu.confirmed_active(frame,row["actor"],shaded))
                if lit:
                    row["lit_active"]=lit
                    disabled.difference_update(lit)
            row["disabled_buttons"]=tuple(sorted(disabled))
            row["button_check"]=True
            if row.get("actor")=="御怨般若" and 2 not in disabled:
                row["hannya_ready"]=self.menu.lit_button(frame,"御怨般若","积重难返",2)
            if row.get("actor")=="封阳君" and 2 in row.get("lit_active",()):
                row["feng_switch_lit"]=True
            if row.get("command_count"):
                row["skill_paths"]={s:p for s,p in row["skill_paths"].items() if int(p) not in disabled}
        self.observe_casts(vision,frame,row,reads)
        eq=vision.gear.history.last_observation.get((mid,row["side"],row["actor"]),({},None))[0]
        if row["actor_slot"] and eq.get("status") in ("confirmed","high-confidence") and eq.get("frames"):
            if vision.turns.active and eq["frames"][-1]>=vision.turns.active["start_frame"] and row["actor"]==vision.turns.actor:
                row["gear_event"]=dict(slot=row["actor_slot"],name=eq["set"],origin=eq["state_origin"])
        self.read_resources(vision, frame, row, turn, stamp, open_menu)

    def read_resources(self, vision, frame, row, turn, stamp, open_menu):
        anchored = "battle_orbs" in vision.templates
        probe = None
        if vision.rec is not None and (anchored or open_menu) and stamp-self.last_orbs[0]>=.45:
            if anchored:
                read=read_orbs(frame,vision.hud.recognize)
            else:
                probe=hud_balance(frame,vision.hud.recognize)
                read=self.stable_balance(turn,stamp,probe)
            self.last_orbs=(stamp,read)
        when,read=self.last_orbs
        # Sample both counters together. Waiting for ordinary fire before taking
        # the first wish sample can freeze a decision one frame too soon.
        candidate=probe or read
        if not candidate or not 0 <= stamp-when < .8 or candidate["current"] is None:
            return
        current=candidate["current"]
        if read:
            row["orbs"]["ally"]=current
            row["orb_progress"]=read["progress"]
        owners=[s for s in row["slots"] if s["slot"].startswith("ally-") and
                s.get("unit")=="因幡辉夜姬" and s.get("identity") and
                not s.get("conflict") and s.get("life")!="dead"]
        if len(owners)!=1:
            self.wish_probe=None
            return
        count=wish_crescents(frame,current)
        token=(turn,owners[0]["slot"],current,count)
        old=self.wish_probe
        self.wish_probe=token,stamp
        if read:
            if old and old[0]==token and 0<stamp-old[1]<=.7:
                row.update(wish_orbs=count, wish_owner=owners[0]["slot"])
            else:
                row["wish_pending"]=True
