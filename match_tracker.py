"""Causal match-local roster, unit seats and player-turn identity at 852 x 480."""
from collections import Counter, defaultdict, deque
from contextlib import closing
from itertools import permutations
from math import dist
from pathlib import Path
import sqlite3

import cv2 as cv
import numpy as np

from battle_hud import turn_order
from catalog import DEFAULT_DB
from seat_registration import ArenaRegistration, CameraLandmarks
from arena_seats import near_view, fit_formation, projection, track_bands
from replay_vision import cjk

SIDES = ("ally", "enemy")
DRAFT_SIDE = {"left": "ally", "right": "enemy"}
DRAFT_ZONE = {"left": (161, 90, 349, 318), "right": (502, 90, 696, 318)}
PORTRAIT_MASK = np.sum((np.indices((16, 16)) - 7.5) ** 2, axis=0) <= 45
SIFT = cv.SIFT_create(nfeatures=180, contrastThreshold=.024)
# Published arena floor layout, 2022-08-09, illustration 2.
# https://k.sina.cn/article_1649185463_624c92b7020012ka9.html
# Ordinals refer to confirmed reveals. Seat indices are in the team's OWN
# near-camera coordinate system; projection() handles both camera directions.
PICK_SEAT = {1:2, 2:3, 3:5, 4:1, 5:6}
FLOOR_PICK = {seat:pick for pick,seat in PICK_SEAT.items()}
DRAFT_LAYOUT_SOURCE = "confirmed_draft_round_floor_layout"
LOCAL_IDENTITY_SOURCES = {
    "manual_ocr_distinct_recipient", "unique_active_caption_at_hp_track",
    "roster_and_repeated_local_cast", "explicit_occupant_change",
}


def read_draft_choice(rec,crops,known):
    """Resolve multi-crop OCR against unit names. A single fuzzy read cannot name a pick."""
    if not crops:
        return None
    exact,partial=defaultdict(list),defaultdict(list)
    catalog={cjk(n):n for n in known}
    for raw,score in rec(crops):
        word=cjk(raw)
        if word in catalog and score>=.86:
            exact[catalog[word]].append(float(score))
        elif len(word)>=4 and score>=.73:
            plausible=[n for key,n in catalog.items() if len(key)==len(word)
                       and sum(a!=b for a,b in zip(word,key))==1]
            if len(plausible)==1:
                partial[plausible[0]].append(float(score))
    votes=exact or {k:v for k,v in partial.items() if len(v)>=2 and max(v)>=.86}
    ranked=sorted(votes,key=lambda n:(len(votes[n]),len(n),max(votes[n])),reverse=True)
    if not ranked or (not exact and len(ranked)>1):
        return None
    name=ranked[0]
    return {"name":name,"score":round(max(votes[name]),3),"reads":len(votes[name]),
            "method":"draft_catalog_exact" if exact else "draft_catalog_consensus"}


def patch(frame, xy, radius):
    x, y = map(int, xy)
    return frame[max(0, y-radius):y+radius, max(0, x-radius):x+radius]


def signature(image):
    if image.size == 0:
        return None
    small = cv.resize(image, (16, 16), interpolation=cv.INTER_AREA)
    pixels = small[PORTRAIT_MASK].astype(np.float32)
    if pixels.std(axis=0).max() < 8:
        return None
    pixels -= pixels.mean(axis=0)
    pixels = pixels.ravel()
    return pixels / max(float(np.linalg.norm(pixels)), 1e-6)


class IconIndex:
    """The catalog stores 16x16 RGB portraits, including skin variants."""
    def __init__(self, db, exclude_video=None):
        vectors, names = [], []
        with closing(sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro", uri=True)) as cx:
            for name, blob in cx.execute("select owner,rgb16 from icon where kind='char'"):
                image = np.frombuffer(blob, np.uint8).reshape(16, 16, 3)[:, :, ::-1]
                vector = signature(image)
                if vector is not None:
                    vectors.append(vector)
                    names.append(name)
        if exclude_video:
            from equipment_icons import development_crops
            for name,im in development_crops("portrait",exclude_video):
                h,w=im.shape[:2]
                vector=signature(im[round(.125*h):round(.875*h),round(.125*w):round(.875*w)])
                if vector is not None:
                    vectors.append(vector)
                    names.append(name)
        if not vectors and not exclude_video:
            from vision_reference import bank, vectors as signatures
            if bank():
                self.names = bank()["people"]
                self.vectors = signatures("card")
                return
        self.vectors = np.array(vectors, dtype=np.float32)
        self.names = np.array(names)

    def read(self, image, allowed=()):
        vector = signature(image)
        if vector is None or not len(self.names):
            return None
        # Reject a roster-constrained match if an outside image fits substantially better.
        scores = np.einsum("ij,j->i", self.vectors, vector)
        best_global = float(scores.max())
        index = np.flatnonzero(np.isin(self.names, list(allowed))) if allowed else np.arange(len(scores))
        if not len(index):
            return None
        i = index[scores[index].argmax()]
        name = self.names[i]
        others = scores[index[self.names[index] != name]]
        second = float(others.max()) if len(others) else 0.
        score = float(scores[i])
        if score < (.74 if allowed else .83) or score < second+.07 or score < best_global-.04:
            return None
        return {"unit": str(name), "score": round(score, 3)}


def keypoints(image):
    if min(image.shape[:2]) < 16:
        return None
    pts, desc = SIFT.detectAndCompute(cv.cvtColor(image, cv.COLOR_BGR2GRAY), None)
    if desc is None or len(pts) < 8:
        return None
    return np.float32([p.pt for p in pts]), desc


def geometric_agreement(reference, query):
    if reference is None or query is None:
        return 0
    a, ad = reference
    b, bd = query
    pairs = cv.BFMatcher(cv.NORM_L2).knnMatch(ad, bd, k=2)
    kept = [first for first, second in pairs if first.distance < .71*second.distance]
    if len(kept) < 7:
        return 0
    source = np.float32([a[k.queryIdx] for k in kept])
    target = np.float32([b[k.trainIdx] for k in kept])
    transform, mask = cv.estimateAffinePartial2D(source, target, method=cv.RANSAC,
                                                  ransacReprojThreshold=2.8, maxIters=300)
    if transform is None or not .18 < np.linalg.norm(transform[0,:2]) < 4.:
        return 0
    mask = mask.ravel().astype(bool)
    valid = np.unique(target[mask].round(), axis=0)
    if len(valid) < 6 or mask.mean() < .65 or np.min(np.ptp(valid,axis=0)) < 10:
        return 0
    return len(valid)


def rail_face(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    crop = gray[208:418, 790:852]
    circles = cv.HoughCircles(crop, cv.HOUGH_GRADIENT, dp=1, minDist=25, param1=110,
                              param2=34, minRadius=17, maxRadius=26)
    candidates = [] if circles is None else [(round(x)+790, round(y)+208, round(r))
                                              for x,y,r in circles[0] if 17 <= x <= 49]
    if len(candidates) == 1:
        x, y, r = candidates[0]
        return patch(frame, (x,y), r-3), "enlarged"
    rail = turn_order(gray)
    if len(rail) >= 2 and rail[-1][1] >= 275:
        return patch(frame, rail[-1], 11), "bottom"
    return None, None


def ring_side(frame, xy):
    x,y = xy
    border = patch(frame, (x,y), 15)
    if border.shape[:2] != (30,30):
        return None
    grid = np.indices((30,30))-15
    rr = np.square(grid).sum(axis=0)
    hue,sat,val = cv.split(cv.cvtColor(border,cv.COLOR_BGR2HSV))
    visible = (rr>=11**2) & (rr<=14**2) & (sat>75) & (val>90)
    red = np.count_nonzero(visible & ((hue<9)|(hue>172)))
    blue = np.count_nonzero(visible & (hue>88)&(hue<121))
    if red>24 and red>3*blue:
        return "enemy"
    if blue>24 and blue>3*red:
        return "ally"
    return None


class MatchTracker:
    def __init__(self, labels=(), db=DEFAULT_DB, catalog=None):
        self.icons = IconIndex(db)
        self.roles = {n:r.get("role") for n,r in getattr(catalog,"units",{}).items()}
        from draft_species import draft_names
        for name in draft_names():
            self.roles.setdefault(name,"shikigami")
        # Use OCR output that was actually observable by the given time. Aggregated
        # OCR events carry the best read of an interval, which may occur at its end.
        self.events = deque(sorted(
            ((float(e.get("end_s",e.get("time_s",e.get("start_s",0)))),e) for e in labels
             if e.get("type") in ("draft_name","skill")),
            key=lambda p:p[0]))
        self.match_id = 0
        self.clock = -1.
        self.reset_match()

    def reset_match(self, phase="waiting"):
        self.match_id += 1
        self.phase = phase
        self.started = None
        self.last_battle = None
        self.draft = {side:Counter() for side in SIDES}
        self.confirmed = {side:{} for side in SIDES}
        self.locked_picks = {side:{} for side in SIDES}
        self.identity_conflicts = []
        self.slots = []
        self.camera = None
        self.logical_names = {}
        self.projections = {}
        self.floor_registration = ArenaRegistration()
        self.camera_landmarks = CameraLandmarks()
        self.pose_bank = {True:deque(maxlen=50),False:deque(maxlen=50)}
        self.logical_seats = {}
        self.registered_sides = set()
        self.current_bands = {side:[] for side in SIDES}
        self.appearances = defaultdict(list)
        self.draft_shapes = defaultdict(list)
        self.actor_refs = defaultdict(list)
        self.menu_refs = {}
        self.opening_votes = Counter()
        self.cast_hints = defaultdict(list)
        self.master_captions = defaultdict(list)
        self.last_opening = self.last_visual = -100.

    def _roster(self, side):
        picks = self.locked_picks[side]
        # A pair of separately revealed cards can be two builds of one species.
        confirmed = [picks[i] for i in sorted(picks)]
        confirmed.extend(n for n in self.confirmed[side] if n not in picks.values())
        draft = [n for n,_ in self.draft[side].most_common() if n not in confirmed]
        result = confirmed + draft
        ordinary = [n for n in result if self.roles.get(n) != "onmyoji"][:5]
        master = [n for n in result if self.roles.get(n) == "onmyoji"][:1]
        return ordinary + master

    def lock_pick(self,side,ordinal,name):
        """A revealed draft card establishes a roster member, independently of floor ordering."""
        if side not in SIDES or ordinal not in range(1,6) or name not in self.roles:
            return False
        if ordinal in self.locked_picks[side]:
            return self.locked_picks[side][ordinal]==name
        self.locked_picks[side][ordinal]=name
        self._confirm(side,name,"revealed_draft_round")
        seat=self.logical_seats.get(f"{side}:{PICK_SEAT[ordinal]}")
        if seat is not None:
            self._apply_locked(seat)
        return True

    def _confirm(self, side, name, reason):
        if name:
            if reason=="revealed_draft_round":
                self.confirmed[side][name]=reason
            else:
                self.confirmed[side].setdefault(name, reason)

    def _conflict(self, seat, expected, candidate, source, outcome):
        row={"side":seat["side"],"slot_id":seat["slot_id"],"generation":seat["generation"],
             "draft_ordinal":seat.get("draft_ordinal"),"expected":expected,
             "observed":candidate,"observed_source":source,"resolution":outcome}
        if row not in self.identity_conflicts:
            self.identity_conflicts.append(row)

    def _apply_locked(self, seat):
        side=seat["side"]
        if side not in self.registered_sides:
            return
        ordinal=FLOOR_PICK.get(int(seat["logical_id"].split(":")[-1]))
        name=self.locked_picks[side].get(ordinal)
        if name is None or seat["generation"]!=1:
            return
        seat.update(draft_ordinal=ordinal,draft_expected_unit=name)
        current=seat.get("unit")
        if current and current!=name:
            previous=seat.get("name_source")
            if previous in LOCAL_IDENTITY_SOURCES:
                self._conflict(seat,name,current,previous,"existing_independent_observation_retained")
                return
            self._conflict(seat,name,current,previous,"weaker_identity_replaced_by_locked_pick")
        for other in self.logical_seats.values():
            if other is seat or other["side"]!=side or other.get("unit")!=name:
                continue
            other_pick=FLOOR_PICK.get(int(other["logical_id"].split(":")[-1]))
            if other.get("generation")==1 and self.locked_picks[side].get(other_pick)==name:
                continue
            if other.get("name_source") in LOCAL_IDENTITY_SOURCES:
                self._conflict(seat,name,name,other["name_source"],"independent_observation_on_"+other["slot_id"])
                return
            other["unit"]=other["name_source"]=None
            other["kind"]="unknown"
            self.logical_names.pop(other["logical_id"],None)
        seat.update(unit=name,kind=self.roles.get(name,"shikigami"),name_source=DRAFT_LAYOUT_SOURCE)
        self.logical_names[seat["logical_id"]]=name,DRAFT_LAYOUT_SOURCE

    def _on_draft(self):
        if self.phase == "battle":
            if self.camera is not None or self.started is None or self.clock-self.started>5.:
                self.reset_match()
            else:
                self.started=self.last_battle=None
        self.phase = "draft"

    def ingest_draft(self, time_s, side, name, frame=None):
        """Accept a live nameplate read at its capture time, optionally with its frame."""
        if float(time_s) < self.clock-1e-5:
            raise ValueError("MatchTracker requires chronological draft observations")
        if side not in DRAFT_SIDE or not name:
            return
        self.clock = float(time_s)
        self._on_draft()
        self._draft_name({"side":side, "name":name},frame)

    def _draft_name(self, event, frame):
        side = DRAFT_SIDE.get(event.get("side"))
        name = event.get("name")
        if not side or not name or event.get("score",1.) < .82:
            return
        self.draft[side][name] += 1
        # Automatically paired with a simultaneous nameplate. Keep only descriptors
        # in memory for this match, never export screenshots to a reference library.
        gallery = self.draft_shapes[(side,name)]
        if frame is not None and len(gallery)<2 and (not gallery or self.clock-gallery[-1][0]>=1):
            x,y,r,b = DRAFT_ZONE[event["side"]]
            feature = keypoints(frame[y:b,x:r])
            if feature is not None:
                gallery.append((self.clock, feature))

    def observe(self, time_s, frame, scene="battle", *, bands=None):
        time_s = float(time_s)
        if time_s < self.clock-1e-5:
            raise ValueError("MatchTracker requires chronological frames")
        self.clock = time_s
        due = []
        while self.events and self.events[0][0] <= time_s+.00001:
            due.append(self.events.popleft())
        if scene=="draft":
            self._on_draft()
        for stamp, event in due:
            if event["type"]=="draft_name":
                self._on_draft()
                self._draft_name(event,frame if scene=="draft" and abs(stamp-time_s)<.08 else None)
        if scene!="battle":
            if scene in ("result","lobby") and self.phase=="battle":
                self.reset_match()
            return
        if self.phase != "battle":
            self.started = time_s
            self.phase = "battle"
        self.last_battle = time_s
        if frame is not None:
            self._seat_updates(frame,time_s,bands)
            if time_s-self.started<9 and time_s-self.last_opening>=.9:
                self._opening(frame)
                self.last_opening = time_s
        for stamp,event in due:
            owners = event.get("owner_forms") or []
            if (event["type"]=="skill" and event.get("method") in ("caption_ocr","gold_plaque_ocr")
                and len(owners)==1 and event.get("title_box") and stamp>=self.started and time_s-stamp<=1.1):
                x,y,r,b = event["title_box"]
                kinds=event.get("skill_kinds") or [event.get("display_kind")]
                self.observe_caption(owners[0],((x+r)/2,(y+b)/2),stamp,frame,
                                     kind=kinds[0] if len(kinds)==1 else None,score=event.get("score"))

    def _opening(self, frame):
        rail = turn_order(cv.cvtColor(frame,cv.COLOR_BGR2GRAY))
        for xy in rail:
            side = ring_side(frame,xy)
            if not side:
                continue
            result = self.icons.read(patch(frame,xy,12))
            if result:
                key = (side,result["unit"])
                self.opening_votes[key] += 1
                if self.opening_votes[key]>=2:
                    self._confirm(*key,"opening_rail_portrait")

    def _shape_name(self, image, side):
        if not self.draft_shapes:
            return None
        allowed = self._roster(side)
        features = keypoints(image)
        ranked = []
        for (s,n),refs in self.draft_shapes.items():
            if s==side and n in allowed and refs:
                score = max(geometric_agreement(ref,features) for _,ref in refs)
                ranked.append((score,n))
        ranked.sort(reverse=True)
        if ranked and ranked[0][0]>=7 and (len(ranked)==1 or ranked[0][0]>=ranked[1][0]+3):
            return ranked[0][1]
        return None

    def _assign(self, slot, name, reason):
        if not name:
            return
        if str(slot.get("logical_id") or "").endswith(":4") and self.roles.get(name)!="onmyoji":return
        locked=slot.get("draft_expected_unit")
        if locked and slot["generation"]==1:
            if locked!=name and reason in LOCAL_IDENTITY_SOURCES:
                self._conflict(slot,locked,name,reason,"locked_pick_retained")
            return
        if slot["unit"] not in (None,name):return
        if (self.roles.get(name) in ("onmyoji","shikigami") and
            (self.roles[name]=="onmyoji")!=(slot["logical_id"].endswith(":4"))):
            return
        if any(s is not slot and s["unit"]==name and s["side"]==slot["side"]
               for s in self.slots):
            return
        slot["unit"],slot["name_source"] = name,reason
        slot["kind"] = self.roles.get(name) or "roster_unit"
        if slot.get("logical_id"):
            self.logical_names[slot["logical_id"]] = name,reason
        self._confirm(slot["side"],name,reason)

    def observe_caption(self,owner,xy,stamp,frame,*,kind=None,score=None):
        """Bind a uniquely database-owned local action to its geometrically supported seat."""
        if not owner or not xy or frame is None or not self.camera:
            return
        if kind in ("被动","passive","印记","幻境触发","状态","御魂"):
            return
        bars=self._bars(frame)
        cam=self._camera_evidence(bars,frame)
        if cam and cam!=self.camera:
            return
        active=kind in ("技能","普攻","主动","active","basic")
        local=self._caption_seat(bars,xy)
        if active and self.roles.get(owner)=="onmyoji":
            master=self._master_caption_seat(bars,xy)
            if master is not None and (local is None or master[-1] is local[-1]):
                local=master
        if local is None:return
        side,x,y,s=local
        is_master=(self.roles.get(owner)=="onmyoji" and
                   s["logical_id"]==side+":4" and side in self.registered_sides)
        if is_master and active and score is not None and score>=.78:
            samples=self.master_captions[(s["logical_id"],owner,s["generation"])]
            if not samples or stamp-samples[-1][0]>=.12:
                samples.append((stamp,float(score)))
            elif score>samples[-1][1]:
                samples[-1]=(samples[-1][0],float(score))
            if len(samples)>=2 and max(v for _,v in samples)>=.82:
                self._assign(s,owner,"repeated_native_active_on_master_seat")
                return s
        if owner in self._roster("ally" if side=="enemy" else "enemy") and owner not in self._roster(side):
            return
        key=(self.camera,s["slot_id"],owner)
        history=self.cast_hints[key]
        if not history or stamp-history[-1]>.08:history.append(stamp)
        ready=active and score is not None and score>=.89
        if ((ready and owner in self._roster(side)) or
            (len(history)>=2 and history[-1]-history[0]>=.12 and (ready or owner in self._roster(side)))):
            self._assign(s,owner,"unique_active_caption_at_hp_track")
        return s

    def _master_caption_seat(self,bars,xy):
        # Depending on the camera, an active title can sit on the model well
        # below its bar. Only a catalog-exclusive master's title is considered
        # here. Its matching HP track must belong to the registered master seat.
        candidates={}
        for side in self.registered_sides:
            seat=self.logical_seats.get(side+":4")
            if not seat or seat.get("declared_life")=="defeated":continue
            ax,ay=seat["bar_xy"]
            for x,y,w in bars[side]:
                if w<14 or abs(x-ax)>23 or abs(y-ay)>14:continue
                if abs(x+34-xy[0])>26 or not 8<=xy[1]-y<=74:continue
                if self._nearest(side,(x+34,y+37)) is seat:
                    candidates[side]=(side,x,y,seat)
        return next(iter(candidates.values())) if len(candidates)==1 else None

    def _caption_seat(self,bars,xy):
        ranked=sorted((dist((x+34,y+21),xy),side,x,y) for side,points in bars.items() for x,y,w in points)
        if not ranked or ranked[0][0]>25:return None
        best,side,x,y=ranked[0]
        seat=self._nearest(side,(x+34,y+37))
        if seat is None:return None
        for difference,other,xx,yy in ranked[1:]:
            if difference-best>=6:break
            # Two separated fill colours from one HP/shield capsule can produce
            # two components. They are not competing units if the seat agrees.
            if other!=side or abs(y-yy)>8 or abs(x-xx)>30 or self._nearest(other,(xx+34,yy+37)) is not seat:
                return None
        return side,x,y,seat

    def bind_choice(self, owner, title_xy, time_s, clicked_target, frame, actor_before=None, pre_frame=None):
        """Only the local action label, never the target/status symbol, can name the caster."""
        if isinstance(actor_before,dict):
            actor_before=actor_before.get("unit")
        if not owner or not title_xy or frame is None or self.phase!="battle" or (actor_before and actor_before!=owner):
            return
        bars=self._bars(frame)
        native_view=self._camera_evidence(bars,frame)
        if native_view and native_view!=self.camera:return
        local=self._caption_seat(bars,title_xy)
        if local is None:return
        side,x,y,seat=local
        if side!="ally" or seat["status"]!="visible":
            return
        # The stationary recipient can also display a banner. Only a separate
        # clicked seat, or an independent visual actor, distinguishes a cast.
        distinct=bool(clicked_target and clicked_target.get("xy") and
                      dist(clicked_target["xy"],(x+34,y+37))>48)
        if distinct or actor_before==owner or (not clicked_target and owner in self._roster(side)):
            reason="manual_ocr_distinct_recipient" if distinct else "manual_ocr_at_roster_seat"
            self._assign(seat,owner,reason)

    _bars = staticmethod(track_bands)
    def _camera_evidence(self,bars,frame=None,*,remember=False):
        vote=self._camera_from_model(bars)
        # Label a background landmark only once both near and far formations
        # have been observed. A distant row of depleted bars can otherwise
        # label the normal arena as a reverse view for the rest of the match.
        if any(model is None for model in self.floor_registration.stable.values()):
            if remember:
                self.camera_landmarks.decision={"geometry_vote":vote,"landmark_vote":None,
                                                "reason":"paired_floor_calibration_pending"}
            return vote
        return self.camera_landmarks.assess(frame,vote,bars,self.clock,remember=remember,
                                           reverse_cap=self.floor_registration.corroborates_reverse(bars))

    def _camera_from_model(self,bars):
        calibrated=self.floor_registration.camera_from_caps(bars)
        if calibrated:
            return calibrated
        direct=near_view(bars)
        if not self.pose_bank[True] or not self.pose_bank[False]:
            return direct
        centres={near:np.median(list(history),axis=0) for near,history in self.pose_bank.items()}
        scores={}
        for view in ("ally_near","enemy_near"):
            total=0.
            for side,records in bars.items():
                if not records:continue
                near=view==side+"_near"
                model=centres[near]
                seats=projection(model,near)
                points=np.asarray(records,dtype=float)
                delta=(points[:,None,:2]-seats[None,:,:])/np.array([37.,47.])
                proximity=np.exp(-.5*np.sum(delta*delta,axis=2))
                support=proximity*np.minimum(1.,points[:,2,None]/40)
                total+=float(np.max(support,axis=0).sum())
            scores[view]=total+(.55 if view==direct else 0.)
        strongest=max(scores,key=scores.get)
        gap=2*scores[strongest]-sum(scores.values())
        return strongest if scores[strongest]>=1.45 and gap>=.95 else direct

    def bind_appearance(self,side,slot_id,name,score,margin):
        """Accept only independent repeated appearance evidence within the current draft."""
        if name not in self._roster(side) or margin<=0:
            return False
        seat=next((s for s in self.slots if s["slot_id"]==slot_id and s["side"]==side
                   and s["status"]=="visible"),None)
        if not seat or seat.get("declared_life")=="defeated":return False
        if seat.get("unit"):
            # A changed body appearance cannot replace an established occupant or its provenance.
            return seat["unit"]==name
        history=self.appearances[(seat["logical_id"],seat["generation"],name)]
        if not history or self.clock-history[-1]>.40:
            history.append(self.clock)
        if len(history)>=2:
            self._assign(seat,name,"repeated_draft_appearance")
        return seat["unit"]==name

    def _recognize_seat(self, slot, frame):
        # An enemy HP track's left portrait is the player's customized avatar.
        # Use the battle model below the bar for seat identity.
        bx,by=slot["bar_xy"]
        if self.draft_shapes:
            name=self._shape_name(frame[by+22:min(478,by+116),max(0,bx-20):bx+87],slot["side"])
            self._assign(slot,name,"draft_to_battle_geometry")

    def _seat_updates(self, frame, time_s, bars=None):
        if bars is None:
            bars=self._bars(frame)
        self.current_bands=bars
        vote=self._camera_evidence(bars,frame,remember=True)
        if vote:
            self.camera=vote
        if self.camera is None:
            return
        self.slots=[]
        visual=time_s-self.last_visual>=2.
        if visual:self.last_visual=time_s
        for side in SIDES:
            near=self.camera==(side+"_near")
            key=self.camera,side
            other=bars["enemy" if side=="ally" else "ally"]
            robust=[y for x,y,w in other if w>=27]
            other_history=self.pose_bank[not near]
            other_y=float(np.median(robust)) if len(robust)>=2 else (
                float(np.median([p[2] for p in other_history])) if other_history else None)
            previous=self.projections.get(key)
            if previous is None and self.pose_bank[near]:
                previous=tuple(np.median(list(self.pose_bank[near]),axis=0))
            fixed=self.floor_registration.calibrated(side,self.camera,bars[side],time_s)
            model,paired,quality=fixed or fit_formation(bars[side],near,other_y,previous)
            if model is None:continue
            if fixed is None and len(self.pose_bank[near])>=4:
                reference=np.median(list(self.pose_bank[near]),axis=0)
                deviation=abs(model[0]-reference[0])
                if deviation>1.5*reference[1] and (len(paired)<5 or sum(bars[side][j][2]>=24 for j in paired.values())<4):
                    model=tuple(reference)
                    estimated=projection(model,near)
                    ranked=sorted((dist((x,y),pt),i,j) for j,(x,y,w) in enumerate(bars[side])
                                  for i,pt in enumerate(estimated))
                    paired={}
                    for distance,i,j in ranked:
                        if distance>max(22.,reference[1]*.26):break
                        if i not in paired and j not in paired.values():paired[i]=j
            self.projections[key]=model
            if len(paired)>=3 and sum(bars[side][j][2]>=24 for j in paired.values())>=2:
                self.registered_sides.add(side)
            if near_view(bars)==self.camera and len(paired)>=4 and sum(bars[side][j][2]>=24 for j in paired.values())>=3:
                self.pose_bank[near].append(model)
            estimated=projection(model,near)
            for i,(bx,by) in enumerate(estimated):
                uid=f"{side}:{i+1}"
                s=self.logical_seats.get(uid)
                if not s:
                    s={"slot_id":f"{side}-{i+1}","logical_id":uid,"side":side,"unit":None,
                       "name_source":None,"kind":"unknown","first_seen_s":round(time_s,3),
                       "last_seen_s":None,"extra":False,"generation":1}
                    self.logical_seats[uid]=s
                self._apply_locked(s)
                hit=i in paired
                if hit:
                    bx,by,_=bars[side][paired[i]]
                    s["last_seen_s"]=round(time_s,3)
                x,y=int(round(bx)),int(round(by))
                s.update(bar_xy=[x,y],xy=[x+34,y+37],camera_view=self.camera,status="visible" if hit else "unseen",
                         hp_anchor_observed=hit,projection_quality=round(quality,2),_anchor=[x,y])
                self.slots.append(s)
                if visual and hit and not s["unit"]:self._recognize_seat(s,frame)
        self._infer_last_seat()

    def _infer_last_seat(self):
        for side in SIDES:
            seats=[s for s in self.slots if s["side"]==side and not s.get("extra")]
            roster=self._roster(side)
            masters=[n for n in roster if self.roles.get(n)=="onmyoji"]
            master=next((s for s in seats if s["logical_id"]==f"{side}:4"),None)
            if master and len(masters)==1 and masters[0] in self.confirmed[side]:
                self._assign(master,masters[0],"roster_master_rear_centre")
            if len(seats)!=6 or len(roster)!=6:continue
            named=Counter(s["unit"] for s in seats if s["unit"])
            left=Counter(roster)-named
            vacant=[s for s in seats if not s["unit"]]
            if sum(left.values())==len(vacant)==1 and all(n in self.confirmed[side] for n in roster):
                self._assign(vacant[0],next(iter(left)),"confirmed_roster_last_seat")

    def confirm_roster(self,side,names,reason="confirmed_draft_cards"):
        """Only for finalized draft cards. Caller may supply partial confirmed lists."""
        if side not in SIDES:return
        for name in names:
            if name in self.roles:self._confirm(side,name,reason)

    def observe_occupant(self,side,slot_id,state,name=None):
        """Apply an explicit defeat, revive or replacement cue to a logical floor seat."""
        seat=next((s for s in self.logical_seats.values() if s["side"]==side and s["slot_id"]==slot_id),None)
        if seat is None or state not in ("defeated","revived","summoned","replaced"):return False
        if state=="defeated":
            seat["declared_life"]="defeated"
        elif state=="revived":
            seat["declared_life"]="alive"
        else:
            if not name:return False
            seat["generation"]+=1
            seat["unit"],seat["kind"],seat["name_source"]=name,"summon" if state=="summoned" else "replacement","explicit_occupant_change"
            seat["declared_life"]="alive"
        return True

    def _nearest(self, side, xy, title=False):
        ranked = []
        for s in self.slots:
            if (side and s["side"]!=side) or s.get("declared_life")=="defeated":
                continue
            x,y=s["bar_xy"]
            # A ring is centred on the model. Skin height and partial fill
            # change its offset below the bar without changing the floor seat.
            d=(dist((x+34,y+21), xy) if title else
               np.hypot(x+34-xy[0],max(0.,abs(y+40-xy[1])-12.)))
            if d<=(23 if title else 32):
                ranked.append((d,s))
        ranked.sort(key=lambda p:p[0])
        if ranked and (len(ranked)==1 or ranked[1][0]-ranked[0][0]>=7):
            return ranked[0][1]
        return None

    def bind_cast(self, owner, title_xy, time_s):
        if not owner or title_xy is None:
            return
        seat=self._nearest(None,title_xy,title=True)
        if seat is None:
            return
        side=seat["side"]
        key=(seat["slot_id"],owner)
        history=self.cast_hints[key]
        if not history or time_s-history[-1]>1.8:
            history.append(time_s)
        # A plaque can be drawn over its recipient. Bind only if the draft or
        # opening already identified that unit on this side and two turns agree.
        if len(history)>=2 and owner in self._roster(side):
            self._assign(seat,owner,"roster_and_repeated_local_cast")

    def register_rings(self,rings,frame=None):
        """Associate simultaneous selectable rings jointly, without changing floor identities."""
        mapped={}
        if frame is not None:
            observed=self._camera_evidence(self._bars(frame),frame)
            if observed and self.camera and observed!=self.camera:return mapped
        for side in SIDES:
            if side not in self.registered_sides:continue
            xy=[]
            for ring in rings:
                value=ring.get("xy")
                if ring.get("side")!=side or value is None:continue
                pt=tuple(map(int,value))
                if all(dist(pt,old)>12 for old in xy):xy.append(pt)
            if not 3<=len(xy)<=6:continue
            seats=[self.logical_seats.get(f"{side}:{i}") for i in range(1,7)]
            if any(s is None for s in seats):continue
            # Strong, already aligned HP observations keep the cloud from
            # being shifted to an adjacent lane in a sparse formation.
            anchors={}
            for j,pt in enumerate(xy):
                seat=self._nearest(side,pt)
                if seat and seat["hp_anchor_observed"]:
                    anchors[j]=int(seat["logical_id"].split(":")[1])-1
            if len(xy)<4 and not anchors:continue
            current=np.array([s["xy"] for s in seats],float)
            span=np.ptp(current[:,0])/4
            points=np.asarray(xy,dtype=float)
            if span<20 or np.ptp(points[:,0])<1.6*span:continue
            choices=np.array([p for p in permutations(range(6),len(xy))
                              if all(p[j]==i for j,i in anchors.items())
                              and all(seats[i].get("declared_life")!="defeated" for i in p)],int)
            if len(choices)==0:continue
            # Small zoom, vertical shear and translation are shared by all
            # units. Do not allow a reflected or unconstrained affine fit.
            hypotheses=current[choices]
            centres=hypotheses.mean(axis=1,keepdims=True)
            rel=hypotheses-centres
            target=points-points.mean(axis=0)
            variance=np.maximum(1.,np.sum(rel*rel,axis=1))
            scales=np.clip(np.sum(rel*target,axis=1)/variance,[.76,.72],[1.29,1.35])
            estimate=rel*scales[:,None,:]
            slope=np.clip(np.sum(rel[:,:,0]*(target[:,1]-estimate[:,:,1]),axis=1)/variance[:,0],-.20,.20)
            estimate[:,:,1]+=slope[:,None]*rel[:,:,0]
            residual=np.linalg.norm(estimate-target,axis=2)
            offset=np.linalg.norm(centres[:,0]-points.mean(axis=0),axis=1)
            score=(np.sqrt(np.mean(residual**2,axis=1))+.2*residual.max(axis=1)
                   +.15*offset+.12*span*np.sum(abs(scales-1),axis=1))
            plausible=(offset<max(36.,.88*span))&(residual.max(axis=1)<max(17.,.33*span))
            score[~plausible]=np.inf
            best=int(np.argmin(score))
            if not np.isfinite(score[best]):continue
            for j,i in enumerate(choices[best]):
                other=score[choices[:,j]!=i]
                margin=float(np.min(other)-score[best]) if len(other) else float("inf")
                if margin<max(5.,.075*span):continue
                seat=seats[i]
                mapped[(*xy[j],side)]={**self._public(seat),"ring_xy":list(xy[j]),
                    "position_evidence":"joint_selectable_ring_registration",
                    "joint_ring_count":len(xy),"ring_fit_error_px":round(float(residual[best,j]),1)}
        return mapped

    def locate(self, side, xy,frame=None):
        if xy is None:
            return None
        s=self._nearest(side,xy)
        if s is not None:
            return {**self._public(s),"position_evidence":"observed_track" if s["hp_anchor_observed"] else "current_projection"}
        if side not in SIDES or not self.camera:return None
        near=self.camera==side+"_near"
        history=self.pose_bank[near]
        if len(history)<4:return None
        typical=np.median(list(history),axis=0)
        normal=projection(typical,near)
        bars=(self._bars(frame) if frame is not None else self.current_bands)[side]
        # When just one severely depleted flank survives, its bar cannot fit a
        # camera transform. The ring can still corroborate that individual bar.
        anchored=[]
        for x,y,w in bars:
            gap=xy[1]-y
            if 13<=gap<=90 and abs(x+34-xy[0])<=24:
                anchored.append((np.hypot(x+34-xy[0],max(0.,abs(gap-47)-22)),x,y))
        anchored.sort()
        if anchored and (len(anchored)==1 or anchored[1][0]-anchored[0][0]>9):
            _,x,y=anchored[0]
            costs=np.linalg.norm(normal-np.array((x,y)),axis=1)
            first,second=np.argsort(costs)[:2]
            if costs[first]<.75*typical[1] and costs[first]<.68*costs[second]:
                seat=self.logical_seats.get(f"{side}:{first+1}")
                if seat and seat.get("declared_life")!="defeated":
                    return {**self._public(seat),"xy":[x+34,y+40],"bar_xy":[x,y],
                            "position_evidence":"ring_track_registered_to_reference",
                            "hp_anchor_observed":True,"life_state":"visible_with_hp"}
        ranked=sorted((np.hypot(x+34-xy[0],max(0.,abs(y+40-xy[1])-12)),i,x,y)
                      for i,(x,y) in enumerate(normal))
        distance,i,x,y=ranked[0]
        seat=self.logical_seats.get(f"{side}:{i+1}")
        if not seat or seat.get("declared_life")=="defeated" or distance>32 or ranked[1][0]-distance<10:
            return None
        return {**self._public(seat),"xy":[round(x+34),round(y+40)],"bar_xy":[round(x),round(y)],
               "position_evidence":"registered_reference_projection","hp_anchor_observed":False,
               "life_state":"unknown"}

    def label_order(self, frame, positions):
        for p in positions:
            xy=(p["x"],p["y"])
            side=ring_side(frame,xy)
            allowed=self._roster(side) if side else []
            identified=self.icons.read(patch(frame,xy,11),allowed) if allowed else None
            name=identified["unit"] if identified and identified["unit"] in allowed else None
            seats=[s["slot_id"] for s in self.slots if name and s["unit"]==name and s["side"]==side and s["status"]=="visible"]
            p.update(side=side, unit=name, slot_id=seats[0] if len(seats)==1 else None)

    def remember_menu(self, seat, face, frame):
        self.remember_actor(seat[1], frame)
        if face and face.get("vector") is not None and not face.get("action_class"):
            self.menu_refs[seat] = face["vector"].copy()

    def menu_actor(self, face, seats):
        if not face or face.get("vector") is None or face.get("action_class"):
            return None
        ranked = sorted(((float(face["vector"] @ ref), seat) for seat,ref in self.menu_refs.items()
                         if seats.get(seat[0])==seat[1]), reverse=True)
        if ranked and ranked[0][0]>=.90 and (len(ranked)==1 or ranked[0][0]-ranked[1][0]>=.08):
            return ranked[0][1]
        return None

    def remember_actor(self, name, frame):
        """Seed per-match rail/cut-in descriptors from an independently named player action."""
        if not name or self.phase!="battle":
            return
        face,_=rail_face(frame)
        rail=signature(face) if face is not None else None
        stand=signature(frame[98:235,682:795])
        if stand is not None:
            bank=self.actor_refs[name]
            bank.append((rail,stand))
            del bank[:-4]
            self._confirm("ally",name,"independently_named_player_cast")

    def actor(self, frame):
        evidence={}
        allowed=self._roster("ally")
        face,kind=rail_face(frame)
        if face is not None:
            result=self.icons.read(face,allowed)
            if result:
                evidence["catalog_rail"]={**result,"rail":kind}
        shape=self._shape_name(frame[85:310,650:806],"ally")
        if shape:
            evidence["draft_to_cut_in"]={"unit":shape}
        current_face=signature(face) if face is not None else None
        stand=signature(frame[98:235,682:795])
        scores=[]
        if current_face is not None and stand is not None:
            for name,bank in self.actor_refs.items():
                for old_face,old_stand in bank:
                    if old_face is None:
                        continue
                    a=float(old_face@current_face)
                    b=float(old_stand@stand)
                    if a>=.83 and b>=.83:
                        scores.append((min(a,b),name))
        scores.sort(reverse=True)
        if scores and all(n==scores[0][1] or s<scores[0][0]-.06 for s,n in scores):
            evidence["match_rail_and_cut_in"]={"unit":scores[0][1],"score":round(scores[0][0],3)}
        names={v["unit"] for v in evidence.values()}
        name=next(iter(names)) if len(names)==1 else None
        if name and list(evidence)==["catalog_rail"] and kind=="bottom" and name not in allowed:
            name=None
        return {"unit":name,"side":"ally" if name else None,"evidence":evidence}

    @staticmethod
    def _public(slot):
        return {**{k:v for k,v in slot.items() if not k.startswith("_")},
                "life_state":slot.get("declared_life") or ("visible_with_hp" if slot["status"]=="visible" else "unknown"),
                "summon_state":"confirmed" if slot["kind"]=="summon" else "unconfirmed"}

    def snapshot(self):
        roster={s:self._roster(s) for s in SIDES}
        provenance={s:{n:self.confirmed[s].get(n,"draft_preview") for n in roster[s]} for s in SIDES}
        return {"match_id":self.match_id,"phase":self.phase,"camera_view":self.camera,
                "camera_evidence":dict(self.camera_landmarks.decision),
                "roster":roster,"roster_evidence":provenance,
                "registered_sides":sorted(self.registered_sides),
                "locked_picks":{side:dict(self.locked_picks[side]) for side in SIDES},
                "identity_conflicts":list(self.identity_conflicts),
                "declared_life":{s["slot_id"]:s["declared_life"] for s in self.logical_seats.values() if s.get("declared_life")},
                "slots":[self._public(s) for s in self.slots]}
