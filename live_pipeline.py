"""Causal adapter for the existing offline vision readers; no input or review queue."""
from collections import OrderedDict, deque
import hashlib
from pathlib import Path
import sqlite3

import cv2 as cv
import numpy as np

import arena_motion
from live_manual import player_menu, themed_countdown
from live_life import SeatLife, TEMPORARY_CUES
from arena_seats import track_bands
from attention_clock import RailClock, rail_sample, side_of
from attention_readouts import LocalReads, Seats
from battle_hud import orb_counter
from draft_card_rows import card_row
from cast_lifecycle import exit_dialog, HudReader, manual_edges, observed_lifecycle, rigid_bar_shift
from decision_catalog import DecisionCatalog
from decision_draft_rounds import DraftRounds
from decision_viewport import rim_view
from equipment_icons import EquipmentArt, beam_seat, circular_badge, equipment_bands, equipment_result, inner_vector
from match_tracker import IconIndex, MatchTracker
from live_match_state import ClearedScreen, DraftRollback, MatchPresence
from rail_equipment import EquipmentHistory, OverlayMap
from replay_viewport import FULL, _estimate, _scales, normalized, source_canvas, source_canvas_rect
from replay_vision import legacy_scene

ROOT = Path(__file__).resolve().parent


class Viewport:
    def __init__(self, rect=None):
        self.manual = rect
        self.rect = rect or FULL
        self.candidate = None
        self.last_check = -10
        self.models = _scales() if all((ROOT/"data"/name).is_file() for name in ("replay-ui.npz","viewport-anchors.npz")) else []
        self.size = None

    def frame(self, image, seconds):
        if self.size != image.shape[:2]:
            self.size = image.shape[:2]
            self.rect, self.candidate = self.manual or FULL,None
            self.last_check = -10
        canvas = source_canvas(image)
        if not self.manual and seconds-self.last_check>=1:
            self.last_check = seconds
            bounds = source_canvas_rect(image.shape[1::-1])
            hit = _estimate(cv.cvtColor(canvas,cv.COLOR_BGR2GRAY),self.models,bounds)
            value = tuple(map(round,hit[1])) if hit else rim_view(canvas)
            if value:
                x,y,w,h=value
                value=(max(0,x),max(0,y),min(852,x+w)-max(0,x),min(480,y+h)-max(0,y))
                if self.candidate and max(abs(a-b) for a,b in zip(value,self.candidate))<=4:
                    self.rect = value
                self.candidate = value
        return normalized(canvas,self.rect)


def no_text(crops):
    return [("",0.) for _ in crops],0.


class CachedText:
    """Identical HUD crops share an OCR result, including within the same batch."""
    def __init__(self,recognize):
        self.recognize=recognize
        self.cache=OrderedDict()

    def __call__(self,crops):
        keys=[(im.shape,hashlib.blake2s(im.tobytes(),digest_size=12).digest()) for im in crops]
        missing={key:im for key,im in zip(keys,crops) if key not in self.cache}
        if missing:
            values,_=self.recognize(list(missing.values()))
            self.cache.update(zip(missing,values))
        out=[self.cache[key] for key in keys]
        for key in keys:
            self.cache.move_to_end(key)
        while len(self.cache)>320:
            self.cache.popitem(last=False)
        return out,0.


def active_banner(row,active,n):
    """Restore names lost to OCR punctuation folding and retain unique ownership."""
    names={i[0] for i in active if i[0]}
    owners={i[1] for i in active if i[1]}
    return dict(row,name=next(iter(names)) if len(names)==1 else row["name"],
                title_owner=next(iter(owners)) if len(owners)==1 else None,
                frames=[n],ocr_score=row["score"],active_title=bool(active))


class LiveTurns:
    """Only an accepted rail boundary reopens the single active action record."""
    def __init__(self, hz):
        self.hz = hz
        self.clock = RailClock(hz,stable_seconds=.38)
        self.turn = 0
        self.published = 0
        self.events = deque(maxlen=12)
        self.anchor = None
        self.active = None
        self.phase = "waiting_rail"
        self.actor = self.side = self.release = self.skill = None
        self.buffer = deque(maxlen=max(12,35*hz))
        self.last_edge = -1
        self.manual_lock = False
        self.player_actor = None
        self.provisional = False
        self.last_panel = None

    def remember_panel(self, frame, row):
        if row.get("panel"):
            self.last_panel = None
            if ((row.get("panel_owner") or row.get("release_owner")) and row.get("side")=="ally" and row.get("actor")
                    and not row.get("auto") and not row.get("nonstandard")):
                disabled = set(row.get("disabled_buttons",()))
                skills = {name for name,path in row.get("skill_paths",{}).items()
                          if str(path).isdigit() and int(path) not in disabled}
                self.last_panel = frame,row["actor"],skills

    def release_rows(self, rows):
        """Bridge one indecisive HUD sample between two explicit closures.

        Never create the first falling edge or bridge a missing video frame.
        The general manual_edges detector still rejects dialogs and auto play.
        """
        if (not self.last_panel or not self.manual_lock or len(rows)<6
                or self.last_panel[0]!=rows[-1]["frame"]-3 or self.hz<4):
            return rows
        window=rows[-6:]
        if (any(b["frame"]!=a["frame"]+1 for a,b in zip(window,window[1:]))
                or not all(player_menu(a) for a in window[:3])
                or not any(a.get("countdown") in range(1,21) for a in window[:3])
                or [a.get("panel") for a in window[3:]]!=[False,None,False]
                or any(a.get("countdown") or a.get("auto_cards") or a.get("controlled_enemy")
                       or a.get("exit_dialog") or a.get("toggle") in ("auto","自动") for a in window[3:])):
            return rows
        return [*rows[:-2],dict(rows[-2],panel=False),rows[-1]]

    def resolve_banner(self, title, frame):
        # A cropped 通灵·疾风 is also the *exact* name of another unit's
        # attack. Require an independently verified menu, side and time.
        if (title["name"]=="疾风" and title.get("side")=="ally" and self.last_panel
                and 0<frame-self.last_panel[0]<=1+self.hz
                and self.last_panel[1]=="神乐" and "通灵·疾风" in self.last_panel[2]):
            return dict(title,name="通灵·疾风",title_owner="神乐",partial_title=True)
        return title

    def confirm_titles(self,titles):
        if not self.events or self.release is None or self.events[-1]["turn"]!=self.turn:
            return
        event=self.events[-1]
        if self.actor and not event.get("actor"):
            event["actor"]=self.actor
        if self.side and not event.get("side"):
            event["side"]=self.side
        if event.get("confirmed"):
            return
        nearby=[r for r in titles if r["kind"]=="skill" and r.get("active_title")
                and abs(r["frames"][0]-self.release)<=self.hz and
                (r.get("side") and r["side"]==event.get("side") or
                 not r.get("side") and event.get("side") and event.get("actor")
                 and r.get("title_owner")==event["actor"] and r.get("ocr_score",0)>=.96)]
        from coach_client_index import compatible_title
        nearby = [r for r in nearby if compatible_title(event.get("actor"),r["name"],r.get("title_owner"))]
        verified=[r for r in nearby if not r.get("partial_title") and (
                  r.get("status")=="high-confidence" or
                  r.get("localized_to_bar") and r.get("ocr_score",0)>=.90 or
                  r.get("title_owner") and r.get("title_owner")==event.get("actor")
                  and r.get("ocr_score",0)>=.96)]
        supported = verified or nearby
        names={r["name"] for r in supported}
        if len(names)!=1:
            return
        owners={r["title_owner"] for r in supported if r.get("title_owner") and verified}
        if owners and event.get("actor") and owners!={event["actor"]}:
            return
        if len(owners)==1 and not event.get("actor"):
            event["actor"]=next(iter(owners))
        title = next(iter(names))
        self.skill=event["skill"]=title
        event["confirmed"]=bool(verified)
        # The caption can become legible after the rail changes. Merge only
        # the same named spell, not a new input, passive or another holder.
        if len(self.events)>1 and verified and event.get("basis")=="localized_title":
            prev = self.events[-2]
            if (prev.get("basis") in ("countdown_and_panel_closed","manual_panel_closed")
                    and prev.get("skill")==title and prev.get("side")==event.get("side")=="ally"
                    and prev.get("actor") and prev["actor"]==event.get("actor")
                    and 0<event["frame"]-prev["frame"]<=1.5*self.hz
                    and not any(h.get("panel") for h,_,_ in self.buffer if h["frame"]>=prev["frame"])):
                prev.update(confirmed=True,evidence="delayed_same_banner")
                self.events.pop()
                self.published -= 1

    def step(self, n, face, points, hud, sample, reads, match_id):
        self.buffer.append((hud,sample,reads))
        self.clock.track(points,n)
        self.clock.step(n,face,match_id)
        turn = self.clock.active
        valid_menu = player_menu(hud)
        previous = self.buffer[-2][0] if len(self.buffer) > 1 else {}
        manual = valid_menu and (hud.get("countdown") in range(1, 21) or
                 player_menu(previous) and 0 < n-previous["frame"] <= max(1, self.hz*.7)
                 and (hud.get("toggle") in ("手动", "manual") or hud.get("button_row")))
        if len(self.clock.turns)>2:
            del self.clock.turns[:-2]
        # The second closed frame can arrive after the rail has already advanced.
        # Attribute the edge to the holder that owned the last open panel.
        if self.active and self.phase!="system" and self.release is None:
            recent=[r for r,_,_ in self.buffer if r["frame"]>=max(n-8,self.active["start_frame"])]
            for edge,last_open,basis in manual_edges(self.release_rows(recent),self.hz):
                if edge<=self.last_edge or (turn is not None and turn is not self.active and last_open>=turn["start_frame"]):
                    continue
                if not self.manual_lock and (self.clock.last_seen is None or edge-self.active["last_frame"]>self.hz*.85):
                    continue
                self.publish(edge,basis)
        # A banner can outlive the large portrait or arrive during the switch.
        if self.release is not None and n-self.release<=self.hz:
            self.confirm_titles(r for h,_,batch in reversed(self.buffer)
                                if self.release-self.hz<=h["frame"]<=n for r in batch)
        if not turn or not face or not self.clock.same(turn["anchor"],face):
            if manual:
                if not self.manual_lock or self.release is not None:
                    self.turn += 1
                    self.active = {"start_frame":n,"last_frame":n}
                    self.provisional = True
                    self.actor = self.player_actor = self.release = self.skill = None
                self.manual_lock = True
                self.active["last_frame"] = n
                self.side, self.phase = "ally", "waiting"
            return False
        new = False
        if turn is not self.active:
            same = ((self.provisional and self.manual_lock and self.release is None and valid_menu) or
                    self.anchor is not None and turn["boundary"]=="reacquired_same_face" and
                    self.clock.same(self.anchor,turn["anchor"]))
            self.provisional = False
            self.active = turn
            if not same:
                new = True
                self.turn += 1
                self.phase = "pre_turn"
                self.manual_lock = False
                self.actor = self.player_actor = self.side = self.release = self.skill = None
            self.anchor = turn["anchor"]
        side = side_of(turn)
        votes = turn["names"].most_common(2)
        if self.player_actor:
            self.actor = self.player_actor
        elif votes and votes[0][1]>=2 and (len(votes)==1 or votes[0][1]>votes[1][1]):
            self.actor=votes[0][0]
        self.manual_lock |= bool(manual)
        self.side = "ally" if self.manual_lock else side or self.side
        if face.get("action_class") and not self.manual_lock:
            self.phase = "system"
            self.actor = "裁决鬼王"
            return new
        if self.phase=="post_turn":
            return new
        rows, samples, batches = zip(*(row for row in self.buffer if row[0]["frame"]>=turn["start_frame"]))
        titles = [item for batch in batches for item in batch]
        edge=next((f for f,_,_ in manual_edges(rows,self.hz) if f>self.last_edge or f==self.release),None)
        life = observed_lifecycle(rows,samples,titles,self.side,edge,self.hz,1,
                                  bounds=(turn["start_frame"],n+1))
        if hud.get("exit_dialog"):
            self.phase="exit_dialog"
            return new
        if self.release is None:
            if life["release_frame"] is None or hud.get("countdown") and hud.get("panel") is True:
                if not new or hud.get("countdown"):
                    self.phase="waiting"
                return new
            if life["release_frame"]<=self.last_edge:
                return new
            self.publish(life["release_frame"],life["release_basis"])
        self.confirm_titles(titles)
        if self.events and self.events[-1]["turn"]==self.turn:
            event=self.events[-1]
            beams=[s["target_beam"] for s in samples if self.release<=s["frame"]<=self.release+max(1,self.hz)
                   and (s.get("target_beam") or {}).get("registered")
                   and (s.get("scene_motion") or {}).get("kind") not in ("camera_pan","field_motion")]
            identities={(b["side"],b["slot_id"],b["unit"]) for b in beams}
            if len(identities)==1 and len(beams)>=2:
                side,slot,name=identities.pop()
                event["target"]=dict(side=side,slot_id=slot,unit=name)
        settled=life.get("settlement_frame")
        if settled is not None and settled>self.release:
            self.phase="post_turn"
        return new


    def publish(self,frame,basis):
        self.release=self.last_edge=frame
        self.phase="cast_animation"
        self.published+=1
        actor = self.actor
        if (not actor and self.side=="ally" and basis in ("countdown_and_panel_closed","manual_panel_closed")
                and self.last_panel and 0<frame-self.last_panel[0]<=3):
            actor = self.last_panel[1]
        self.events.append(dict(turn=self.turn,frame=frame,side=self.side,actor=actor,basis=basis,skill=None,confirmed=False))


class LiveEquipment:
    def __init__(self, art, hz):
        self.art, self.hz = art, hz
        self.history=EquipmentHistory()
        self.grays=deque(maxlen=16)
        self.overlay=OverlayMap([])
        self.next_gray=0
        self.turn=None
        self.reset()

    def reset(self):
        self.packet=[]
        self.icons=[]
        self.box=None

    def observe(self,image,n,turns,face,role,match_id):
        if n>=self.next_gray:
            self.next_gray=n+2*self.hz
            self.grays.append(cv.cvtColor(image,cv.COLOR_BGR2GRAY))
            # Only the small rail strip is needed for the cross-time sticker check.
            self.overlay=OverlayMap([f[:,750:] for f in self.grays])
        if self.turn!=turns.turn:
            self.turn=turns.turn
            self.done=False
            self.reset()
        if (not face or not turns.active or "anchor" not in turns.active or not turns.clock.active or
                not turns.clock.same(turns.active["anchor"],face) or face.get("action_class")):
            self.reset()
            return
        if (self.done or not turns.actor or not turns.side or role!="shikigami" or
                n-turns.active["start_frame"]>2.4*self.hz):
            return
        badge=circular_badge(image,face,equipment_bands(image))
        box=badge.get("box") or badge.get("region")
        kind=badge["status"]
        if not box or box[0]<750 or kind not in {"circle","background"}:
            self.reset()
            return
        x,y,r,b=box
        coverage=self.overlay.coverage((x-750,y,r-750,b))
        if coverage=="obscured" or (kind=="background" and coverage!="clear"):
            self.reset()
            return
        if self.packet and (self.packet[-1]["frame"]!=n-1 or self.packet[-1]["status"]!=kind or
                            max(abs(a-c) for a,c in zip(self.box,box))>5):
            self.reset()
        self.box=box
        vector=None
        if kind=="circle":
            icon=cv.resize(image[y:b,x:r],(24,24),interpolation=cv.INTER_AREA)
            vector=inner_vector(icon)
            if vector is None:
                self.reset()
                return
            if self.icons and float(inner_vector(self.icons[-1]) @ vector)<.78:
                self.reset()
                self.box=box
            self.icons.append(icon)
        self.packet.append(dict(frame=n,status=kind,background_visible=coverage=="clear"))
        if len(self.packet)<(2 if kind=="circle" else 4):
            return
        if self.icons:
            image=np.median(self.icons,axis=0).astype(np.uint8)
            vector=inner_vector(image)
            match=self.art.read(image)
            if match:
                for row in self.packet:
                    row["name"]=match[0]
        eq=equipment_result(self.packet,turns.actor,role,True,1)
        if eq:
            self.history.update((match_id,turns.side,turns.actor),eq,vector)
            self.done=True


class Vision:
    def __init__(self,hz,rect=None,reference_source=None,coach=None,*,ocr_device="auto"):
        self.coach=coach
        self.hz=hz
        self.viewport=Viewport(rect)
        self.notices=[]
        self.templates={}
        for name in ("replay-ui","viewport-anchors","live-ui"):
            path=ROOT/"data"/(name+".npz")
            if path.is_file():
                with np.load(path,allow_pickle=False) as f:
                    self.templates.update(dict(f))
        if "draft" not in self.templates:
            self.notices.append("未装本地界面模板，使用行动条和血条定位")
        self.roster_rec=self.rec=self.ocr=None
        try:
            if coach is not None:
                from coach_ocr import CoachOCR
                reader=CoachOCR(ocr_device)
                reader.verify_digits()
                self.ocr=reader
            else:
                from rapidocr_onnxruntime import RapidOCR
                self.ocr=RapidOCR(intra_op_num_threads=4,inter_op_num_threads=1,rec_batch_num=24)
            self.roster_rec=self.rec=self.ocr.text_rec
        except (ImportError,OSError,ValueError) as exc:
            self.notices.append("文字识别不可用："+str(exc))
        db=ROOT/"data/onmyoji.sqlite"
        self.catalog=self.tracker=self.draft=self.reads=self.icons=None
        dev_inputs=(ROOT/"private/human_annotations.sqlite").is_file() and (ROOT/"data/review-sources.json").is_file()
        source=(reference_source or "live") if dev_inputs else None
        if db.is_file():
            try:
                self.catalog=DecisionCatalog(db,read_only=coach is not None)
                self.tracker=MatchTracker(db=db,catalog=self.catalog)
                self.icons=IconIndex(db,source) if source else self.tracker.icons
                if self.rec:
                    if coach is not None:
                        self.roster_rec=self.ocr.roster_recognizer
                    self.draft=DraftRounds(self.catalog,self.roster_rec)
                    self.reads=LocalReads(db,self.rec,read_only=coach is not None)
            except (sqlite3.Error,OSError,ValueError) as exc:
                self.notices.append("目录不可用："+str(exc))
        else:
            self.notices.append("未初始化公开目录，名称显示待识别")
        self.art=EquipmentArt(source)
        if not self.art.classes:
            self.notices.append("未装御魂图标索引")
        cached=CachedText(self.rec) if self.rec else no_text
        self.hud=HudReader(cached)
        if self.reads:
            self.reads.rec=cached
        self.cleared_screen=None
        self._bind_match(self.tracker.match_id if self.tracker else 1)

    def _bind_match(self, mid, *, keep_settlement=False):
        self.mid=mid
        self.scene="other"
        self.since_battle=None
        self.presence=MatchPresence()
        self.row_only=DraftRollback() if self.draft is None or self.tracker is None else None
        if self.draft and self.draft.match_id!=mid:
            self.draft.reset(mid)
        if self.coach:
            if self.tracker and self.ocr:
                self.tracker.camera_landmarks.ocr=self.ocr
            self.coach.start_match(mid,keep_settlement=keep_settlement)
        self.reset()

    def reset_match(self, *, manual=False, keep_settlement=False):
        if manual and self.presence.stage!="waiting":
            self.cleared_screen=ClearedScreen(self.presence,self.draft.last_count if self.draft else None)
        if self.tracker:
            self.tracker.reset_match()
        self._bind_match(self.tracker.match_id if self.tracker else self.mid+1,
                         keep_settlement=keep_settlement)

    def _waiting(self, stamp, reason=None, settled=None):
        row=dict(scene="other",match_id=self.mid,match_stage="waiting",turn=0,phase="waiting_rail",
                 side=None,actor=None,track=None,countdown=None,panel=None,equipment=None,
                 roster={},picks={},bans={},slots=[],actions=[],published=0,timestamp=round(stamp,3),
                 viewport=list(self.viewport.rect),notices=self.notices)
        if reason:
            row["match_reset"]=reason
        if settled:
            row["result_match_id"],row["settled_result"]=settled
        return row

    def capture_gap(self, stamp, *, black):
        """Advance absence on black loading frames or a frozen, already external scene."""
        if self.cleared_screen:
            hold=self.cleared_screen
            if black or hold.outside:
                if not hold.still_visible(stamp,"other",None,False,None):
                    self.cleared_screen=None
                    if self.coach:
                        self.coach.start_match(self.mid)
            else:
                hold.last_seen=stamp
        if self.presence.stage=="waiting":
            return None
        reason=None
        if black or self.scene not in ("draft","battle") and not self.presence.exit_dialog:
            reason=self.presence.expired(stamp)
        elif self.scene==self.presence.stage:
            self.presence.last_seen=stamp
        if reason:
            self.reset_match(keep_settlement=reason=="battle_exit")
        row=self._waiting(stamp,reason)
        row["match_stage"]=self.presence.stage
        return row

    def reset(self):
        self.turns=LiveTurns(self.hz)
        self.gear=LiveEquipment(self.art,self.hz)
        self.geom=Seats()
        self.life=SeatLife(self.hz)
        self.previous=self.bands=None
        self.last_index=None
        self.toggle_image=None
        self.mode_row={}
        if self.reads:
            self.reads.seen.clear()

    def step(self,image,seconds):
        source=image
        image=self.viewport.frame(image,seconds)
        n=round(seconds*self.hz)
        bands=track_bands(image)
        snap=self.tracker.snapshot() if self.tracker else {}
        roster={name for side in snap.get("roster",{}).values() for name in side}
        face,points=rail_sample(image,self.icons,roster,refine_rim=True)
        scene=legacy_scene(image,self.templates) if all(k in self.templates for k in ("draft","detail","gear","battle_chat","battle_orbs")) else "other"
        if self.coach and self.presence.stage=="battle":
            from coach_field import detail_overlay
            if scene in ("detail","gear") or detail_overlay(image):
                self.previous=self.bands=None
                if hasattr(self.coach,"menu"):
                    self.coach.menu.hold_buttons(image,seconds)
                held=self._waiting(seconds)
                held.update(scene="battle",match_stage="battle",phase="detail",detail=True,
                            turn=self.turns.turn,battle_confirmed=True)
                return held
        if scene=="other":
            both=all(len(bands.get(s,()))>=2 for s in ("enemy","ally"))
            rail=face is not None and len(points)>=4
            if "battle_orbs" in self.templates:
                orbs=orb_counter(cv.cvtColor(image,cv.COLOR_BGR2GRAY),self.templates)
                if rail and both and orbs>=.78:
                    scene="battle"
                elif rail and both and self.since_battle is not None and seconds-self.since_battle<2:
                    scene="battle"
            elif rail and both:
                # Template-free admission requires two independently fitted camps in addition to the rail.
                from arena_seats import fit_formation, near_view
                view=near_view(bands)
                if view and all(len(fit_formation(bands[s],view==s+"_near")[1])>=3 for s in ("ally","enemy")):
                    scene="battle"
            # Late fights can have fewer than three health bars on one side.
            # A numeric counter can sustain an existing match, never open one.
            if (scene=="other" and "battle_orbs" not in self.templates and self.coach
                    and self.presence.stage=="battle" and self.rec and face and len(points)>=2
                    and any(bands.get(side) for side in ("ally","enemy"))):
                from decision_state import hud_balance
                if hud_balance(image,self.hud.recognize):
                    scene="battle"
        count=geometry=None
        seeking_draft=self.presence.stage=="draft" or self.cleared_screen is not None
        if scene=="draft" or scene not in ("battle","lobby","result") and (seeking_draft or scene=="other" and not face):
            geometry=card_row(image)
            if geometry is not None:
                count=geometry["count"]
            elif self.draft and (scene=="draft" or self.presence.stage=="draft"):
                count=self.draft.measure(image,None)
            if count is not None:
                scene="draft"
        # A cut-in can resemble a pick row or a ban prompt for one sample.
        # Do not feed provisional cards to either the roster or the match archive.
        in_battle=self.presence.stage=="battle"
        arena=bool(face and len(points)>=2)
        ban=bool(self.coach and not in_battle
                 and self.coach.scan_ban(self,image,seconds,scene,face))
        if in_battle and not self.presence.admit_draft(seconds,scene=="draft" or ban,arena=arena):
            scene="battle" if arena else "other"
            count=geometry=None
            ban=False
        if self.cleared_screen:
            if self.cleared_screen.still_visible(seconds,scene,count,ban,image):
                return self._waiting(seconds)
            if self.draft:
                for stamp,preview,low_count in self.cleared_screen.rollback.opening[:-1]:
                    self.draft.step(self.tracker,stamp,preview,"draft",count=low_count)
            self.cleared_screen=None
            if self.coach:
                self.coach.start_match(self.mid)
                if ban:
                    self.coach.scan_ban(self,image,seconds,scene,face)
        if ban and scene=="other":
            scene="draft"
        settled=self.coach.settlement(self,image,seconds,scene) if self.coach else None
        if self.presence.stage=="battle" and scene=="draft":
            self.reset_match()
        elif self.row_only and self.row_only.observe(seconds,image,count):
            # Card geometry remains usable when OCR or the public roster is unavailable.
            self.reset_match()
        dialog=self.presence.stage=="battle" and scene=="other" and exit_dialog(image)
        reason=self.presence.observe(seconds,scene,count,ban,dialog=dialog,settled=bool(settled))
        if reason:
            self.reset_match(keep_settlement=reason=="battle_exit" and not settled)
            return self._waiting(seconds,reason,settled)
        if self.presence.stage=="waiting" and settled:
            return self._waiting(seconds,settled=settled)
        if scene=="battle" and (self.scene!="battle" or "battle_orbs" not in self.templates or
                orb_counter(cv.cvtColor(image,cv.COLOR_BGR2GRAY),self.templates)>=.78):
            self.since_battle=seconds
        elif scene=="draft":
            self.since_battle=None
        if self.tracker:
            self.tracker.observe(seconds,image,scene,bands=bands)
            if self.draft and self.presence.stage=="draft":
                previews=self.draft.step(self.tracker,seconds,image,scene,count=count)
                if self.coach and scene=="draft":
                    for camp,name in previews:
                        self.tracker._draft_name({"side":"left" if camp=="ally" else "right","name":name},image)
            snap=self.tracker.snapshot()
        else:
            snap={"match_id":self.mid}
        mid=snap["match_id"]
        if mid!=self.mid:
            self._bind_match(mid)
            self.presence.observe(seconds,scene,count,ban)
        if geometry is not None and self.draft:
            self.draft.row_geometry=geometry
        self.scene=scene
        seats=self.geom.read(image,bands,snap,seconds) if scene=="battle" else []
        hud={"frame":n}
        if scene=="battle":
            toggle=cv.resize(image[419:454,14:76],(32,16),interpolation=cv.INTER_AREA)
            coarse=(self.toggle_image is None or n%self.hz==0 or
                    cv.absdiff(self.toggle_image,toggle).mean()>6)
            self.hud.sample(n,image,seats,coarse,{"buttons":[]} if coarse else None)
            self.hud.flush()
            hud=self.hud.frames.pop(n)
            if coarse:
                self.toggle_image=toggle
                self.mode_row={k:hud[k] for k in ("toggle","auto_cards") if k in hud}
            else:
                hud.update(self.mode_row)
            if player_menu(hud) and self.rec is not None:
                if not hud.get("countdown"):
                    hud["countdown"] = themed_countdown(image, self.hud.recognize)
                if not hud.get("countdown") and not hud.get("toggle"):
                    from decision_panel_fit import measure
                    hud["button_row"] = measure(image, None) is not None
            if self.rec is None:
                # Unobservable timer and automatic UI must not certify a manual edge.
                hud["panel"]=None
        else:
            face,points=None,[]
        reads=[]
        banner_text=()
        life_reads=[]
        drops=self.coach.hp_drops(seats if scene=="battle" else (),seconds) if self.coach else {}
        numbers=[]
        procs=[]
        if self.reads and scene=="battle" and not (hud.get("countdown") and hud.get("panel")):
            self.reads.sample(n,image,seats,False,self.hz)
            # A localized skill banner, beam and measured HP give independent impact evidence.
            # Floating text is costly in team-wide animations; registered HP is read every tick.
            # Only OCR an isolated floating number on a seat whose registered HP fell.
            opening=self.coach and not getattr(getattr(self.coach,"opening",None),"closed",True)
            if opening:
                # Impact text can lag the drop. Limit the extra OCR to a
                # single localized box within a fraction of a second.
                for key in drops:
                    self.coach.opening.recent[key]=seconds
            damage_crops=[p for p in self.reads.pending if p[1]["channel"]=="floating"
                          and p[1].get("localized_to_bar") and (p[1].get("slot_id") in drops or
                               (opening and 0<=seconds-self.coach.opening.recent.get(p[1].get("slot_id"),-10)<.51))]
            self.reads.pending=[p for p in self.reads.pending if p[1]["channel"]=="banner"]
            if len(damage_crops)==1:
                self.reads.pending.extend(damage_crops)
            self.reads.flush()
            banner_text=getattr(self.reads,"banner_text",())
            for row in self.reads.observations:
                kind=row["kind"]
                if row["channel"]=="floating":
                    if kind=="number":
                        numbers.append(row)
                    continue
                if kind=="soul_proc":
                    procs.append(row)
                    continue
                if row["name"] in TEMPORARY_CUES and row.get("score",0)>=.90:
                    life_reads.append(row)
                items=self.reads.words.get(row["name"],())
                active=[i for i in items if i[2] not in {"被动","御魂","幻境触发","印记"}]
                if kind=="skill" and (row["channel"]!="banner" or not active):
                    continue
                title=self.turns.resolve_banner(active_banner(row,active,n),n)
                reads.append(title)
                if title.get("partial_title"):
                    continue
                owners={i[1] for i in active if i[1]}
                if kind=="skill" and len(owners)==1 and row["localized_to_bar"]:
                    x,y,r,b=row["box"]
                    self.tracker.observe_caption(owners.pop(),((x+r)/2,(y+b)/2),seconds,image,
                                                 kind=active[0][2],score=row["score"])
            self.reads.observations.clear()
            self.reads.scans.clear()
        continuous=self.previous is not None and self.last_index is not None and n-self.last_index<=max(1,self.hz*.7)
        motion={}
        beam=None
        if scene=="battle" and continuous:
            motion=rigid_bar_shift(self.bands,bands) or arena_motion.measure(arena_motion.thumbnail(self.previous),arena_motion.thumbnail(image))
            beam=beam_seat(self.previous,image,seats)
        sample=dict(frame=n,seats=seats,scene_motion=motion,target_beam=beam)
        if scene=="battle" and face and not face.get("action_class") and hasattr(self.coach,"identify_portrait"):
            self.coach.identify_portrait(mid,face)
        if self.coach is not None and face and not face.get("unit"):
            from coach_gust import kagura_face
            if kagura_face(image,face):
                face["unit"]="神乐"
        turns=self.turns
        turns.step(n,face,points,hud,sample,reads,mid)
        if self.tracker and scene=="battle":
            self.life.update(self.tracker,seconds,image,seats,points,face,motion,hud,life_reads)
            snap=self.tracker.snapshot()
        else:
            self.life.absent.clear()
        role=self.catalog.units.get(turns.actor,{}).get("role") if self.catalog else None
        if scene=="battle":
            self.gear.observe(image,n,turns,face,role,mid)
        self.previous,self.bands,self.last_index=(image,bands,n) if scene=="battle" else (None,None,None)
        seen={s["slot_id"]:s for s in seats if s.get("slot_id")}
        slots={s["slot_id"]:s for s in snap.get("slots",[])}
        output=[]
        for side in ("ally","enemy"):
            for key in dict.fromkeys([f"{side}-{i}" for i in range(1,7)]+[k for k in slots if k.startswith(side+"-")]):
                row=seen.get(key,{})
                unit=row.get("unit") or slots.get(key,{}).get("unit")
                eq=self.gear.history.confirmed.get((mid,side,unit),{})
                life = snap.get("declared_life",{}).get(key) or slots.get(key,{}).get("life_state")
                output.append(dict(slot=key,unit=unit,life={"defeated":"dead","visible_with_hp":"alive"}.get(life,life),
                                   hp=row.get("hp_ratio"),shield=row.get("shield_ratio"),
                                   registered=row.get("registered",False),equipment=eq.get("set")))
        equipment=self.gear.history.last_observation.get((mid,turns.side,turns.actor),({},None))[0]
        visible_turn = scene=="battle" and (face and turns.clock.active or turns.manual_lock and player_menu(hud))
        result=dict(scene=scene,turn=turns.turn,phase=turns.phase if visible_turn else "waiting_rail",
                    side=turns.side if visible_turn else None,actor=turns.actor if visible_turn else None,track=face.get("track_id") if face else None,
                    countdown=hud.get("countdown"),panel=hud.get("panel"),equipment=equipment.get("set") if face else None,
                    roster=snap.get("roster",{}),slots=output,actions=[dict(event) for event in turns.events],published=turns.published,
                    timestamp=round(seconds,3),viewport=list(self.viewport.rect),notices=self.notices)
        result.update(match_id=mid,match_stage=self.presence.stage,draft_count=count,
                      scene_motion=motion,
                      battle_confirmed=scene=="battle" and bool(face or hud.get("panel") or hud.get("countdown")
                                      or all(bands.get(side) for side in ("ally","enemy"))))
        if hud.get("exit_dialog"):
            self.presence.exit_dialog=True
        if self.coach is not None:
            if procs:
                result["proc_titles"]=procs
            self.coach.record_hp_numbers(drops,numbers,(motion or {}).get("kind"))
            self.coach.enrich(self, image, result, snap, seats, points, face, hud, reads)
            if numbers:
                result["floating_hits"]=numbers
            if hasattr(self.coach,"opening"):
                from coach_impacts import native_view
                enemy=getattr(self.coach,"enemy_casts",None)
                tile=native_view(source,self.viewport.rect) if enemy or not self.coach.opening.closed else None
                if enemy is not None:
                    enemy.observe(image,result,self.coach.queue_faces,getattr(self.reads,"words",{}),
                                  banner_text,tile,self.rec)
                self.coach.opening.observe(image,result,tile,self.rec)
            turns.remember_panel(n,result)
        return result

