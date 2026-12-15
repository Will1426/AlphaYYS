"""Latest-turn scheduler. Vision never waits for a simulation or for the GUI."""
from collections import Counter
from dataclasses import asdict
from threading import Condition, Thread
from time import monotonic

from coach_state import GearMemory, highlight, merge_speeds, observed_slots, vital
from coach_compute import ComputeWorker, SHORT_DRAFT, battle_seconds, draft_seconds
from coach_commanders import PRESETS
from coach_forecast import Lookahead
from draft_live import prepare
from draft_advisor import Draft
from live_match_state import MatchPresence
from match_observations import OpeningTravel

SIDES=("ally","enemy")


class FriendlyInputs:
    """Bridge rail reacquisitions only while the same manual input remains continuously open."""
    def __init__(self):
        self.last_open=-100.
        self.alias=None
        self.raw=None
        self.owner=None
        self.timer=None
        self.timer_at=-100.
        self.closed=0
        self.rising=0
        self.last_sample=None
        self.new_owner=None
        self.owner_frames=0

    def key(self,row):
        raw=row.get("turn")
        stamp=row.get("timestamp",0)
        timer=row.get("countdown")
        owner=row.get("actor_slot") or row.get("actor")
        opened=row.get("panel") is True and not row.get("auto")
        sample=row.get("frame",row.get("timestamp",row.get("captured_at")))
        fresh=sample is None or sample!=self.last_sample
        self.last_sample=sample
        released=row.get("phase") in ("cast_animation","post_turn","exit_dialog","system")
        # A missing tens digit (17 -> 7 -> 16) must not turn a rail reacquisition
        # into a new input. Keep the last plausible timer briefly.
        if (opened and not released and not self.closed and self.timer and timer is not None
                and 0<=stamp-self.timer_at<=1.35 and self.timer-timer>4
                and owner in (self.owner,None)):
            timer=self.timer
        # A transient wrong rim can coincide with one unreadable digit. The panel
        # must still be open and the last real timer reading must be recent.
        digit_gap=timer is None and owner is None and stamp-self.timer_at<=1.2
        timer_continues=bool(opened and self.timer and stamp-self.last_open<=1.5 and
                             (digit_gap or timer is not None and timer<=self.timer))
        if not raw:
            if released or row.get("side")=="enemy" and not opened:
                self.last_open=-100.
                if fresh and not opened:
                    self.closed+=1
            return self.alias
        rising=bool(opened and timer and self.timer and timer>self.timer+1)
        if fresh:
            corroborated=raw!=self.raw or self.rising or owner and self.owner and owner!=self.owner
            self.rising=self.rising+1 if rising and corroborated else 0
            candidate=owner if opened and not released and row.get("side")=="ally" and self.owner and owner!=self.owner else None
            self.owner_frames=(self.owner_frames+1 if candidate==self.new_owner else 1) if candidate else 0
            self.new_owner=candidate
        reopened=bool(opened and self.closed>=2 and self.alias is not None and
                      (rising or self.owner and owner and owner!=self.owner or
                       timer and timer>=18 and self.timer and stamp-self.timer_at>1.5))
        restarted=self.rising>=2 or reopened or self.owner_frames>=2
        if (released and not (opened and timer) or row.get("side")=="enemy" and not opened
                or self.owner and owner and self.owner!=owner and not opened
                or restarted):
            self.last_open=-100.
        if raw!=self.raw or restarted:
            ongoing=(opened and stamp-self.last_open<=1.35 and self.closed<2 and
                     (row.get("side")!="enemy" or timer_continues) and not released)
            if not ongoing:
                self.alias=max(raw,(self.alias or 0)+1)
                self.rising=0
                self.new_owner=None
                self.owner_frames=0
                self.owner=self.timer=None
                self.timer_at=-100.
            self.raw=raw
        if opened and not released and (row.get("side")!="enemy" or timer_continues):
            self.closed=0
            self.last_open=stamp
            if row.get("side")=="ally":
                self.owner=self.owner or owner
            if timer is not None and timer==row.get("countdown") and (not rising or restarted):
                self.timer=timer
                self.timer_at=stamp
        elif fresh and row.get("panel") is False and not timer:
            self.closed+=1
            if self.closed>=2:
                self.last_open=-100.
        return self.alias


class StableLife:
    """Only consecutive distinct observations may change whether a seat can act."""
    def __init__(self):
        self.confirmed = {}
        self.pending = {}
        self.frame = None

    def update(self, slots, row):
        stamp = row.get("frame", row.get("timestamp", row.get("captured_at")))
        fresh = stamp is None or stamp != self.frame
        self.frame = stamp
        changes = set()
        motion = (row.get("scene_motion") or {}).get("kind")
        open_menu = row.get("panel") is True and not row.get("auto") and row.get("phase") in ("pre_turn","waiting")
        for key, seat in slots.items():
            state = seat.get("life")
            if seat.get("registered") and seat.get("hp") is not None:
                state = "alive" if seat["hp"] > 0 else "dead"
            elif open_menu and not seat.get("registered"):
                # An occluded seat repeats its last tracker label while the menu is open.
                state = None
            if seat.get("conflict") or motion in ("camera_pan","field_motion") or row.get("phase") == "exit_dialog":
                state = None
            stable = self.confirmed.get(key, "unknown")
            if seat.get("life_proof") == "rail_conflict" and not seat.get("registered"):
                # Drop the stale KO and cached HP together. There is no revival evidence.
                if stable != "unknown":
                    changes.add(key)
                self.pending.pop(key, None)
                self.confirmed[key] = seat["life"] = "unknown"
                seat["hp"] = seat["shield"] = None
                continue
            if seat.get("life_proof") in ("lane","menu","ko_banner") and seat.get("life") in ("alive","dead"):
                # The lane reader already requires multiple distinct snapshots.
                # A projected bar (or a repeated old tracker label) cannot overrule it.
                state=seat["life"]
                if state!=stable and "dead" in (state,stable):
                    changes.add(key)
                self.confirmed[key]=stable=state
                self.pending.pop(key,None)
            if fresh:
                if state not in ("alive", "dead") or state == stable:
                    self.pending.pop(key, None)
                else:
                    candidate, count = self.pending.get(key, (None, 0))
                    count = count + 1 if candidate == state else 1
                    self.pending[key] = state, count
                    if count >= 5:
                        if "dead" in (state, stable):
                            changes.add(key)
                        self.confirmed[key] = stable = state
                        self.pending.pop(key, None)
            seat["life"] = stable
            if stable == "dead" or state == "dead" or seat.get("hp") == 0:
                # A single empty bar must not independently remove a unit inside Battle.
                seat["hp"] = seat["shield"] = None
        return changes


def input_hint(row, seats):
    """Explain which visible prerequisite is missing before spending a rollout."""
    if row.get("ocr_backend") == "未启用":
        return "文字识别不可用，请在主界面运行识屏自检（G05）"
    if row.get("auto"):
        return "当前为自动战斗，切回手动后给出建议（B10）"
    if row.get("nonstandard"):
        return "特殊操作回合，暂不推演（B11）"
    if row.get("phase")=="exit_dialog":
        return "等待关闭弹窗（B12）"
    if row.get("side")=="enemy":
        return "敌方行动中，等待我方出手（B13）"
    if not row.get("panel") or row.get("phase") not in ("pre_turn","waiting"):
        return "等待我方手动技能栏展开（B01）"
    if not any(k.startswith("ally-") and k!="ally-4" and s.get("unit") for k,s in seats.items()):
        return "未读到我方阵容。请从翻牌前开启参谋，翻牌时补齐空位（B02）"
    if not row.get("actor_slot"):
        return "已看到技能栏，尚未认出行动者。请保持行动条和技能栏可见（B03）"
    return "正在核对行动者和席位（B04）"


class Session:
    def __init__(self, advisor, *, layouts=None, simulate=None, mode="auto", fast=False):
        self.advisor=advisor
        self.battle=simulate
        self.fast=fast
        self.compute=ComputeWorker(advisor,layouts) if simulate is None else None
        # A battle rollout may still be unwinding when an opponent instantly exits.
        # Draft deadlines have their own worker and never queue behind it.
        try:
            self.battle_compute=ComputeWorker(advisor,layouts,fast=fast) if self.compute else None
        except BaseException:
            self.compute.close()
            raise
        pool=getattr(advisor,"pool",()) if not advisor.fallback else ()
        counts=Counter(w.species for w in pool)
        self.speed_references={w.species:w.panel.speed for w in pool if counts[w.species]==1}
        self.mode=mode
        self.condition=Condition()
        self.stopped=False
        self.revision=0
        self._presented=None
        self.token=0
        self.pending=None
        self.requests=0
        self.replies=0
        self.match=None
        self.row={}
        self.reset()
        self.worker=Thread(target=self._work,name="coach-result-reader",daemon=True)
        self.worker.start()

    def reset(self):
        self.row={}
        self.presence=MatchPresence()
        self.manual={}
        self.detected={s:{} for s in SIDES}
        self.bans={}
        self.seen_ban=False
        self.stage="waiting"
        self.gear=GearMemory()
        self.result=self.error=None
        self.claimed=set()
        self.clock=FriendlyInputs()
        self.lookahead=Lookahead()
        self.displayable=False
        self.actor_key=None
        self.work_key=None
        self.pending=None
        self.token+=1
        self._signal_workers()
        self.draft=Draft(mode=self.mode)
        self.draft_step=-1
        self.revealed_rounds=0
        self.draft_started=None
        self.cards=[]
        self.refining=False
        self.slots={}
        self.decision_slots=None
        self.decision_camera=None
        self.latency=None
        self.turn_key=None
        self.seen_input=None
        self.frame_at=None
        self.equipment={}
        self.vitals={}
        self.life=StableLife()
        self.input_locks=set()
        self.lock_votes=Counter()
        self.lock_sample=None
        self.freeze_probe=None
        self.lane_probe=None
        self.travel=OpeningTravel(self.speed_references)
        self.speeds={}
        self.saw_draft=False
        self.blocked_inputs=set()
        self.last_manual=-100.
        self.orbs_pending=False
        self.previous_input=None
        self.pace_until=-100.
        self.short_inputs=0

    def clear_match(self):
        with self.condition:
            self.match=None
            self.reset()
            self._publish()
            self.condition.notify_all()

    def build_draft(self):
        def token(side,i,default=None):
            return self.manual.get((side,i),default)
        def picks(side):
            return tuple(token(side,i,self.detected[side].get(i)) for i in range(1,6))
        return Draft(picks("ally"),picks("enemy"),tuple(token(s,0,self.bans.get(s)) for s in SIDES),
                     self.mode,self.seen_ban,token("ally",6))

    def edit(self, side, index, value):
        with self.condition:
            if side not in SIDES or index not in range(7):
                raise ValueError("无效席位")
            if index==6 and value and value not in PRESETS:
                raise ValueError("阴阳师配置不可用")
            if value is None:
                self.manual.pop((side,index),None)
            else:
                self.manual[side,index]=value or None
            self.draft=self.build_draft()
            self._route(self.row,edited=True)
            self._publish()

    def set_mode(self,mode):
        with self.condition:
            self.mode=mode
            self.draft=self.build_draft()
            self._route(self.row,edited=True)
            self._publish()

    def ingest(self,row):
        if row.get("detail"):
            return
        with self.condition:
            session=(row.get("capture_generation"),row.get("match_id"))
            if "scene" in row and self.match!=session:
                self.reset()
                self.match=session
            self.row=row
            if "scene" in row:
                stage=row.get("match_stage")
                if stage is None:
                    reason=self.presence.observe(row.get("timestamp",0),row["scene"],row.get("draft_count"),
                                                 row.get("ban_phase",False),dialog=row.get("phase")=="exit_dialog",
                                                 settled=bool(row.get("settled_result")))
                    stage="waiting" if reason else self.presence.stage
                if stage=="waiting":
                    if self.stage!="waiting" or row.get("match_reset"):
                        self.reset()
                    self.row=row
                    self._publish()
                    return
            for s in SIDES:
                for k,n in row.get("picks",{}).get(s,{}).items():
                    if str(k) in "12345" and n:
                        self.detected[s][int(k)]=n
            self.bans.update((s,n) for s,n in (row.get("bans") or {}).items() if n)
            self.seen_ban|=bool(row.get("ban_seen") or row.get("ban_phase"))
            self.draft=self.build_draft()
            self._route(row)
            self._publish()

    def _cancel(self):
        self.token+=1
        self._signal_workers()
        self.pending=None
        self.work_key=None
        self.result=self.error=self.latency=None
        self.decision_slots=None
        self.decision_camera=None
        self.refining=False

    def _signal_workers(self):
        if self.compute:
            self.compute.generation.value=self.token
            self.battle_compute.generation.value=self.token

    def _route(self,row,edited=False):
        scene=row.get("scene")
        if row.get("paused") or row.get("finished") or row.get("error"):
            self.claimed.discard(self.turn_key)
            self.stage="waiting"
            self._cancel()
            return
        if scene=="battle":
            self.stage="battle"
        elif self.stage=="battle" or row.get("match_stage")=="battle":
            self.life.pending.clear()
            self.stage="battle"
            gap=row.get("timestamp",0)-self.last_manual
            self.displayable=bool(self.displayable and self.decision_slots is not None and 0<=gap<=1.2
                                  and row.get("phase") in (None,"waiting_rail","waiting","pre_turn")
                                  and row.get("side")!="enemy" and row.get("panel") is not False
                                  and not row.get("auto") and not row.get("settled_result")
                                  and row.get("actor_slot") in (None,self.actor_key))
            return
        elif scene=="draft" or row.get("match_stage")=="draft" or row.get("ban_phase") or row.get("draft_count") is not None:
            self.stage="draft"
        elif self.stage!="draft":
            return
        if self.stage=="draft":
            self.saw_draft=True
            ban_advice=(self.draft.has_ban and not self.draft.bans[0] and row.get("ban_phase") is not False
                        and not any(self.draft.ally+self.draft.enemy))
            d=self.draft
            revealed=row.get("revealed_rounds")
            if not row.get("ban_phase") and revealed in range(1,6):
                self.revealed_rounds=max(self.revealed_rounds,revealed)
            step=row.get("draft_count")
            if step is None and revealed in range(6):
                step=revealed
            if step is None and not any(d.ally+d.enemy) and not row.get("ban_phase"):
                step=0
            if step is not None and step>self.draft_step and not row.get("ban_phase"):
                self.draft_step=step
                self.draft_started=row.get("captured_at",monotonic())
            # A missed name is an earlier seat to correct, never a new pick.
            missing=[str(i+1) for i in range(self.revealed_rounds) if not d.ally[i]]
            if missing:
                if self.work_key or self.refining:
                    self._cancel()
                self.cards=[]
                self.error="已翻 "+str(self.revealed_rounds)+" 手，请点选补齐我方第 "+"、".join(missing)+" 手（D01）"
                return
            key=("draft",self.match,(d.ally,d.enemy,d.bans,d.commander,bool(d.has_ban)),bool(ban_advice))
            if key!=self.work_key:
                start=monotonic()
                self._cancel()
                screen=prepare(self.advisor,d) if self.compute and not ban_advice else None
                self.cards=[dict(asdict(c),score=None,samples=0,tag="计算中")
                            for c in screen.cards] if screen else []
                self.refining=True
                seconds=SHORT_DRAFT
                if not self.fast and self.draft_started is not None and self.draft_step==sum(map(bool,d.ally)):
                    elapsed=max(0.,start-self.draft_started)
                    seconds=draft_seconds(elapsed,edited=edited)
                self.queue(key,("draft",d),start,seconds)
            return
        self.cards=[]
        turn=(self.match,self.clock.key(row))
        self.slots=observed_slots(row,self.draft,self.advisor)
        # The board tracker may lose a lane even though the acting portrait
        # and the unique locked pick still agree. Discard the conflicting HP.
        seat=self.slots.get(row.get("actor_slot"),{})
        if (row.get("panel") and row.get("side")=="ally" and row.get("countdown")
                and row.get("actor") and self.clock.owner==row.get("actor_slot")
                and seat.get("conflict") and seat.get("roster_unit")==row["actor"]
                and seat.get("life")!="dead" and row.get("actor_slot","").startswith("ally-")
                and sum(s.get("roster_unit")==row["actor"] for k,s in self.slots.items() if k.startswith("ally-"))==1):
            seat.update(conflict=False,identity=True,hp=None,shield=None,registered=False)
        changed=self.life.update(self.slots,row)
        for k in changed:
            self.vitals.pop((k,"hp"),None)
            self.vitals.pop((k,"shield"),None)
        self.observe_speeds(row)
        if self.draft.commander:
            seat=self.slots["ally-4"]
            if seat.get("unit") in (None,self.draft.commander):
                seat.update(unit=self.draft.commander,identity=True)
        now=row.get("timestamp",0)
        # Learn only from a closed menu. A rail reclassification or one missing
        # timer digit while buttons stay open must never split or rerun an input.
        if self.previous_input and row.get("panel") is False and not row.get("countdown"):
            opened,has_gust=self.previous_input
            self.previous_input=None
            self.short_inputs=self.short_inputs+1 if 0<now-opened<4.5 else 0
            self.pace_until=now+12. if has_gust or self.short_inputs else -100.
        for k,s in self.slots.items():
            previous_hp=self.vitals.get((k,"hp"))
            if (previous_hp and s.get("registered") and s.get("hp") is not None
                    and previous_hp[0]==s.get("unit") and s["hp"]<previous_hp[2]):
                self.vitals.pop((k,"shield"),None)
            for field,ttl in (("hp",5.),("shield",2.)):
                cache_key=k,field
                if s.get("registered") and not s.get("conflict") and s.get("life")!="dead" and s.get(field) is not None:
                    self.vitals[cache_key]=(s.get("unit"),now,s[field],turn)
                name,stamp,value,seen_turn=self.vitals.get(cache_key,(None,-100.,None,None))
                if (not s.get("conflict") and s.get("life")!="dead" and name==s.get("unit") and 0<=now-stamp<=ttl
                        and (field=="hp" or seen_turn==turn)):
                    s["last_"+field]=value
            if s.get("equipment") and not s.get("conflict"):
                if self.equipment.get(k)!=s["equipment"]:
                    self.gear.update(k,s["equipment"])
                self.equipment[k]=s["equipment"]
            elif k in self.equipment:
                s["equipment"]=self.equipment[k]
        event=row.get("gear_event") or {}
        if event.get("slot"):
            self.gear.update(event["slot"],event.get("name"),event.get("sealed"))
            self.equipment[event["slot"]]=event.get("name") or self.equipment.get(event["slot"])
        for key,sealed in row.get("soul_seals",{}).items():
            self.gear.update(key,sealed=sealed)
        if row.get("nonstandard"):
            self.blocked_inputs.add(turn)
        # A selection highlight can expose which fallen shikigami actually
        # crystallized. Replace a provisional resurrection list only once.
        if (turn==self.turn_key and self.decision_slots and row.get("actor")=="蝉冰雪女"
                and any(s.get("revivable") is False and self.decision_slots[k].get("revivable") is not False
                        for k,s in self.slots.items())):
            changed=True
        sample_id=row.get("frame",row.get("timestamp",row.get("captured_at")))
        if (turn==self.turn_key and self.actor_key and row.get("actor_slot")==self.actor_key
                and row.get("button_check") and (sample_id is None or self.lock_sample!=sample_id)):
            self.lock_sample=sample_id
            disabled=set(row.get("disabled_buttons",()))
            self.lock_votes=Counter({k:self.lock_votes[k]+1 for k in disabled-self.input_locks})
            newly_locked={k for k,n in self.lock_votes.items() if n>=2}
            if newly_locked and row.get("countdown") and turn in self.claimed:
                self.input_locks.update(newly_locked)
                changed=True
        if turn!=self.turn_key:
            self.input_locks.clear()
            self.lock_votes.clear()
            self.lock_sample=None
            self.freeze_probe=None
            self.lane_probe=None
            self._cancel()
            self.turn_key=turn
            self.seen_input=None
            self.actor_key=None
            self.last_manual=-100.
            self.orbs_pending=False
        elif changed or edited:
            self.claimed.discard(turn)
            self._cancel()
        elif self.work_key and self.work_key[0]=="battle" and self.result is None and not self.error:
            released = (row.get("phase") in ("cast_animation","post_turn","exit_dialog","system")
                        or self.clock.closed>=3 or row.get("auto") or turn in self.blocked_inputs)
            if released:
                self._cancel()
                self.claimed.discard(turn)
                self.displayable=False
                self.last_manual=-100.
                return
        self.displayable=(turn not in self.blocked_inputs and row.get("turn") and row.get("side")=="ally" and not row.get("auto")
                          and (row.get("phase")=="waiting" and row.get("panel") is not False
                               or row.get("phase")=="pre_turn" and row.get("panel") is True))
        # A moving portrait track can vanish and return within the same open menu.
        # Retire the grace period immediately on an identified different owner or on release.
        if self.actor_key and (row.get("actor_slot") not in (None,self.actor_key)
                               or row.get("actor") not in (None,self.slots[self.actor_key].get("unit"))
                               or row.get("auto") or row.get("side")=="enemy"
                               or row.get("phase") in ("cast_animation","post_turn","exit_dialog","system")):
            self.last_manual=-100.
        # The open skill menu and its running clock can outlast the visible portrait.
        # Keep the accepted snapshot across consecutive such frames, until an actual release or new owner.
        remaining=row.get("countdown")
        if (self.actor_key and turn in self.claimed and turn not in self.blocked_inputs
                and row.get("panel") is True and row.get("phase") in ("waiting_rail","waiting","pre_turn")
                and remaining and self.clock.timer and remaining<=self.clock.timer
                and 0<=now-self.last_manual<=1.5
                and not self.slots[self.actor_key].get("conflict") and self.slots[self.actor_key].get("life")!="dead"):
            self.last_manual=now
            self.displayable=True
            return
        if not self.displayable:
            self.displayable=bool(self.actor_key and now-self.last_manual<.55 and turn not in self.blocked_inputs
                                  and not row.get("auto") and row.get("side") in (None,"ally")
                                  and row.get("actor_slot") in (None,self.actor_key)
                                  and row.get("actor") in (None,self.slots[self.actor_key].get("unit"))
                                  and row.get("phase") in ("waiting_rail","waiting","pre_turn"))
            if self.compute and not self.fast and not self.displayable and turn not in self.claimed:
                candidate=self.lookahead.observe(row,self.slots,turn)
                if candidate and turn not in self.blocked_inputs:
                    job=(row,self.draft,self.slots,candidate,dict(self.gear.values))
                    self.queue(("forecast",turn,candidate),job,monotonic(),.40)
            return
        actor=row.get("actor_slot")
        if not actor and row.get("actor"):
            hits=[k for k,s in self.slots.items() if k.startswith("ally-") and s.get("unit")==row["actor"]]
            actor=hits[0] if len(hits)==1 else None
        if self.seen_input is None:
            self.seen_input=row.get("captured_at",monotonic())
        if not actor and not row.get("actor") and row.get("panel") is True and turn in self.claimed:
            seat=self.slots.get(self.actor_key,{})
            self.displayable=bool(0<=now-self.last_manual<=.8 and not seat.get("conflict") and seat.get("life")!="dead")
            return
        if (not actor or not actor.startswith("ally-") or self.slots.get(actor,{}).get("conflict")
                or self.slots.get(actor,{}).get("life")=="dead"):
            self.displayable=False
            return
        if turn in self.claimed:
            # Mask a contradictory portrait without discarding the accepted decision.
            self.displayable = self.actor_key == actor and row.get("actor") in (None,self.slots[actor].get("unit"))
            if self.displayable:
                self.last_manual=now
            return
        self.actor_key=actor
        name=self.slots[actor].get("unit")
        if not name or row.get("actor") not in (None,name):
            return
        self.last_manual=now
        # The live reader includes an orb-progress field even before OCR has a balance.
        # Never freeze a fabricated opening balance for the rest of this input.
        self.orbs_pending=actor!="ally-4" and "orb_progress" in row and "ally" not in row.get("orbs",{})
        if self.orbs_pending or (row.get("wish_pending") and 0<=now-self.seen_input<.58):
            return
        if (not self.fast and not edited and (row.get("countdown") or 0)>=19
                and now>self.pace_until and (row.get("lane_pending") or self.lane_probe is not None)):
            if self.lane_probe is None:
                self.lane_probe=now
            if 0<=now-self.lane_probe<.55:
                return
        if (name=="蝉冰雪女" and row.get("button_check") and (row.get("countdown") or 0)>=16
                and 2 not in row.get("disabled_buttons",()) and not self.fast):
            fallen=[s for k,s in self.slots.items() if k.startswith("ally-") and k!="ally-4" and s.get("life")=="dead"]
            if len(fallen)>1 and not any("revivable" in s for s in fallen):
                # Wait only for the opening frames of a long timer, so the blue
                # selection discs can narrow the candidate set before simulation.
                if self.freeze_probe is None:
                    self.freeze_probe=now
                if 0<=now-self.freeze_probe<1.8:
                    return
        if (name=="御怨般若" and row.get("button_check") and not row.get("hannya_ready")
                and not self.fast and (row.get("countdown") or 0)>=16 and now>self.pace_until):
            # Ignore the first dim frame of the arriving panel. Freeze once
            # the artwork is visible, or publish conservatively after 350 ms.
            if self.freeze_probe is None:
                self.freeze_probe=now
            if 0<=now-self.freeze_probe<.35:
                return
        self.claimed.add(turn)
        self.input_locks.update(row.get("disabled_buttons",()))
        self.requests+=1
        self.frame_at=row.get("captured_at",monotonic())
        self.result=None
        self.error=None
        self.decision_slots=self.slots
        self.decision_camera=row.get("camera")
        self.previous_input=now,name=="神乐" and "通灵·疾风" in row.get("skill_paths",{})
        if now>self.pace_until:
            self.short_inputs=0
        sample=dict(row,turn=turn[1],disabled_buttons=tuple(sorted(self.input_locks)),
                    quick_input=now<=self.pace_until,short_inputs=self.short_inputs,
                    input_delay=max(0.,self.frame_at-self.seen_input),
                    forecast_moves=self.lookahead.consume(row,self.slots,actor,self.draft))
        job=(sample,self.draft,self.slots,actor,dict(self.gear.values))
        self.queue(("battle",turn,actor),job,self.frame_at,battle_seconds(sample,self.fast))

    def observe_speeds(self, row):
        measured = self.travel.measure(row.get("rail", ()), self.saw_draft and row.get("natural_opening", False),
                                       row.get("timestamp", 0))
        merge_speeds(self.slots, (*row.get("measured_speeds", ()), *measured), self.speeds)
        for key, seat in self.slots.items():
            reading = self.speeds.get((key, seat.get("unit")))
            if reading and not seat.get("conflict"):
                seat["speed_bounds"], seat["speed_exact"] = reading

    def queue(self,key,job,start,seconds):
        self.token+=1
        self._signal_workers()
        self.work_key=key
        self.pending=(self.token,key,job,start,seconds)
        self.condition.notify_all()

    def _work(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.pending or self.stopped)
                if self.stopped:
                    return
                token,key,job,start,seconds=self.pending
                self.pending=None
            def stale():
                return self.stopped or token!=self.token
            try:
                if self.compute:
                    worker=self.compute if key[0]=="draft" else self.battle_compute
                    value=worker.run(token,key,job,start,seconds,stale)
                elif key[0]=="draft":
                    recommend=self.advisor.recommend_ban if key[-1] else self.advisor.recommend
                    value=[asdict(v) for v in recommend(job[1],cancelled=stale)]
                else:
                    value=self.battle.advise(*job)
                error=None
            except Exception:
                value=None
                error="翻牌计算异常，请检查配装（D05）" if key[0]=="draft" else "战斗推演异常，请核对阵容（P03）"
            with self.condition:
                if stale():
                    continue
                if key[0]=="forecast":
                    # A speculative failure must not erase an accepted move or surface as a turn error.
                    self.lookahead.plan=value
                    self._publish()
                    self.condition.notify_all()
                    continue
                self.error=error
                self.latency=round(1000*(monotonic()-start))
                if key[0]=="draft":
                    self.refining=False
                    if value:
                        from coach_state import ordered_cards
                        self.cards=ordered_cards(value)
                    else:
                        self.cards=[dict(card,score=None,samples=0,tag=error or "限时内未完成一轮对照（D04）") for card in self.cards]
                    if not self.cards and not self.draft.commander and not self.error:
                        self.error="当前已亮阵容缺少可评估的配装或技能（D03）"
                else:
                    if value and self.latency<=seconds*1000:
                        self.result=value
                        self.replies+=1
                    elif value:
                        self.error="本手推演超时（P01）"
                    elif not self.error:
                        self.error="本回合没有可确认的合法出招（P02）"
                self._publish()
                self.condition.notify_all()

    def _publish(self):
        """Invalidate Tk only when a visible value changes. Telemetry keeps its frame clock."""
        v=self.view()
        key=(self.match,self.stage,v["error"],v["ocr_backend"])
        if self.stage=="draft":
            key+=(self.draft,self.cards,self.refining,v["ban_advice"],v["next_pick"],self.revealed_rounds)
        elif self.stage=="battle":
            seats=[]
            for k,s in v["slots"].items():
                bars=[]
                for field in ("hp","shield"):
                    value,source=vital(s,field)
                    bars.append((round(100*value) if value is not None else None,source))
                seats.append((k,s.get("unit"),s.get("life")=="dead",s.get("equipment"),s.get("speed_bounds"),
                              s.get("speed_exact"),*bars))
            key+=(v["turn"],v["side"],v["actor"],v["actor_slot"],v["camera"],v["mark"],v["waiting_orbs"],v["settling"],
                  v["result"],v["calculating"],v["forecast"],v["input_hint"],tuple(seats))
        else:
            source=v.get("source")
            key+=(v["status"],source.get("kind") if isinstance(source,dict) else None,
                  source.get("method") if isinstance(source,dict) else None,
                  source.get("pixels") if isinstance(source,dict) else None)
        if key!=self._presented:
            self.revision+=1
            self._presented=key

    def view(self):
        with self.condition:
            row=self.row
            result=(self.result or {}) if self.displayable and self.stage=="battle" else {}
            choices=result.get("choices",())
            frozen=self.displayable and self.decision_slots is not None
            seats=self.decision_slots if frozen else self.slots
            camera=self.decision_camera if frozen else row.get("camera")
            mark=highlight(choices[0],seats,camera_known=bool(camera)) if choices else {}
            plan=self.lookahead.plan
            preview=plan if (plan and not self.displayable and row.get("side")=="enemy"
                             and plan["turn"]==row.get("turn") and not row.get("panel")
                             and not row.get("auto") and not row.get("nonstandard")
                             and row.get("phase") in ("pre_turn","waiting")
                             and plan["draft"]==self.draft) else None
            return dict(stage=self.stage, revision=self.revision, match=self.match, turn=self.clock.alias,
                        timestamp=row.get("timestamp"), camera=camera, status=row.get("status"),
                        ocr_backend=row.get("ocr_backend"),rail_seen=bool(row.get("rail")),
                        input_hint=input_hint(row,seats) if self.stage=="battle" and not choices and not preview else None,
                        phase=row.get("phase"),side="ally" if self.displayable else row.get("side"),
                        actor=result.get("unit") or (seats[self.actor_key].get("unit") if frozen else row.get("actor")),
                        calculating=bool(self.displayable and self.work_key and self.work_key[0]=="battle" and not self.result and not self.error),
                        waiting_orbs=bool(self.displayable and self.orbs_pending),
                        settling=bool(self.displayable and self.lane_probe is not None and self.turn_key not in self.claimed),
                        command_count=row.get("command_count"),forecast=preview,
                        summons=result.get("diagnostics",{}).get("summons",row.get("summons",())),
                        actor_slot=self.actor_key if self.displayable else None, countdown=row.get("countdown"),slots=seats,
                        ban_advice=bool(self.work_key and self.work_key[0]=="draft" and self.work_key[-1] is True),
                        draft=self.draft, revealed_rounds=self.revealed_rounds, next_pick=next((i+1 for i in range(self.revealed_rounds,5)
                                                         if not self.draft.ally[i]),6),
                        cards=self.cards, refining=self.refining, result=result, mark=mark,
                        error=self.error or (row.get("status") if row.get("error") else None),
                        latency_ms=self.latency,observed_at=self.frame_at,friendly_at=self.seen_input,requests=self.requests,replies=self.replies,
                        source=row.get("source"),public=self.advisor.fallback)

    def close(self):
        with self.condition:
            self.stopped=True
            self.token+=1
            self._signal_workers()
            self.condition.notify_all()
        self.worker.join(timeout=2.)
        if self.compute:self.compute.close()
        if self.battle_compute:self.battle_compute.close()
