"""Accumulate observed matches and commit immutable snapshots outside the UI thread."""
from copy import deepcopy
from queue import Queue
from threading import Lock, Thread
from time import time
from uuid import uuid4

from match_actions import bans_of, compare_command, confirmed_action, pre_state
from match_learner import MatchMemory, names
from match_observations import FLOOR_PICK, OpeningTravel, record_equipment, record_speed


class LiveMatchArchive:
    def __init__(self, memory, *, clock=time, source=None, name_of=None, references=None):
        self.memory=memory if hasattr(memory,"store") else MatchMemory(memory)
        self.clock=clock
        self.source=source or "live:"+uuid4().hex
        self.name_of=name_of or (lambda x:x)
        self.references=references or {}
        self.queue=Queue()
        self.lock=Lock()
        self.serial=0
        self.current=self.last=self.identity=None
        self.last_identity=None
        self.battle=False
        self.saw_draft=False
        self.travel=None
        self.message=""
        self.closed=False
        self.thread=Thread(target=self._writer,name="match-memory-writer",daemon=True)
        self.thread.start()

    def _writer(self):
        while True:
            match=self.queue.get()
            if match is None:return
            try:
                self.memory.store(match)
                status={"win":"胜","loss":"负","draw":"平"}.get(match["result"],"待补胜负")
                message=f"第 {match['game']} 局已归档 · {status}"
                changed=sum(d["comparison"].startswith("changed_") for d in match.get("decisions",()))
                if changed:
                    message+=f" · 改招或换目标 {changed} 手"
            except Exception as exc:
                message="归档失败 · "+str(exc)
            with self.lock:
                if self.last and self.last["game"]==match["game"]:
                    self.message=message

    def _new(self, identity):
        self.serial+=1
        self.current=dict(source=self.source,game=str(self.serial),played=self.clock(),personal=True,
                          result=None,bans=bans_of(None),actions=[],picks={s:[None]*5 for s in ("ally","enemy")},masters={},seats={})
        self.action_log={}
        self.observed_releases=set()
        self.recommendations={}
        self.pending_state={}
        self.identity=identity
        self.battle=False
        self.saw_draft=False
        self.travel=OpeningTravel(self.references)

    def _finish(self):
        if self.current and self.battle and any(self.current["picks"]["enemy"]):
            self.current["actions"]=[self.action_log[k] for k in sorted(self.action_log)]
            self.current["observed_releases"]=len(self.observed_releases)
            # Group raw rail reacquisitions under the same visible decision. An
            # unread release remains available for review but is not a training label.
            decisions={}
            for raw,rec in self.recommendations.items():
                input_id=rec.get("input_id") or raw
                decisions[input_id]=dict(turn=raw,actor=rec["actor"],
                    recommended={k:v for k,v in rec.items() if k!="actor" and v is not None},
                    actual={},comparison="unknown",evidence="unobserved")
            for action in self.current["actions"]:
                rec=self.recommendations.get(action["turn"])
                comparison=compare_command(rec,action)
                if comparison:
                    decisions[rec.get("input_id") or action["turn"]]=comparison
            if decisions:
                self.current["decisions"]=list(decisions.values())
            self.last=deepcopy(self.current)
            self.last_identity=self.identity
            self.queue.put_nowait(deepcopy(self.last))
        self.current=None
        self.battle=False
        self.saw_draft=False
        self.travel=None

    def _discard(self):
        self.current=self.last=self.identity=self.last_identity=None
        self.battle=self.saw_draft=False
        self.travel=None
        self.message=""

    def discard(self):
        with self.lock:
            self._discard()

    def observe(self,row,draft=None):
        scene=row.get("scene")
        if scene is None:return
        identity=(row.get("capture_generation"),row.get("match_id"))
        with self.lock:
            if self.closed:return
            result=row.get("settled_result")
            result_identity=(identity[0],row.get("result_match_id",identity[1]))
            if row.get("match_reset"):
                if row["match_reset"]=="battle_exit" and self.battle:
                    if result in ("win","loss","draw") and result_identity==self.identity:
                        self.current["result"]=result
                    self._finish()
                elif self.current:
                    self._discard()
                return
            if (not self.current and result in ("win","loss","draw") and self.last and
                    result_identity==self.last_identity and self.last["result"] is None):
                self.last["result"]=result
                self.queue.put_nowait(deepcopy(self.last))
                return
            if self.current and scene=="draft" and self.battle:
                self._finish()
            elif self.current and self.identity!=identity:
                if self.identity[0]==identity[0] and self.identity[1]!=identity[1]:
                    self._finish()
                else:
                    # Capture reacquisition alone is not a new game.
                    self.identity=identity
            if self.current is None:
                if scene not in ("draft","battle"):return
                # A persistent settlement animation can briefly reveal the old arena again.
                if scene=="battle" and identity==self.last_identity and self.last:return
                self._new(identity)
            rec=self.current
            recognized=bans_of(row.get("bans"))
            edited_bans=bans_of(getattr(draft,"bans",None))
            for side in ("ally","enemy"):
                name=edited_bans[side] or recognized[side]
                if name:rec["bans"][side]=self.name_of(name)
            if scene=="battle":
                turn=row.get("turn")
                if type(turn) is int and row.get("panel") and not row.get("auto") and row.get("recommendation"):
                    self.recommendations[turn]=dict(row["recommendation"])
                if type(turn) is int and row.get("phase") in ("pre_turn","waiting"):
                    self.pending_state[turn]=pre_state(row)
                    self.pending_state={k:v for k,v in self.pending_state.items() if k>=turn-12}
                for event in row.get("actions") or ():
                    if type(event.get("turn")) is int:
                        self.observed_releases.add(event["turn"])
                    action=confirmed_action(event)
                    if action is None:continue
                    k=action["turn"]
                    old=self.action_log.get(k,{})
                    if old and any(old[f]!=action[f] for f in ("side","actor","skill")):continue
                    if self.pending_state.get(k):action["before"]=self.pending_state[k]
                    self.action_log[k]=old | action | {"evidence":action.get("evidence","live_confirmed")}
            if scene=="draft":self.saw_draft=True
            if scene=="battle" and row.get("battle_confirmed",True):self.battle=True
            for side in ("ally","enemy"):
                observed=names(row.get("picks",{}).get(side))
                edited=getattr(draft,side,()) if draft else ()
                for i,n in enumerate(observed):
                    val=edited[i] if i<len(edited) and edited[i] else n
                    if val:rec["picks"][side][i]=self.name_of(val)
            if draft and draft.commander:rec["masters"]["ally"]=draft.commander
            slots={s["slot"]:s for s in row.get("slots",())}
            for side in ("ally","enemy"):
                master=slots.get(side+"-4",{})
                if master.get("identity") and master.get("unit"):rec["masters"][side]=master["unit"]
            for eq in [row.get("gear_event") or {}, *row.get("gear_events",())]:
                if eq.get("slot","").startswith("enemy-") and eq.get("name") not in (None,"无生效套装"):
                    ordinal=FLOOR_PICK.get(int(eq["slot"].split("-")[1]))
                    if ordinal:
                        unit=rec["picks"]["enemy"][ordinal-1]
                        slot=slots.get(eq["slot"],{})
                        if unit and not slot.get("conflict") and eq.get("unit",unit)==unit and slot.get("identity") and slot.get("unit")==unit:
                            seat=rec["seats"].setdefault(str(ordinal),dict(name=unit))
                            record_equipment(seat,eq["name"],eq.get("origin"))
            if scene=="battle":
                measured=self.travel.measure(row.get("rail",()),self.saw_draft and row.get("natural_opening",False),row.get("timestamp",0))
                for speed in [*row.get("measured_speeds",()),*measured]:
                    record_speed(rec["seats"],rec["picks"]["enemy"],speed)
            if self.battle and result in ("win","loss","draw") and result_identity==self.identity:
                rec["result"]=result
                self._finish()

    def manual_result(self,result):
        if result not in ("win","loss"):raise ValueError("请选择胜或负")
        with self.lock:
            if self.closed:return False
            if self.current and self.battle and any(self.current["picks"]["enemy"]):
                self.current.update(result=result,manual=True)
                self._finish()
            elif self.last:
                self.last.update(result=result,manual=True)
                self.queue.put_nowait(deepcopy(self.last))
            else:return False
            return True

    def review(self):
        with self.lock:
            if self.last:
                return deepcopy(self.last)
        if isinstance(self.memory,MatchMemory):
            return self.memory.recent_review()

    def correct_command(self,game,turn,skill,target=None):
        """A user correction is a review note. Never replace the original cast evidence."""
        with self.lock:
            if self.closed or not self.last or game!=self.last["game"] or not skill.strip():
                return False
            for d in self.last.get("decisions",()):
                if d["turn"]!=turn:
                    continue
                actual=dict(actor=d["actor"],turn=turn,side="ally",skill=skill.strip(),
                            command_target=target,evidence="manual_review")
                revised=compare_command(dict(d["recommended"],actor=d["actor"]),actual)
                if not revised:
                    return False
                if d["evidence"]!="manual_review":
                    d["observed"]=dict(actual=d["actual"],evidence=d["evidence"])
                d.update(revised)
                self.queue.put_nowait(deepcopy(self.last))
                return True
            return False

    def status(self):
        with self.lock:
            current=bool(self.current and self.battle and any(self.current["picks"]["enemy"]))
            return (("记本局胜负" if current else self.message), bool(current or self.last))

    def close(self):
        with self.lock:
            if self.closed:return
            self.closed=True
            self.queue.put_nowait(None)
        self.thread.join()
