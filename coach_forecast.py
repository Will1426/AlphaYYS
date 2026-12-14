"""Advisory lookahead for the live sidebar. Speculative worlds never supply measured outcomes."""
from collections import Counter
from fractions import Fraction
from time import monotonic

from action_evaluator import SKIP, _TurnPolicy, _play, best_options, legal_actions, policy_candidates
from policy_weights import load_weights


def unique_seat(slots,side,name):
    found=[k for k,s in slots.items() if k.startswith(side+"-") and name and s.get("unit")==name
           and not s.get("conflict") and s.get("life")!="dead" and s.get("hp")!=0]
    return found[0] if len(found)==1 else None


def next_ally(row,slots):
    if row.get("panel") or row.get("side")!="enemy" or row.get("auto") or row.get("nonstandard"):
        return None
    if row.get("phase") not in ("pre_turn","waiting") or not row.get("turn"):
        return None
    if "queue_candidate" in row:
        # Explicit None means we can see a closer portrait but cannot identify it.
        return unique_seat(slots,"ally",row["queue_candidate"])
    allies=[p for p in row.get("rail",()) if p.get("side")=="ally" and isinstance(p.get("y"),(int,float))]
    if allies:
        return unique_seat(slots,"ally",max(allies,key=lambda p:p["y"]).get("unit"))


def fingerprint(slots):
    return tuple((k,s.get("unit"),s.get("equipment"),bool(s.get("conflict")),
                  s.get("life")=="dead" or s.get("hp")==0) for k,s in sorted(slots.items()))


class Lookahead:
    def __init__(self):
        self.candidate=None
        self.since=None
        self.sent=None
        self.plan=None

    def observe(self,row,slots,turn):
        if self.plan and row.get("side")=="enemy" and self.plan["turn"]!=row.get("turn"):
            self.plan=None
        actor=next_ally(row,slots)
        if not actor:
            self.candidate=None
            return None
        if turn==self.sent:
            return None
        stamp=row.get("timestamp",0.)
        key=turn,actor
        if key!=self.candidate or not 0<=stamp-self.since<=.85:
            self.candidate,self.since=key,stamp
            return None
        if stamp==self.since:
            return None
        self.sent=turn
        self.plan=None
        return actor

    def consume(self,row,slots,actor,draft):
        plan,self.plan=self.plan,None
        if not plan or actor!=plan["actor"] or draft!=plan["draft"] or row.get("nonstandard"):
            return ()
        if not 0<=row.get("timestamp",0.)-plan["stamp"]<=15.:
            return ()
        if fingerprint(slots)!=plan["board"] or row.get("orbs",{}).get("ally")!=plan["orbs"]:
            return ()
        if row.get("soul_seals",{})!=plan["seals"] or row.get("disabled_buttons"):
            return ()
        for k,hp in plan["hp"].items():
            current=slots[k].get("hp")
            if current is not None and abs(hp-current)>.12:
                return ()
        # Only a response supported by the observed cast or a consensus can
        # shorten selection. Unverified outcomes never count towards a rollout.
        actual=next((a.get("skill") for a in reversed(row.get("actions",()))
                     if a.get("turn")==plan["turn"] and a.get("side")=="enemy" and a.get("confirmed")),None)
        if actual:
            return tuple(b["reply"] for b in plan["branches"] if b["skill"]==actual and b["reply"])
        votes=[plan["neutral"]]+[b["reply"] for b in plan["branches"]]
        leader,n=Counter(votes).most_common(1)[0]
        return (leader,) if leader and n>len(votes)/2 else ()


def _command(world, options, weights):
    # A simulation-only tie draw is never evidence for ending a live search early.
    leaders = policy_candidates(world, options, weights)
    if len(leaders) == 1 and leaders[0] != SKIP:
        return leaders[0].skill_name, leaders[0].target_key


def forecast(advisor,row,draft,slots,actor,evidence,*,deadline,cancelled):
    """Warm the same equipment banks. Explore at most two distinct opposing skills."""
    def stop():
        return cancelled() or monotonic()>=deadline
    if stop() or actor not in slots:
        return None
    base=dict(row,actor_slot=actor,actor=slots[actor]["unit"],skill_paths={},disabled_buttons=(),
              command_count=None,orb_progress=None)
    world,_,_=advisor.snapshot(base,draft,slots,actor,evidence)
    options=legal_actions(world)
    if not options or stop():
        return None
    weights=load_weights()
    neutral=_command(world,options,weights)
    if not neutral:
        return None
    plan=dict(actor=actor,name=slots[actor]["unit"],stamp=row.get("timestamp",0.),draft=draft,
              board=fingerprint(slots),orbs=row.get("orbs",{}).get("ally"),turn=row.get("turn"),
              hp={k:s["hp"] for k,s in slots.items() if s.get("registered") and s.get("hp") is not None},
              neutral=neutral,branches=[],seals=row.get("soul_seals",{}))
    enemy=unique_seat(slots,"enemy",row.get("actor") or row.get("queue_enemy"))
    if not enemy or stop():
        return plan
    # This is a conditional scenario, including enough enemy orbs to inspect
    # active skills. The live snapshot remains untouched.
    orbs=dict(base.get("orbs",{}))
    orbs.setdefault("enemy",8)
    enemy_row=dict(base,actor_slot=enemy,actor=slots[enemy]["unit"],orbs=orbs)
    opponent,_,_=advisor.snapshot(enemy_row,draft,slots,enemy,evidence)
    if actor not in opponent._gauges or stop():
        return plan
    opponent._gauges[actor].position=Fraction(99,100)
    actions=legal_actions(opponent)
    policy=_TurnPolicy(opponent,opponent._units[enemy],weights)
    seen=set()
    for action in sorted(actions,key=policy.score,reverse=True):
        if stop() or len(seen)>=2:
            break
        if action==SKIP or action.skill_name in seen:
            continue
        seen.add(action.skill_name)
        if action.skill_name == "美梦赐予":
            group = tuple(o for o in actions if o.skill_name == action.skill_name)
            leaders = best_options(group, policy.score)
            if len(leaders) > 1:
                plan["branches"].append(dict(enemy=slots[enemy]["unit"], skill=action.skill_name,
                                             target=None, tied_targets=tuple(o.target_key for o in leaders),
                                             reply=None))
                continue
        trial=opponent.clone(seed=43)
        _play(trial,action)
        # A push, control or defeat can break the forecast. Never force the
        # predicted actor to move ahead of a changed initiative order.
        response=None
        if trial.next_actor==actor and not stop():
            replies=legal_actions(trial)
            if replies and trial.next_actor==actor:
                response=_command(trial,replies,weights)
        plan["branches"].append(dict(enemy=slots[enemy]["unit"],skill=action.skill_name,
                                     target=action.target_key,reply=response))
    return plan
