"""Pairwise supervision from confirmed commands. Unknown or ambiguous choices abstain."""
from collections import Counter
from dataclasses import replace
from random import Random

from action_evaluator import SKIP, _TurnPolicy, legal_actions
from combat_sim import Battle
from duel_ranks import RANK_PROFILES
from match_loadouts import combatant
from match_tracker import PICK_SEAT
from policy_weights import FEATURES, dot
from shikigami_registry import registry

def decision_pairs(battle,event):
    options=legal_actions(battle)
    if not options or options==(SKIP,):
        return ()
    actor=battle._units[battle.next_actor]
    if actor.species!=event["actor"] or actor.side!=event["side"] or battle._field.flag(actor.key,"confuses"):
        return ()
    candidates=[o for o in options if o.skill_name==event["skill"]]
    command=event.get("command_target")
    target=command
    if command is None and len(candidates)>1 and all(o.effect_scope in ("ally","enemy") for o in candidates):
        target=event.get("target")
    if isinstance(target,str):target={"unit":target}
    if isinstance(target,dict):
        if target.get("mode") == "select_self":
            candidates = [o for o in candidates if o.target_key == actor.key]
        elif target.get("mode")=="no_unit_choice":
            candidates=[o for o in candidates if o.target_key is None or o.target_key==actor.key]
        elif target.get("slot_id") or target.get("unit"):
            candidates=[o for o in candidates if o.target_key in battle._units
                        and (not target.get("slot_id") or o.target_key==target["slot_id"])
                        and (not target.get("unit") or battle._units[o.target_key].species==target["unit"])
                        and (not target.get("side") or battle._units[o.target_key].side==target["side"])]
    if len(candidates)!=1:return ()
    selected=candidates[0]
    # Unknown resource/cooldown state cannot establish that a different paid skill was legal.
    observed_balance=event.get("before",{}).get("orbs") is not None and actor.side=="ally"
    alternatives=[o for o in options if o!=selected and (observed_balance or o.skill_name==selected.skill_name)]
    policy=_TurnPolicy(battle,actor)
    chosen=policy.features(selected)
    pairs=[]
    for alternative in alternatives:
        other=policy.features(alternative)
        diff={k:chosen.get(k,0.)-other.get(k,0.) for k in chosen.keys()|other.keys()}
        if any(diff.values()):pairs.append(diff)
    return tuple(pairs)

def examples_from_memory(advisor):
    from draft_advisor import Draft
    pairs=[]
    total=used=0
    for record in advisor.experience.rows:
        events=record.get("actions") or ()
        if not events:continue
        picks=record["picks"]
        draft=Draft(enemy=tuple(picks["enemy"]),bans=tuple(record.get("bans",{}).get(s) for s in ("ally","enemy")))
        _,sample=advisor.enemy_sample(draft,Random(31))
        pool={u.species:u for u in sample or ()}
        units={}
        for side in ("ally","enemy"):
            observed={PICK_SEAT[i]:n for i,n in enumerate(picks[side],1) if n}
            if record.get("masters",{}).get(side):observed[4]=record["masters"][side]
            friendly=iter(advisor.resolve(picks[side])) if side=="ally" else None
            for slot,species in observed.items():
                gear=next(friendly) if side=="ally" and slot!=4 else None
                if species not in registry.names:continue
                key=f"{side}-{slot}"
                if gear:unit=gear.unit(slot)
                elif side=="enemy" and species in pool:unit=pool[species]
                else:unit=combatant(species,advisor.public_panel(species),side,key)
                units[key]=replace(unit,key=key,side=side)
        for event in events:
            total+=1
            before=event.get("before") or {}
            visible={s["slot"]:s for s in before.get("slots",())}
            # Only reconstruct named seats. Never insert a hypothetical target in a missing seat.
            roster=dict(units)
            for key,s in visible.items():
                side=key.split("-")[0]
                if side not in ("ally","enemy") or s["unit"] not in registry.names:continue
                if key not in roster:roster[key]=combatant(s["unit"],advisor.public_panel(s["unit"]),side,key)
            actors=[k for k,u in roster.items() if u.side==event["side"] and u.species==event["actor"]]
            if len(actors)!=1 or len({u.side for u in roster.values()})!=2:continue
            if any(k in roster and s["unit"]!=roster[k].species for k,s in visible.items()):continue
            # HP is observed before the cast. Hidden panels and unobserved ratios are model estimates.
            battle=Battle(tuple(roster.values()),rng=Random(37),rank="duel_celebrity" if draft.has_ban else "duel_2400",rank_profiles=RANK_PROFILES)
            balances={"ally":before["orbs"]} if "orbs" in before else {}
            try:
                battle.observe_input_phase(actors[0],visible,balances)
            except ValueError:
                continue
            rows=decision_pairs(battle,event)
            if rows:
                used+=1
                pairs.extend(rows)
    return pairs,dict(confirmed=total,matched=used,pairs=len(pairs))

def margin_loss(pairs,weights,margin=.25):
    return sum(max(0.,margin-dot(pair,weights)) for pair in pairs)/max(1,len(pairs))

def margin_direction(pairs,weights,margin=.25):
    totals=Counter()
    for pair in pairs:
        if dot(pair,weights)<margin:
            totals.update(pair)
    norm=max(1.,sum(v*v for v in totals.values())**.5)
    return tuple(totals[k]/norm for k in FEATURES)
