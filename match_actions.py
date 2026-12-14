"""Confirmed draft bans and one observed command per rail turn, without post-action features."""
from math import isfinite

SIDES = ("ally", "enemy")

def bans_of(value):
    if isinstance(value, (list, tuple)):
        value = dict(zip(SIDES, value))
    if not isinstance(value, dict):
        value = {}
    return {s: value[s].strip() if isinstance(value.get(s), str) and value[s].strip() else None for s in SIDES}

def pre_state(row):
    if not isinstance(row, dict):
        return {}
    slots = []
    for s in row.get("slots") or ():
        if not isinstance(s, dict) or s.get("conflict") or s.get("identity") is False:
            continue
        key = s.get("slot_id") or s.get("slot")
        name = s.get("unit")
        if not key or not name:
            continue
        seat = {"slot": key, "unit": name}
        for dest, keys in (("hp", ("hp_ratio", "hp")), ("shield", ("white_shield_ratio","shield_ratio", "shield"))):
            val = next((s[k] for k in keys if s.get(k) is not None), None)
            if type(val) in (int,float) and isfinite(val) and 0 <= val <= 1:
                seat[dest] = val
        if isinstance(s.get("equipment"),str) and s["equipment"]:
            seat["equipment"]=s["equipment"]
        if len(seat)>2:
            slots.append(seat)
    result = {"slots": slots} if slots else {}
    orb = row.get("orbs")
    if isinstance(orb, dict):
        orb = orb.get("ally",orb.get("current",orb.get("value")))
    if type(orb) is int and 0 <= orb <= 8:
        result["orbs"] = orb
        if type(row.get("wish_orbs")) is int and 0<=row["wish_orbs"]<=8-orb:
            result["wish_orbs"]=row["wish_orbs"]
    return result

def confirmed_action(row):
    if not isinstance(row, dict) or row.get("confirmed") is False or row.get("status") in {"uncertainty", "candidate"}:
        return None
    turn, side = row.get("turn"), row.get("side") or row.get("actor_side")
    if type(turn) is not int or turn < 0 or side not in SIDES:
        return None
    if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("actor", "skill")):
        return None
    action = {k:row[k] for k in ("actor", "skill")}
    action.update(turn=turn, side=side)
    for k in ("target", "command_target"):
        v = row.get(k)
        if isinstance(v, dict):
            v = {f:n for f,n in v.items() if f in {"side","unit","slot_id","mode","scope"} and isinstance(n,str) and n}
        if v and isinstance(v, (dict,str)):
            action[k] = v
    for k in ("effect_scope","turn_basis","evidence"):
        if isinstance(row.get(k),str):
            action[k] = row[k]
    state = pre_state(row.get("before"))
    if state:
        action["before"] = state
    return action

def merge_actions(previous, current):
    indexed = {}
    for event in (*previous, *current):
        action = confirmed_action(event)
        if action is None:
            continue
        turn = action["turn"]
        old = indexed.get(turn, {})
        if old and any(old[k]!=action[k] for k in ("actor","side","skill")):
            continue
        indexed[turn] = old | action
    return [indexed[k] for k in sorted(indexed)]

def shown_command(view):
    """Keep only the published first choice, never a forecast or a draft."""
    result = view.get("result") or {}
    options = result.get("choices")
    if not options or view.get("stage") != "battle" or view.get("side") != "ally":
        return None
    first = options[0]
    return dict(input_id=view.get("turn"), actor=result.get("unit"), skill=first.get("skill"),
                path=first.get("path"), slot_id=first.get("target_key"),
                unit=first.get("observed_target"), scope=first.get("effect_scope"),
                skills=result.get("legal_skills",()),diagnostics=result.get("diagnostics"))


def compare_command(recommended, event):
    """Do not count a missing click, an area hit or an opponent's turn as compliance."""
    action = confirmed_action(event)
    if (not action or action["side"] != "ally" or not isinstance(recommended, dict)
            or recommended.get("actor") != action["actor"] or not recommended.get("skill")):
        return None
    actual = action.get("command_target") or action.get("target") or {}
    if isinstance(actual, str):
        actual = {"unit":actual}
    key = recommended.get("slot_id")
    same_target = None
    if key and actual.get("mode") != "no_unit_choice":
        if actual.get("slot_id"):
            same_target = key == actual["slot_id"]
        elif actual.get("unit") and recommended.get("unit"):
            same_target = (recommended["unit"] == actual["unit"] and
                           actual.get("side",key.split("-")[0]) == key.split("-")[0])
    elif not key and recommended.get("scope") in ("self","all_allies","all_enemies","field"):
        if action["skill"] == recommended["skill"]:
            same_target = True
    if action["skill"] != recommended["skill"]:
        comparison = "changed_both" if same_target is False else "changed_skill"
    else:
        comparison = {True:"same", False:"changed_target", None:"unknown"}[same_target]
    return dict(turn=action["turn"], actor=action["actor"], comparison=comparison,
                recommended={k:recommended[k] for k in ("input_id","skill","path","slot_id","unit","scope","skills","diagnostics")
                             if recommended.get(k) is not None},
                actual=dict(skill=action["skill"],command_target=actual),
                evidence=action.get("evidence","live_confirmed"))


def released_actions(events, game):
    actions = []
    for e in events:
        if str((e.get("match") or {}).get("match_id",e.get("match_id"))) != str(game):
            continue
        fact = e.get("training_action")
        if e.get("tier") != "A" or not isinstance(fact,dict):
            continue
        proof = e.get("attention_proof") or {}
        side = fact.get("side") or fact.get("actor_side") or proof.get("actor_side") or e.get("acting_side")
        clock = proof.get("clock") or {}
        number = e.get("turn", fact.get("turn"))
        basis = "turn"
        if type(number) is not int:
            raw = str(clock.get("turn_id") or e.get("turn_id") or "").rsplit("/",1)[-1]
            if raw.isdecimal():
                number, basis = int(raw), "rail_start_frame"
            else:
                # Exporters predating rail clocks only provide a time for the published command.
                t = e.get("time_s")
                if type(t) not in (int,float) or not isfinite(t) or t<0:
                    continue
                number, basis = round(t*1_000_000), "cast_microseconds"
        actions.append(dict(fact,side=side,turn=number,turn_basis=basis,evidence="tier_A",
                            before=(e.get("state") or {}).get("before")))
    return merge_actions([], actions)
