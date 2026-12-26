from math import isfinite
SIDES = ("ally", "enemy")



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
