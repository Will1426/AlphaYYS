"""Catalog effect targets and independent confirmation for title-free basic attacks."""
from replay_vision import cjk

SCOPED = {"all_enemies","all_allies","self","none","field"}


def selects_self(row):
    return row.get("selection_scope")=="self" and row.get("effect_scope") in {"all_enemies","all_allies"}


def self_targets(actor,side):
    target={"scope":"self","unit":actor}
    return target,{"mode":"select_self","side":side,"unit":actor}


def refresh_reviewed_options(event, catalog):
    """Replace only catalog-derived choices in cached button observations."""
    def project(rows, owner):
        known = {r["name"]:r for r in catalog.skills.get(owner, ())}
        for button in rows or ():
            for option in button.get("candidates") or [button]:
                row=known.get(option.get("name"), {})
                scope=row.get("scope")
                if row.get("selection_scope") and row.get("effect_scope"):
                    option.update(scope=scope,selection_mode=scope,effect_scope=row["effect_scope"],effect_timing=row.get("effect_timing","on_cast"))
                    camp=(event.get("actor_before") or {}).get("side") or "ally"
                    if selects_self(row):
                        enabled=option.get("status") not in {"disabled","cost_exceeds_orbs"}
                        option["possible_units_from_bars"]=[{"scope":"self","unit":owner}] if enabled else []
                        continue
                    if scope=="enemy":camp="enemy" if camp=="ally" else "ally"
                    option["possible_units_from_bars"]=[{k:s.get(k) for k in ("unit","slot_id")} for s in
                        (event.get("match") or {}).get("slots",()) if s.get("side")==camp and s.get("unit")]
                    continue
                if row.get("scope_evidence")!="reviewed_snapshot_effect" or scope not in SCOPED:
                    continue
                option.update(scope=scope,selection_mode=scope)
                enabled=option.get("status") not in {"disabled","cost_exceeds_orbs"}
                target={"scope":scope}
                if scope=="self":
                    target["unit"]=owner
                option["possible_units_from_bars"]=[target] if enabled else []
    project(event.get("buttons"), (event.get("actor_before") or {}).get("unit") or event.get("actor"))
    project(event.get("retrospective_buttons"),event.get("actor"))
    for owner,buttons in (event.get("pre_turn_alternatives_by_actor") or {}).items():
        project(buttons,owner)


def skill_row(event,catalog):
    return next((r for r in catalog.skills.get(event.get("actor"),()) if r["name"]==event.get("skill")),{})


def selectable_skills(catalog,owners):
    """Union in owner/slot order. A passive with an explicit active cast has a selectable catalog scope."""
    names=[]
    for owner in dict.fromkeys(owners):
        for row in catalog.skills.get(owner,()):
            if (row.get("scope")=="passive" or row.get("availability") in {"summon","passive","granted"}
                    or row.get("kind")=="被动" and not row.get("selection_scope")):
                continue
            if row["name"] not in names:names.append(row["name"])
    return names


def apply_effect_scope(event,scope,rule=None,row=None):
    """Keep the user's selectable unit separate from the recipients of a cast."""
    rule = rule or {}
    row=row or {}
    scope=row.get("selection_scope") or scope
    effect_scope=row.get("effect_scope") or rule.get("primary_effect_scope") or scope
    event["effect_scope"]=effect_scope
    event["effect_timing"]=row.get("effect_timing","on_cast")
    primary=event.get("target") or {}
    if selects_self(row):
        actor=event.get("actor")
        side=event.get("acting_side") or (event.get("actor_before") or {}).get("side")
        if primary and primary.get("scope")!="self":
            event.setdefault("decision_evidence",{})["activation_click"]=primary
        event["target"],event["command_target"]=self_targets(actor,side)
        event["selected_target_side"]=side
        event["effect_target"]={"scope":effect_scope,"timing":event["effect_timing"]}
        event.pop("effect_groups",None)
        return
    if scope in {"ally","enemy"}:
        event["command_target"]=({"mode":"select_unit",**{k:primary.get(k) for k in ("side","unit","slot_id")}}
                                 if primary.get("slot_id") else {"mode":"select_unit","side":None,"unit":None,"slot_id":None})
        if row.get("effect_scope"):
            event["effect_target"]={"scope":effect_scope,"timing":event["effect_timing"]}
    elif scope in SCOPED:
        event["command_target"]={"mode":"no_unit_choice"}
    event.pop("effect_groups",None)
    if scope not in SCOPED:
        return
    if event.get("target"):
        event["decision_evidence"]["activation_click"] = event["target"]
    event["target"] = None
    event["selected_target_side"] = None
    effect_scope = rule.get("primary_effect_scope",scope)
    event["effect_target"] = {"scope":effect_scope,"unit":event["actor"] if effect_scope=="self" else None}
    if rule.get("effect_groups"):
        event["effect_groups"] = rule["effect_groups"]


def basic_button_path(event,row,catalog):
    if not row or row.get("kind") not in {"普攻","basic"} or row.get("slot")!=1:
        return False
    actor, name = event["actor"], row["name"]
    before = event.get("actor_before") or {}
    d = event["decision_evidence"]
    if not actor or before.get("unit")!=actor or d.get("selected_slot")!=1:
        return False
    ev = before.get("evidence") or {}
    if any(v.get("unit") not in {None,actor} for v in ev.values() if isinstance(v,dict)):
        return False
    icons = (d.get("public_skill_art") or {})
    public = icons.get("unit")==actor and len({s["slot"] for s in icons.get("skills",()) if s.get("owner")==actor})>=2
    same = {key for key,v in ev.items() if isinstance(v,dict) and v.get("unit")==actor}
    prior = (before.get("anchor_evidence") in {"native_title","draft_cut_in_and_selected_skill"}
             and len(set(before.get("source_slots",())))>=2 and before.get("source_time_s",float("inf"))<event.get("time_s",0)-.25)
    corroborated = prior or public or len(same)>=2 or "match_rail_and_cut_in" in same
    if not corroborated:
        return False
    buttons = [b for b in d.get("button_geometry",()) if b.get("selected")]
    if len(buttons)!=1 or buttons[0].get("slot")!=1 or buttons[0].get("appearance")!="visible" or buttons[0].get("support_frames",0)<2:
        return False
    target=event.get("target") or {}
    if row["scope"] not in {"ally","enemy"} or row["scope"]!=d.get("ring_side") or row["scope"]!=target.get("side"):
        return False
    if not target.get("xy") or not target.get("unit") or not target.get("slot_id"):
        return False
    competing={cjk(s["name"]) for s in catalog.skills.get(actor,()) if s["name"]!=name}
    return not any(o["text"] in competing for o in d.get("native_titles",()))
