"""Public, level-specific skill declarations. Validation runs before a kit can enter battle."""
from dataclasses import dataclass, fields
from math import isfinite
from urllib.parse import urlsplit

from combat_effects import SCOPES, UNIT_KINDS, Status


@dataclass(frozen=True)
class DeclaredSkill:
    name: str
    slot: int
    kind: str
    scope: str
    cost: int
    effects: tuple
    triggers: tuple
    source: str
    selection_scope: str | None = None
    exclude_selected_kinds: tuple = ()
    unmodeled_notes: str = ""
    requires_stance: str | None = None
    forbidden_stance: str | None = None
    other_only: bool = False
    cooldown: int = 0
    cooldown_mode: str | None = None
    unique_effect: str | None = None
    mechanic: str | None = None
    max_level: bool = False

    @property
    def castable(self):
        return self.kind != "passive" and bool(self.effects)


def _check(test, message):
    if not test:
        raise ValueError(message)


def _number(value, minimum=0):
    return type(value) in (float, int) and isfinite(value) and value >= minimum


def _count(value, minimum=1):
    return type(value) is int and value >= minimum


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _keys(row, required, optional=()):
    _check(isinstance(row, dict), "Expected a dictionary")
    missing = set(required) - row.keys()
    extra = row.keys() - set(required) - set(optional)
    _check(not missing and not extra, f"Missing {sorted(missing)} or unknown {sorted(extra)} fields")


BASES = {"caster_attack", "caster_max_hp", "target_max_hp", "target_attack",
         "caster_lost_hp", "target_lost_hp", "caster_defense", "caster_initial_defense"}
EFFECT_FIELDS = {
    "classic_action": ((), ()),
    "damage": (("multipliers",), ("splash", "splash_multiplier", "basis", "cap_attack",
                                  "true_damage", "pierces_shield", "scale_counter", "spend_counter",
                                  "repeat_counter", "indirect", "ignore_souls", "ignore_target_souls",
                                  "double_shields", "on_hit_status", "on_hit_chance")),
    "heal": ((), ("amount", "basis", "ratio", "selected_ratio")),
    "shield": ((), ("amount", "basis", "ratio", "selected_ratio", "turns", "dispellable", "name", "source_timed")),
    "status": (("status",), ("base_chance", "proc_chance", "passive_link", "source_timed","unique_side")),
    "damage_share": (("fraction",), ()), "reserve": (("name","amount","maximum"), ()),
    "random_hits": (("count","ratio","repeat_factor"), ("independent",)),
    "aura": (("stat","who","value"), ("marked","marked_value","per_missing_hp")),
    "pull": (("fraction",), ()), "push": (("fraction",), ("proc_chance",)),
    "grant_turn": ((), ()), "swap_gauge": ((), ()), "orbs": (("amount",), ()),
    "field": (("name",), ("turns","shield_ratio","uses","expiry_pull")), "stance": (("name",), ("turns","taken_factor")),
    "seal": (("name", "turns"), ("base_chance", "passives", "dispellable","release_if_last","except_species","unique_side")),
    "counter": (("name", "amount", "minimum", "maximum"), ("set","hp_caps")),
    "lose_hp": (("fraction",), ()), "shorten_debuff": (("turns",), ("pull_if_shortened","pull_if_none")),
    "dispel_buff": (("count",), ()),
    "summon": (("name",), ()), "recall": (("name",), ()),
    "tide_mark": ((), ()), "observed_attack": ((), ()),
    "paint_heal": (("ratio", "count"), ()),
    "serpent_form": ((), ()), "usurp": ((), ()), "sword_tick": ((), ()),
    "destroy_mark": ((), ()), "wither": ((), ()),
    "merge_fox": ((), ()), "fox_guard": ((), ()), "switch_masakado": ((), ()),
    "blood_flower": ((), ()), "blood_price": (("fraction",), ()),
    "shadow_lock": ((), ()), "cleanse_black_hp": ((), ()),
    "time_rift": ((), ()), "sword_mark": ((), ()), "armor_bond": ((), ()), "transform": ((), ()),
}
EFFECT_FIELDS["basic"] = EFFECT_FIELDS["damage"]
TARGETS = {"targets", "selected", "self", "turn_actor", "all_allies", "all_enemies", "self_and_lowest_shikigami"}


def _kinds(value):
    _check(isinstance(value, (tuple, list)) and all(k in UNIT_KINDS for k in value), "Invalid unit kinds")


def _effect(row, *, trigger=False, selection=None, scope=None):
    _check(isinstance(row, dict) and row.get("type") in EFFECT_FIELDS, f"Unknown effect {row!r}")
    kind = row["type"]
    required, optional = EFFECT_FIELDS[kind]
    _keys(row, ("type", *required), ("recipient", "below_hp", "mode", "exclude_kinds", "level_source", *optional))
    if "level_source" in row:
        _check(_text(row["level_source"]), "Missing effect level source")
    _kinds(row.get("exclude_kinds", ()))
    _check(row.get("mode") in (None,"duel","pve"), "Invalid game mode")
    recipient = row.get("recipient", "targets")
    _check(recipient in TARGETS, "Invalid recipient")
    _check(recipient != "turn_actor" or trigger, "turn_actor is available only in a trigger")
    _check(recipient != "selected" or selection is not None, "selected requires a selected unit")
    if "below_hp" in row:
        _check(_number(row["below_hp"]) and row["below_hp"] <= 1, "Invalid HP threshold")
    for flag in ("independent", "splash", "true_damage", "pierces_shield", "dispellable", "passives", "set","passive_link","source_timed","unique_side","release_if_last","indirect","ignore_souls","ignore_target_souls","double_shields"):
        if flag in row:
            _check(type(row[flag]) is bool, f"Invalid {flag} flag")
    for key in ("ratio", "selected_ratio", "fraction", "cap_attack", "base_chance", "shield_ratio", "taken_factor"):
        if key in row:
            _check(_number(row[key]), f"Invalid {key}")
    if "proc_chance" in row:
        _check(_number(row["proc_chance"]) and row["proc_chance"] <= 1, "Invalid proc chance")
    if "base_chance" in row:
        _check(row["base_chance"] <= 1, "Invalid probability")
    if "basis" in row:
        _check(row["basis"] in BASES, "Invalid scaling basis")
    for key in ("name", "scale_counter","spend_counter","repeat_counter","except_species"):
        if key in row:
            _check(_text(row[key]), f"Invalid {key}")
    for key in ("turns", "count", "uses"):
        if key in row:
            _check(_count(row[key]), f"Invalid {key}")
    if kind in {"summon", "recall"}:
        _check(row["name"] in {"海原贝戟", "龙胆蓝璃", "别馆私汤", "浮生画影", "胖金"}, "Unknown summon")
    if kind in {"basic", "damage"}:
        _check(("on_hit_status" in row) == ("on_hit_chance" in row), "Per-hit state needs its chance")
        if "on_hit_status" in row:
            _effect(dict(type="status", status=row["on_hit_status"], base_chance=row["on_hit_chance"]))
        ratios = row["multipliers"]
        _check(isinstance(ratios, (tuple, list)) and ratios and all(_number(r) and r > 0 for r in ratios),
               "Expected a sequence of positive hit ratios")
        _check(bool(row.get("splash")) == ("splash_multiplier" in row), "Splash needs its own ratio")
        if row.get("splash"):
            _check(selection == "enemy" and scope == "all_enemies" and recipient == "targets" and not trigger,
                   "Splash requires enemy selection and all_enemies effect scope")
            secondary = row["splash_multiplier"]
            if isinstance(secondary, (tuple, list)):
                _check(len(secondary) == len(ratios) and all(_number(r) for r in secondary), "Invalid splash segments")
            else:
                _check(_number(secondary), "Invalid splash ratio")
    if kind in {"heal", "shield"}:
        _check(("amount" in row) != ("ratio" in row) and ("ratio" in row) == ("basis" in row),
               "Use a fixed amount or basis + ratio")
        if "amount" in row:
            _check(_number(row["amount"]), "Invalid amount")
        if "selected_ratio" in row:
            _check("ratio" in row and selection is not None and not trigger, "selected_ratio requires a selection")
    if kind == "status":
        args = row["status"]
        _keys(args, ("name", "kind", "turns"), {f.name for f in fields(Status)})
        _check(_text(args["name"]), "Status name required")
        for f in fields(Status):
            if type(f.default) is bool and f.name in args:
                _check(type(args[f.name]) is bool, "Invalid status flag")
        Status(**args)
    if "expiry_pull" in row:
        _check("uses" in row and _number(row["expiry_pull"]) and row["expiry_pull"]<=1, "Invalid field expiry")
    if kind == "counter":
        _check(all(type(row[k]) is int for k in ("amount", "minimum", "maximum"))
               and 0 <= row["minimum"] <= row["maximum"], "Invalid counter limits")
        if "hp_caps" in row:
            _check(isinstance(row["hp_caps"],(list,tuple)) and all(isinstance(x,(list,tuple)) and len(x)==2 and
                   _number(x[0]) and x[0]<=1 and _count(x[1]) and row["minimum"]<=x[1]<=row["maximum"]
                   for x in row["hp_caps"]), "Invalid HP-based counter caps")
    if kind == "aura":
        _check(trigger and row["stat"] in {"damage","taken","healing","control_immunity"} and
               row["who"] in {"self","all_allies"} and _number(row["value"]), "Invalid aura")
        _check(("marked" in row)==("marked_value" in row) and _number(row.get("marked_value",0))
               and ("marked" not in row or _text(row["marked"])) and _number(row.get("per_missing_hp",0)), "Invalid aura condition")
    if kind == "swap_gauge":
        _check(not trigger and selection == "ally" and recipient in {"selected", "targets"}
               and (recipient == "selected" or scope == "ally"), "Gauge exchange requires a selected ally")
    if kind == "damage_share":
        _check(not trigger and selection=="enemy" and scope=="all_enemies", "Share requires a primary enemy")
    if kind == "random_hits":
        _check(not trigger and scope=="all_enemies" and _number(row["repeat_factor"]) and row["repeat_factor"]<=1 and row["ratio"]>0, "Invalid random hit sequence")
    if kind == "reserve":
        _check(_count(row["maximum"]) and _count(row["amount"],0), "Invalid team reserve")
    if kind == "orbs":
        _check(type(row["amount"]) is int, "Orb delta must be integral")
    if kind == "lose_hp":
        _check(0 <= row["fraction"] < 1, "Nonlethal current HP cost must be below 1")


def compile_skill(row):
    required = ("name", "slot", "kind", "scope", "cost", "effects", "triggers", "source")
    _keys(row, required, {f.name for f in fields(DeclaredSkill)})
    _check(_text(row["name"]) and _count(row["slot"]) and _count(row["cost"], 0), "Invalid name, slot or cost")
    _check(row["scope"] in SCOPES and row["kind"] in {"basic", "active", "passive"}, "Invalid kind or scope")
    source = row["source"]
    _check(_text(source) and urlsplit(source).scheme in {"http","https"} and urlsplit(source).netloc, "Public source required")
    _check(type(row.get("max_level", False)) is bool, "Invalid skill level")
    if "mechanic" in row:
        _check(row["mechanic"] in {"fox", "dragon", "umbrella", "fish", "bath", "spring", "lance",
               "tide_dream", "tide_recall", "flower", "snow_slash", "painting", "paint_heal", "ghost", "forest_cycle", "forest_hearts", "mountain_wind", "classic_passive"}, "Unknown mechanic")
    selection = row.get("selection_scope")
    _check(selection in {None,"self","ally","enemy","any"} and not (selection and row["scope"] == "field"), "Invalid selection")
    if row["scope"] in {"ally","enemy"}:
        _check(selection in (None,row["scope"],"any"), "Selection conflicts with single recipient")
        selection = row["scope"]
    _kinds(row.get("exclude_selected_kinds", ()))
    _check(not row.get("exclude_selected_kinds") or selection is not None, "Need a unit selection to exclude")
    for key in ("requires_stance", "forbidden_stance", "unmodeled_notes", "unique_effect"):
        if key in row:
            _check(_text(row[key]), f"Invalid {key}")
    _check(type(row.get("other_only",False)) is bool and
           (not row.get("other_only") or selection=="ally"), "other_only requires ally selection")
    _check(_count(row.get("cooldown",0),0) and row.get("cooldown_mode") in (None,"duel","pve"), "Invalid cooldown")
    _check(isinstance(row["effects"],(list,tuple)) and isinstance(row["triggers"],(list,tuple)),
           "Expected effect and trigger lists")
    _check(row["effects"] or row["triggers"] or row.get("unmodeled_notes") or row.get("mechanic"), "Empty skill needs an omission note")
    _check(row["kind"] != "passive" or not row["effects"], "Passives run through triggers")
    has_primary_hit = False
    for effect in row["effects"]:
        _effect(effect, selection=selection, scope=row["scope"])
        if effect["type"] == "damage_share":
            _check(has_primary_hit, "Damage share must follow a hit on the selected target")
        if effect["type"] == "swap_gauge":
            _check(row.get("other_only"), "Gauge exchange requires another ally")
        if effect["type"] in {"basic", "damage"} and effect.get("recipient", "targets") in {"selected", "targets"}:
            has_primary_hit = True
    for hook in row["triggers"]:
        _keys(hook, ("phase","who","effects"), ("unique", "exclude_actor_kinds", "primary_only",
                                              "use_field", "growth", "growth_cap"))
        if "use_field" in hook:
            _check(_text(hook["use_field"]) and hook["phase"]=="after_free_action","Invalid field trigger")
        if "growth" in hook or "growth_cap" in hook:
            _check("use_field" in hook and _number(hook.get("growth")) and _number(hook.get("growth_cap")),
                   "Invalid field trigger growth")
        _check(type(hook.get("primary_only", False)) is bool and
               (not hook.get("primary_only") or hook["phase"] == "after_attack"), "Primary-only needs after_attack")
        _kinds(hook.get("exclude_actor_kinds", ()))
        _check(hook["phase"] in {"battle_start","pre_turn","post_turn","after_hit","after_attack","after_magic","after_free_action"} and
               hook["who"] in {"self","ally","enemy"}, "Invalid trigger")
        _check(hook["phase"] not in {"battle_start","after_hit","after_attack","after_magic"} or hook["who"]=="self", "Invalid trigger owner")
        _check(type(hook.get("unique",False)) is bool and isinstance(hook["effects"],(list,tuple)) and hook["effects"],
               "Invalid trigger payload")
        for effect in hook["effects"]:
            _effect(effect, trigger=True)
    return DeclaredSkill(**{**row, "effects":tuple(row["effects"]), "triggers":tuple(row["triggers"])})

