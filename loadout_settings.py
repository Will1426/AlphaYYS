"""Per-species controls and wear order for a previously screened roster."""
from math import isfinite
from pathlib import Path

from ladder_profiles import PROFILES
from strategy_local import document, exclusive, readonly, save_json


OVERRIDES = Path("private/loadout_overrides.json")


def set_options(catalog=None):
    from combat_souls import SOUL_IDS
    names=set(SOUL_IDS)
    if catalog and Path(catalog).is_file():
        with readonly(catalog) as db:
            if {"name","kind","effect_pieces"} <= {r[1] for r in db.execute("PRAGMA table_info(soul)")}:
                names.update(r[0] for r in db.execute("SELECT name FROM soul WHERE kind='御魂' AND effect_pieces=4"))
    return tuple(sorted(names))


def validate(raw, catalog=None):
    sets=set_options(catalog)
    if not isinstance(raw, dict):
        raise ValueError("配装微调应为按式神名称索引的设置")
    checked = {}
    for name, row in raw.items():
        if name not in PROFILES or not isinstance(row, dict) or set(row) - {"enabled", "set", "min_speed"}:
            raise ValueError(f"未知式神或配装字段 · {name}")
        enabled, preferred, speed = row.get("enabled", True), row.get("set"), row.get("min_speed", 0)
        if type(enabled) is not bool or (preferred is not None and preferred not in (*sets, "散件")):
            raise ValueError(f"{name} 的启用状态或四件套无效")
        if type(speed) not in (int, float) or not isfinite(speed) or speed < 0:
            raise ValueError(f"{name} 的最低速度必须是非负有限数")
        item = {}
        if not enabled: item["enabled"] = False
        if preferred: item["set"] = preferred
        if speed: item["min_speed"] = float(speed)
        if item: checked[name] = item
    return checked


def save_override(root, name, row):
    path = Path(root)/OVERRIDES
    with exclusive(path.with_suffix(".lock")) as owner:
        if not owner:
            raise ValueError("另一窗口正在保存配装微调")
        save_json(path, validate({**document(path), name:row}, Path(root)/"data/onmyoji.sqlite"))


def equip_order(roster, starters, audit):
    """Preserve each species' earliest slot; the best developed copy takes it."""
    ordered = list(dict.fromkeys([*starters, *roster]))
    groups = {}
    for key in ordered:
        groups.setdefault(audit[key]["species"], []).append(key)
    remap = {}
    for keys in groups.values():
        developed = sorted(keys, key=lambda k:tuple(-(v or 0) for v in audit[k]["levels"]))
        remap.update(zip(keys,developed))
    main = [remap[k] for k in starters]
    rest = [remap[k] for k in ordered if remap[k] not in main]
    rest.sort(key=lambda k:audit[k]["species"]!="阎魔")
    return main, [*main,*rest], remap
