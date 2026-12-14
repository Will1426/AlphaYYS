"""Read the dressed or stripped account; keep computed loadouts outside the public tree."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re

from optimizer_inventory import load_inventory, readonly, validate_six
from soul_inference import Panel
from shikigami_registry import registry

PLAN_NAME = "TEAM-LOADOUTS.json"
RESERVE_NAME = "CLASSIC-RESERVES.json"
PURE_DAMAGE = re.compile(r"(?:[\u4e00-\u9fff·]*?伤害(?:增加|提升|提高|增)?至[\d.]+%)(?:[，、](?:[\u4e00-\u9fff·]*?伤害(?:增加|提升|提高|增)?至[\d.]+%))*[。；]?$")


def skill_check(code, owned, catalog_rows, name):
    """Join by game skill ID, since the export can put the third skill before the second."""
    rows = list(catalog_rows)
    if not rows and name == "刻世命":
        # shikigami/刻世命.py MAX_LEVEL and the linked source and the 2026-12-09 release give a Lv.5 cap on all three skills.
        rows = [(1, "刻界牌", "攻击100%伤害", '[{"level":5,"effect":"伤害增加至125%"}]'),
                (2, "心界", "", '[{"level":5,"effect":"首次致命保护"}]'),
                (3, "无界拓印", "", '[{"level":5,"effect":"伤害提升"}]')]
    levels = [owned.get(str(code)+str(i)) for i in (1,2,3)]
    if sorted(r[0] for r in rows) != [1,2,3] or None in levels:
        return dict(levels=levels, caps=[], basic="待核验", reason="实际技能或等级上限待核验")
    upgrades = [{int(v["level"]): v["effect"] for v in json.loads(row[3])} for row in rows]
    caps = [max((1,*v.keys())) for v in upgrades]
    description = upgrades[0].get(5, "无 Lv.5 条目")
    warnings = [f"{rows[i][1]} {levels[i]}/{caps[i]}（核心）" for i in (1,2) if levels[i]<caps[i]]
    if levels[0] < caps[0]:
        missing = [v for n,v in upgrades[0].items() if levels[0]<n<=caps[0]]
        change = "仅倍率" if missing and all(PURE_DAMAGE.fullmatch(v.strip()) for v in missing) else "含机制变化"
        warnings.append(f"{rows[0][1]} {levels[0]}/{caps[0]}（普攻{change}）")
    return dict(levels=levels,caps=caps,basic=description,reason="、".join(warnings))


def audit_instances(inventory,catalog,account, *, development=False):
    with readonly(catalog) as db:
        codes = dict(db.execute("SELECT name, CAST(id AS TEXT) FROM shikigami"))
        skills = {}
        for code,ord_,name,effect,levels in db.execute(
                "SELECT character_id,ordinal,name,effect,levels_json FROM skill WHERE ordinal BETWEEN 1 AND 3 ORDER BY ordinal"):
            skills.setdefault(str(code),[]).append((ord_,name,effect,levels))
    with readonly(inventory) as db:
        learned = {}
        for key,code,level in db.execute("SELECT hero_key,game_skill_code,skill_level FROM hero_skill WHERE account_key=?", (account,)):
            learned.setdefault(key,{})[code] = level
        mature = "(level=40 AND rarity_stars=6 AND awakened=1)"
        predicate = "NOT "+mature if development else mature
        rows = db.execute(f"""SELECT hero_key,species_code,catalog_name,level,rarity_stars,awakened
                             FROM hero_instance WHERE account_key=? AND {predicate}
                             ORDER BY catalog_name,hero_key""",(account,)).fetchall()
    audit,unregistered = {},Counter()
    for key,code,name,level,stars,awake in rows:
        if name not in registry.names:
            unregistered[name or f"ID {code}"] += 1
        else:
            audit[key] = dict(species=name,level=level,stars=stars,awake=bool(awake), **skill_check(code,learned.get(key,{}),skills.get(codes.get(name,code),()),name))
    return audit,unregistered


def recommended_pool(path, catalog, account, plan=None):
    path = Path(path)
    file = Path(plan) if plan is not None else path.parent.parent / "results" / "soul-optimizer" / PLAN_NAME
    if not file.is_file() or not Path(catalog).is_file():
        return ()
    saved = json.loads(file.read_text("utf-8-sig"))
    with readonly(path) as db:
        stamp = db.execute("SELECT selected_data_sha256 FROM inventory_snapshot WHERE account_key=?",(account,)).fetchone()
    if not stamp or saved.get("account") != account or saved.get("snapshot") != stamp[0]:
        return ()
    inv = load_inventory(path,catalog,account,registered_only=True)
    items = {g.key:g for g in inv.items if g.stars==6 and g.level==15 and not g.garbage}
    heroes = {h.key:h for h in inv.pool}
    result,used,picked = [],set(),set()
    main=saved.get("main",[])
    if len(set(main))!=len(main):
        raise ValueError("整队配装含重复的主力实例")
    rows = list(saved["outfits"])
    reserve_file = file.with_name(RESERVE_NAME)
    if saved.get('version', 1) < 3 and reserve_file.is_file():
        from draft_benchmarks import digest
        reserves = json.loads(reserve_file.read_text("utf-8-sig"))
        if (reserves.get("snapshot") == stamp[0] and reserves.get("account") == account
                and reserves.get("baseline") == digest(rows)):
            rows.extend(reserves["outfits"])
    for row in rows:
        key = row["hero"]
        six = [items[k] for k in row["pieces"]]
        validate_six(six)
        if key in picked or any(g.key in used for g in six):
            raise ValueError("推荐配装重复使用实例或御魂")
        picked.add(key)
        used.update(g.key for g in six)
        soul = next((s for s,n in Counter(g.name for g in six).items() if n>=4 and s in inv.bonuses),"散件")
        result.append(replace(heroes[key],soul=soul,panel=inv.bases[key].panel(six,inv.bonuses),
                              planned_seat=main.index(key) if key in main else None))
    if not set(main).issubset(picked):raise ValueError("整队配装缺少主力实例")
    if saved.get('version', 1) >= 3:
        return tuple(result)
    for key, hero in heroes.items():
        if key in picked:
            continue
        six = inv.worn[key]
        if len(six) == 6 and all(g.key not in used for g in six):
            result.append(hero)
        else:
            # Planned items may already belong to another unit. Expose a labelled naked
            # panel until a compatible outfit is available, including after a registry update.
            result.append(replace(hero, soul="待配御魂", panel=Panel(*inv.bases[key].naked)))
    return tuple(sorted(result,key=lambda h:main.index(h.key) if h.key in main else len(main)))
