"""Read-only gear accounting for private exports. All rates use fractions."""
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import astuple, dataclass
from math import isclose
from pathlib import Path
import sqlite3

from match_loadouts import inventory_lineup_pool, snapshot_account
from soul_inference import Panel, catalog_panel

FIELDS = ("hp", "attack", "defense", "speed", "crit", "crit_damage", "effect_hit", "effect_resist")
STATS = ("hp_flat", "attack_flat", "defense_flat", "speed", "crit_rate", "crit_damage", "effect_hit", "effect_resist")
PAIR_TEXT = {"攻击加成15%": ("attack_rate", .15), "效果命中15%": ("effect_hit", .15),
             "效果抵抗15%": ("effect_resist", .15), "暴击15%": ("crit_rate", .15),
             "暴击伤害20%": ("crit_damage", .20), "生命加成15%": ("hp_rate", .15),
             "防御加成30%": ("defense_rate", .30)}
STAT_NAMES = dict(zip(STATS, ("生命", "攻击", "防御", "速度", "暴击", "暴击伤害", "效果命中", "效果抵抗")))
STAT_NAMES.update(hp_rate="生命加成", attack_rate="攻击加成", defense_rate="防御加成")


def readonly(path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


@dataclass(frozen=True)
class Item:
    account: str
    key: str
    name: str
    slot: int
    level: int
    stars: int
    owner: str | None
    lines: tuple  # kind, stat, unit, original decimal display value

    garbage: bool = False

    @property
    def identity(self):
        return self.account, self.key


def validate_six(items):
    if (sorted(g.slot for g in items) != [1, 2, 3, 4, 5, 6]
            or len({g.account for g in items}) != 1 or len({g.identity for g in items}) != 6):
        raise ValueError("配装须为同账号六个不同槽位的实体御魂")


def stat_sum(items, bonuses):
    result = Counter()
    for item in items:
        for _, stat, _, value in item.lines:
            result[stat] += float(value)
    for name, n in Counter(g.name for g in items).items():
        if name in bonuses and n >= 2:
            stat, value = bonuses[name]
            result[stat] += value * (1 + int(n == 6))
    return result


@dataclass(frozen=True)
class Intrinsic:
    base: tuple  # precise HP, ATK, DEF before any percentage additions
    naked: tuple  # eight gear-free stats, with awakening included

    @classmethod
    def from_export(cls, breakdown, equipped, public, *, levelled=True):
        rows = breakdown
        naked, bases = [], []
        for i, stat in enumerate(("hp", "attack", "defense", "speed", "crit_rate", "crit_damage_bonus")):
            base, flat, rate = map(float, rows[stat])
            if i < 3:
                bases.append(base)
                innate_rate = rate - equipped[stat + "_rate"]
                innate_flat = flat - equipped[STATS[i]]
                recovered = base * (1 + innate_rate) + innate_flat
                if levelled:
                    published = (public.hp, public.attack, public.defense)[i]
                    # Wiki display values are rounded (HP can differ by <2 points).
                    # When the precise export base already includes awakening, do not
                    # absorb a missing equipment line into a fictitious naked bonus.
                    tolerance = (2., .51, .51)[i]
                    if abs(base-published) <= tolerance:
                        recovered = base
                    elif abs(recovered-published) > tolerance:
                        raise ValueError(f"觉醒裸值与目录冲突：{stat}，请检查词条/两件套")
                naked.append(recovered)
            else:
                recovered = base * (1 + rate) + flat - equipped[STATS[i]] + int(i == 5)
                naked.append((public.speed, public.crit, public.crit_damage)[i-3] if levelled else recovered)
        # The export provides no naked/flat columns for hit or resistance. These
        # innate stats come independently from the catalog, including SP passives.
        return cls(tuple(bases), tuple(naked) + (public.effect_hit, public.effect_resist))

    def contribution(self, stats):
        return tuple(stats.get(s, 0.) + (self.base[i] * stats.get(FIELDS[i] + "_rate", 0.) if i < 3 else 0.)
                     for i, s in enumerate(STATS))

    def panel(self, items, bonuses):
        validate_six(items)
        values = [a+b for a, b in zip(self.naked, self.contribution(stat_sum(items, bonuses)))]
        values[4] = min(1., values[4])
        return Panel(*values)


@dataclass
class Inventory:
    items: tuple
    pool: tuple
    worn: dict
    bases: dict
    owners: dict
    bonuses: dict
    errors: dict

    def eligible(self, team, mode):
        if mode not in ("A", "B"):
            raise ValueError("未知搜索模式")
        return tuple(g for g in self.items if not g.garbage and (mode == "A" or g.owner is None or g.owner in team))


def load_inventory(path, catalog, account=None, *, registered_only=False):
    pool = inventory_lineup_pool(path, account=account, physical=True, registered_only=registered_only)
    with readonly(catalog) as db:
        if registered_only:
            known = {r[0] for r in db.execute("SELECT name FROM decision_unit")}
        bonuses = {name: PAIR_TEXT[text] for name, text in db.execute(
            "SELECT name,suit_text FROM soul WHERE kind='御魂' AND effect_pieces=4")}
    with readonly(path) as db:
        account = snapshot_account(db, account)
        hero_rows = db.execute("SELECT hero_key,catalog_name,level,awakened FROM hero_instance WHERE account_key=?", (account,)).fetchall()
        owner_names = {k: name for k, name, _, _ in hero_rows}
        levelled = {k: level == 40 and bool(awake) for k, _, level, awake in hero_rows}
        lines = defaultdict(list)
        for key, kind, stat, unit, value in db.execute(
                "SELECT soul_key,kind,stat_type,unit,value FROM soul_stat WHERE account_key=? ORDER BY soul_key,source_ordinal", (account,)):
            if stat not in STAT_NAMES or unit not in {"points", "fraction"}:
                raise ValueError(f"未知御魂属性 {stat}/{unit}")
            lines[key].append((kind, stat, unit, str(value)))
        flag = "s.garbage" if any(r[1] == "garbage" for r in db.execute("PRAGMA table_info(soul)")) else "0"
        items = tuple(Item(account, k, name or code, slot, level, stars, owner, tuple(lines[k]), bool(garbage))
                      for k, name, code, slot, level, stars, owner, garbage in db.execute(
                          f"""SELECT s.soul_key,s.catalog_name,s.set_code,s.slot,s.level,s.stars,e.hero_key,{flag}
                             FROM soul s LEFT JOIN equipment e USING(account_key,soul_key)
                             WHERE s.account_key=? ORDER BY s.slot,s.soul_key""", (account,)))
        if len({s.identity for s in items}) != len(items):
            raise ValueError("同一御魂出现在多个穿戴位置")
        groups, rows = defaultdict(list), defaultdict(dict)
        for item in items:
            if item.owner is not None:
                groups[item.owner].append(item)
        for key, stat, base, flat, rate in db.execute(
                "SELECT hero_key,stat_type,base_value,flat_add,rate_add_fraction FROM hero_panel WHERE account_key=?", (account,)):
            rows[key][stat] = (base, flat, rate)
    if registered_only:
        # Already bare units have an exact exported panel. Only subtracting a
        # worn kit needs independent published stats for verification.
        pool = tuple(h for h in pool if not groups[h.key] or h.species in known)
    worn, bases = {}, {}
    errors = dict.fromkeys(FIELDS, 0.)
    for hero in pool:
        six = tuple(groups[hero.key])
        if not six:
            intrinsic = Intrinsic(tuple(float(rows[hero.key][f][0]) for f in FIELDS[:3]), astuple(hero.panel))
            bases[hero.key], worn[hero.key] = intrinsic, ()
            continue
        intrinsic = Intrinsic.from_export(rows[hero.key], stat_sum(six, bonuses), catalog_panel(hero.species, catalog), levelled=levelled[hero.key])
        values = [a+b for a,b in zip(intrinsic.naked,intrinsic.contribution(stat_sum(six,bonuses)))]
        values[4] = min(1.,values[4])
        panel = Panel(*values)
        for field, actual, expected in zip(FIELDS, astuple(panel), astuple(hero.panel)):
            errors[field] = max(errors[field], abs(actual - expected))
            if not isclose(actual, expected, rel_tol=0., abs_tol=1e-7):
                raise ValueError(f"现装面板校验失败：{hero.species} {field} {actual} / {expected}")
        worn[hero.key], bases[hero.key] = six, intrinsic
        owner_names[hero.key] = hero.label
    return Inventory(tuple(g for g in items if not g.garbage), pool, worn, bases, owner_names, bonuses, errors)
