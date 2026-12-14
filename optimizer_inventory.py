"""Read-only gear accounting for private exports. All rates use fractions."""
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import astuple, dataclass
from math import isclose, isfinite
from pathlib import Path
import sqlite3

from import_inventory import SUPPORT_SETS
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


PANEL_EPS = 1e-7
PANEL_KEYS = ("hp", "attack", "defense", "speed", "crit_rate", "crit_damage_bonus")


class PanelMismatch(ValueError):
    """One unreliable instance, separate from errors affecting the whole inventory."""


def _whole(value):
    return isclose(value, round(value), rel_tol=0., abs_tol=PANEL_EPS)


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
        if name in SUPPORT_SETS and n == 6:
            raise PanelMismatch(f"{name}六件套加成尚未核验")
        if name in bonuses and n >= 2:
            stat, value = bonuses[name]
            result[stat] += value * (1 + int(n == 6))
    return result


@dataclass(frozen=True)
class Intrinsic:
    base: tuple  # precise HP, ATK, DEF before any percentage additions
    naked: tuple  # eight gear-free stats, with awakening included

    @classmethod
    def from_export(cls, breakdown, equipped, public, *, levelled=True, totals=None):
        """Recover an instance from independent item lines and exported components.

        The precise base is versioned by the snapshot. A rounded directory entry
        can corroborate an innate bonus but must not override a newer base.
        """
        bases, naked = [], []
        reference = astuple(public) if public is not None and levelled else None
        for i, stat in enumerate(PANEL_KEYS):
            base, flat, rate = map(float, breakdown[stat])
            label = STAT_NAMES[STATS[i]]
            if i < 3:
                bases.append(base)
                if base <= 0:
                    raise PanelMismatch(f"{label}基础值无效")
                extra = rate - equipped.get(stat + "_rate", 0.)
                fixed = flat - equipped.get(STATS[i], 0.)
                if levelled:
                    # A lost flat line must never become an innate attribute.
                    if abs(fixed) > PANEL_EPS:
                        raise PanelMismatch(f"{label}固定值与穿戴词条相差 {fixed:.5g}")
                    fixed = 0.
                    # Noise from a missing fractional roll must not turn into
                    # an awakening bonus. Check non-integral rates independently.
                    rounded = reference and abs(base * (1 + extra) - reference[i]) <= (2., .51, .51)[i]
                    if extra < -PANEL_EPS or not (rounded or _whole(extra * 100)):
                        raise PanelMismatch(f"{label}加成与穿戴词条或套装不符")
                    if abs(extra) < 1e-12:
                        extra = 0.
                # Innate and equipment percentages share a denominator.
                value = base * (1 + extra) + fixed
            else:
                initial = base + int(i == 5)
                extra = base * rate + flat - equipped.get(STATS[i], 0.)
                value = initial + extra
                if levelled and abs(extra) > PANEL_EPS:
                    if extra < 0 or not (reference and isclose(value, reference[i], abs_tol=PANEL_EPS)):
                        raise PanelMismatch(f"{label}额外加成无法从面板和御魂独立核对")
                elif abs(extra) <= PANEL_EPS:
                    value = initial
            naked.append(value)
        # Hit and resist have no independent breakdown. Prefer a naked copy
        # or the catalog. Without either, only a zero remainder is unambiguous.
        for i in (6, 7):
            if public is not None:
                naked.append(getattr(public, FIELDS[i]))
            elif totals and abs(getattr(totals, FIELDS[i]) - equipped.get(STATS[i], 0.)) <= PANEL_EPS:
                naked.append(0.)
            else:
                raise PanelMismatch(f"{STAT_NAMES[STATS[i]]}缺少可核验的基础值")
        return cls(tuple(bases), tuple(naked))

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
    warnings: tuple = ()

    def eligible(self, team, mode):
        if mode not in ("A", "B"):
            raise ValueError("未知搜索模式")
        return tuple(g for g in self.items if not g.garbage and (mode == "A" or g.owner is None or g.owner in team))


def load_inventory(path, catalog, account=None, *, registered_only=False):
    warnings, rejected = [], set()

    def reject(key, species, reason):
        rejected.add(key)
        warnings.append(f"{species} · {reason}，已跳过该实例及其现装")

    pool = inventory_lineup_pool(path, account=account, physical=True, registered_only=registered_only,
                                 on_invalid=reject if registered_only else None)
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
        unknown = {r[0] for r in db.execute(
            "SELECT soul_key FROM soul WHERE account_key=? AND catalog_name IS NULL", (account,))}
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
        groups, rows, totals = defaultdict(list), defaultdict(dict), defaultdict(dict)
        for item in items:
            if item.owner is not None:
                groups[item.owner].append(item)
        for key, stat, base, flat, rate, total in db.execute(
                "SELECT hero_key,stat_type,base_value,flat_add,rate_add_fraction,total_value FROM hero_panel WHERE account_key=?", (account,)):
            rows[key][stat] = (base, flat, rate)
            totals[key][stat] = total
    # Validate each instance separately. A partial set is a valid current
    # outfit, and an unworn copy is a better reference than a rounded catalog.
    for hero in pool:
        for i, field in enumerate(PANEL_KEYS):
            base, flat, rate = map(float, rows[hero.key][field])
            expected = float(totals[hero.key][field])
            actual = base * (1 + rate) + flat
            if (not isfinite(actual) or not isclose(actual, expected, rel_tol=0., abs_tol=PANEL_EPS)
                    or (i < 3 and base <= 0)):
                reason = f"{STAT_NAMES[STATS[i]]}分项与导出总值不符"
                if not registered_only:
                    raise ValueError(f"现装面板校验失败：{hero.species}的{reason}")
                reject(hero.key, hero.species, reason)
                break
    pool = tuple(h for h in pool if h.key not in rejected)
    bare = {h.species: h.panel for h in pool if not groups[h.key] and levelled[h.key]}
    worn, bases = {}, {}
    errors = dict.fromkeys(FIELDS, 0.)
    for hero in pool:
        gear = tuple(groups[hero.key])
        try:
            if not gear:
                raw = tuple(float(rows[hero.key][f][0]) for f in FIELDS[:3])
                intrinsic = Intrinsic(raw, astuple(hero.panel))
            else:
                stats = stat_sum(gear, bonuses)
                reference = bare.get(hero.species)
                if reference is None and (not registered_only or hero.species in known):
                    reference = catalog_panel(hero.species, catalog)
                intrinsic = Intrinsic.from_export(rows[hero.key], stats, reference,
                                                  levelled=levelled[hero.key], totals=hero.panel)
                values = [a+b for a,b in zip(intrinsic.naked, intrinsic.contribution(stats))]
                values[4] = min(1., values[4])
                diffs = {}
                for i, (actual, expected) in enumerate(zip(values, astuple(hero.panel))):
                    if not isclose(actual, expected, rel_tol=0., abs_tol=PANEL_EPS):
                        label = STAT_NAMES[STATS[i]]
                        raise PanelMismatch(f"{label}不符（重算 {actual:.6g}，导出 {expected:.6g}）")
                    diffs[FIELDS[i]] = abs(actual - expected)
                for field, diff in diffs.items():
                    errors[field] = max(errors[field], diff)
        except PanelMismatch as exc:
            if not registered_only:
                raise ValueError(f"现装面板校验失败：{hero.species}的{exc}，请核对套装和词条。") from exc
            reject(hero.key, hero.species, str(exc))
            continue
        bases[hero.key], worn[hero.key] = intrinsic, gear
        owner_names[hero.key] = hero.label

    # Candidate membership is determined by the item itself, regardless of
    # who wore it. Quarantine inconsistent lines and unsupported full sets.
    eligible = [g for g in items if not g.garbage and g.owner not in rejected]
    if registered_only:
        slots = defaultdict(set)
        missing = 0
        for g in eligible:
            if g.stars == 6 and g.level == 15:
                if g.key in unknown:
                    missing += 1
                elif g.name in SUPPORT_SETS:
                    slots[g.name].add(g.slot)
        withheld = {name for name, occupied in slots.items() if len(occupied) == 6}
        if missing:
            warnings.append(f"未适配套装的满级御魂 {missing} 件，已排除")
        for name in sorted(withheld):
            warnings.append(f"{name}可组成六件套，加成尚未核验，已排除该套装")
        eligible = [g for g in eligible if g.key not in unknown and g.name not in withheld]
    return Inventory(tuple(eligible), tuple(h for h in pool if h.key in bases),
                     worn, bases, owner_names, bonuses, errors, tuple(warnings))
