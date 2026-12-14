"""Finite Bayesian loadout inference from normalized, attributed screen observations.

Example (call opening_orbs/opening_shield only for independently attributed opening frames):

    rolls = inventory_rolls()  # read-only; inventory_rolls(None) selects public-only priors
    names = ("匣中少女", "镰鼬")
    banks = {n: generate_particles(catalog_panel(n), profile=rolls, seed=i) for i,n in enumerate(names)}
    match = SoulInference(banks, catalog_panel("晴明"), roster=names, use_role_priors=True)
    match.opening_orbs(7)
    match.opening_shield(.13, sigma=.006)
    match.observe_gauge("镰鼬", 247, GaugeWindow(0,.9), GaugeWindow(0,.83))
    match.observe_equipped_soul("镰鼬", "招财猫", confidence=.95)
    match.top_souls("镰鼬", 3), match.sample_enemy_team(Random(12))["镰鼬"].panel

Probabilities are conditional on the finite ordinary-gear proposal and explicit nuisance
priors, not measured ladder frequencies. HP drops identify HP*(300+DEF); HP and DEF
separately depend on the legal-gear prior. Give each independent screen event once.
The scale for layer l is M_damage * judgment_multiplier(l) / M_HP. Hidden layers,
unreadable critical labels, damage through a changing shield and confounded triggers
can be skipped without discarding the rest of the battle.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from itertools import groupby, islice, product
from math import exp, inf, isfinite, log, sqrt
from pathlib import Path
from random import Random
import sqlite3
from statistics import NormalDist

import numpy as np

from combat_souls import (BONUS_PER_REMAINING_ORB, CLAM_MAX_HP_RATIO, FIRE_SPIRIT_ORBS,
                          FORTUNE_CHANCE, FORTUNE_ORBS, GUARD_CHANCE, SHADOW_BONUS,
                          SHADOW_HP_THRESHOLD, SOUL_IDS)


ROOT = Path(__file__).resolve().parent
PUBLIC_DB = ROOT / "data" / "onmyoji.sqlite"
PRIVATE_DB = ROOT / "private" / "inventory.sqlite"
# Six-star +15 mains: Soul/Stars and distinct main rows in inventory.sqlite.
# Percent/speed roll ranges: https://www.sohu.com/a/226811782_483454
# Flat roll point ranges are community defaults, not precise server endpoints:
# https://baike.baidu.com/item/御魂/20282225 . Main stats / legal slots:
# https://onmyoji.fandom.com/wiki/Soul/Stars and https://onmyoji.fandom.com/wiki/Soul
MAIN = {"attack_flat": 486, "defense_flat": 104, "hp_flat": 2052, "speed": 57,
        "attack_rate": .55, "defense_rate": .55, "hp_rate": .55, "crit_rate": .55,
        "crit_damage": .89, "effect_hit": .55, "effect_resist": .55}
RATES = ("attack_rate", "defense_rate", "hp_rate")
SLOTS = (("attack_flat",), (*RATES, "speed"), ("defense_flat",),
         (*RATES, "effect_hit", "effect_resist"), ("hp_flat",), (*RATES, "crit_rate", "crit_damage"))
PUBLIC_ROLL = {"attack_flat": (24., 30.), "defense_flat": (4., 5.), "hp_flat": (92., 115.),
               "speed": (2.4, 3.), **dict.fromkeys((*RATES, "crit_rate"), (.024, .030)),
               **dict.fromkeys(("crit_damage", "effect_hit", "effect_resist"), (.032, .040))}
# Four of the same set activate one two-piece bonus; six activate it twice.
# https://onmyoji.fandom.com/zh/wiki/御魂 ; named bonuses: data/onmyoji.sqlite:soul.suit_text
TWO_PIECE = {"火灵": ("effect_hit", .15), "招财猫": ("defense_rate", .30),
             "蚌精": ("effect_hit", .15), "薙魂": ("hp_rate", .15), "共潜": ("effect_resist", .15),
             "破势": ("crit_rate", .15), "狂骨": ("attack_rate", .15), "青女房": ("crit_rate", .15),
             "地藏像": ("hp_rate", .15), "三味": ("crit_rate", .15), "骰子鬼": ("effect_resist", .15),
             "蝠翼": ("attack_rate", .15), "雪幽魂": ("defense_rate", .30), "魅妖": ("defense_rate", .30)}

# Additional two-piece bonuses used by constrained public lineups (catalog soul.suit_text).
# Keep the unconstrained inference proposal and its seeded samples unchanged.
LINEUP_PAIR_BONUS = {**TWO_PIECE, "隐念": ("attack_rate", .15), "油赤子": ("effect_hit", .15),
                     "伤魂鸟": ("crit_rate", .15), "钟灵": ("hp_rate", .15), "轮入道": ("attack_rate", .15),
                     "返魂香": ("effect_resist",.15), "日女巳时": ("defense_rate",.30),
                     "应声虫": ("crit_rate",.15), "木魅": ("defense_rate",.30),
                     "海月火玉": ("crit_rate",.15), "针女": ("crit_rate",.15)}
SCATTER, OTHER = "散件", "其他四件套"
SOULS = (SCATTER, *SOUL_IDS, OTHER)


def _unit(stat):
    return "points" if stat.endswith("_flat") or stat in {"hp", "attack", "defense", "speed"} else "fraction"


def _db(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


@dataclass(frozen=True, slots=True)
class Panel:
    hp: float
    attack: float
    defense: float
    speed: float
    crit: float = 0.
    crit_damage: float = 1.5
    effect_hit: float = 0.
    effect_resist: float = 0.

    def __post_init__(self):
        values = (self.hp, self.attack, self.defense, self.speed, self.crit, self.crit_damage,
                  self.effect_hit, self.effect_resist)
        if (not all(isfinite(x) and x >= 0 for x in values) or self.hp == 0 or self.speed == 0
                or self.crit > 1 or self.crit_damage == 0):
            raise ValueError("Invalid panel values or units")

    @property
    def bulk(self):
        return self.hp * (300 + self.defense)


def catalog_panel(name, path=PUBLIC_DB):
    """Levelled base or ruler, as published in the selected decision_unit snapshot."""
    with closing(_db(path)) as db:
        row = db.execute("SELECT hp,atk,def,spd,cri,crid,efh,efr FROM decision_unit WHERE name=?",
                         (name,)).fetchone()
    if not row or any(x is None for x in row):
        raise ValueError(f"Missing complete catalog panel: {name}")
    return Panel(*row)


def inventory_panel(hero_key, path=PRIVATE_DB, *, account_key=None):
    """Read one own, equipped hero. The exporter stores critical damage ABOVE 100%."""
    sql = "SELECT account_key,stat_type,unit,total_value FROM hero_panel WHERE hero_key=?"
    args = [hero_key]
    if account_key is not None:
        sql += " AND account_key=?"
        args.append(account_key)
    with closing(_db(path)) as db:
        rows = db.execute(sql, args).fetchall()
    fields = ("hp", "attack", "defense", "speed", "crit_rate", "crit_damage_bonus", "effect_hit", "effect_resist")
    if len({r[0] for r in rows}) != 1 or Counter(r[1] for r in rows) != Counter(fields):
        raise ValueError("Select one complete, unambiguous own hero panel")
    if any(unit != _unit(stat) or value is None for _, stat, unit, value in rows):
        raise ValueError("Unknown panel unit or missing value")
    values = {stat: float(value) for _, stat, _, value in rows}
    values["crit_rate"] = min(values["crit_rate"], 1.)
    values["crit_damage_bonus"] += 1
    return Panel(*(values[stat] for stat in fields))


@dataclass
class RollStats:
    # count=0 gives one actual roll; an upgraded line only identifies its per-hand mean.
    singles: list[float] = field(default_factory=list)
    means: list[float] = field(default_factory=list)

    @property
    def observed_range(self):
        return (min(self.singles), max(self.singles)) if self.singles else None

    @property
    def mean_range(self):
        return (min(self.means), max(self.means)) if self.means else None


@dataclass
class RollProfile:
    by_slot: dict = field(default_factory=dict)
    pooled: dict = field(default_factory=dict)
    eligible_souls: int = 0
    unknown_initial: int = 0
    used_rows: int = 0
    used_souls: int = 0
    inferred_initial: Counter = field(default_factory=Counter)

    def draw(self, stat, slot, rng):
        group = self.by_slot.get((slot, stat))
        if not group or not group.singles:
            group = self.pooled.get(stat)
        # Empirical prior with theoretical support. A small private sample is not a hard bound.
        if group and group.singles and rng.random() < len(group.singles) / (len(group.singles) + 10):
            return rng.choice(group.singles)
        return rng.uniform(*PUBLIC_ROLL[stat])


def inventory_rolls(path=PRIVATE_DB):
    """Read ordinary six-star +15 lines. Recover unknown starts only from complete legal pieces."""
    result = RollProfile()
    if path is None or not Path(path).exists():
        return result
    with closing(_db(path)) as db:
        db.execute("BEGIN")
        result.eligible_souls, result.unknown_initial = db.execute("""
            SELECT COUNT(*), COUNT(*) - COUNT(initial_substat_count)
            FROM soul WHERE stars=6 AND level=15 AND slot BETWEEN 1 AND 6""").fetchone()
        rows = db.execute("""
            SELECT s.account_key, s.soul_key, s.slot, s.initial_substat_count,
                   st.stat_type, st.unit, st.value, st.enhancement_count
            FROM soul AS s JOIN soul_stat AS st USING(account_key,soul_key)
            WHERE s.stars=6 AND s.level=15 AND s.slot BETWEEN 1 AND 6 AND st.kind='sub'
              AND (s.initial_substat_count IS NULL OR s.initial_substat_count IN (3,4))
            ORDER BY s.account_key, s.soul_key""")
        for (_, _, slot, initial), piece_rows in groupby(rows, key=lambda row: row[:4]):
            raw_lines = list(piece_rows)
            valid = []
            for _, _, _, _, stat, unit, raw, count in raw_lines:
                if stat not in PUBLIC_ROLL or unit != _unit(stat) or type(count) is not int or not 0 <= count <= 5:
                    continue
                try:
                    value = float(raw)
                except (TypeError, ValueError, OverflowError):
                    continue
                if isfinite(value) and value > 0:
                    valid.append((stat, value, count))
            if initial is None:
                if len(raw_lines) != 4 or len({stat for stat, _, _ in valid}) != 4:
                    continue
                initial = {5: 4, 4: 3}.get(sum(count for _, _, count in valid))
                if initial is None:
                    continue
                result.inferred_initial[initial] += 1
            if valid:
                result.used_souls += 1
            for stat, value, upgrades in valid:
                for group, key in ((result.by_slot, (slot, stat)), (result.pooled, stat)):
                    summary = group.setdefault(key, RollStats())
                    summary.means.append(value / (1 + upgrades))
                    if upgrades == 0:
                        summary.singles.append(value)
                result.used_rows += 1
    return result


@dataclass(frozen=True, slots=True)
class Piece:
    slot: int
    main: str
    initial: tuple[str, ...]
    upgrades: tuple[str, ...]
    totals: tuple[tuple[str, float], ...]

    def __post_init__(self):
        if self.slot not in range(1, 7) or self.main not in SLOTS[self.slot - 1]:
            raise ValueError("Invalid slot/main combination")
        kinds = set(self.initial + self.upgrades)
        if (len(self.initial) not in (3, 4) or len(set(self.initial)) != len(self.initial)
                or len(self.upgrades) != 5 or len(kinds) > 4 or not kinds <= PUBLIC_ROLL.keys()
                or len(self.totals) != len(kinds) or dict(self.totals).keys() != kinds
                or any(not isfinite(x) or x <= 0 for _, x in self.totals)):
            raise ValueError("Illegal initial/upgrade budget or substat total")


@dataclass(frozen=True, slots=True)
class Particle:
    base: Panel
    panel: Panel
    soul: str
    pieces: tuple[Piece, ...]
    sets: tuple[str, ...]
    speed_rolls: int
    sub_rolls: int
    hp_scale: float = 1.

    @property
    def equipment_panel(self):
        """The simulator applies its rank multiplier to this out-of-battle panel."""
        return self.panel if self.hp_scale == 1. else replace(self.panel, hp=self.panel.hp / self.hp_scale)

    def for_duel(self, hp_scale):
        return replace(self, panel=replace(self.panel, hp=self.equipment_panel.hp * hp_scale), hp_scale=hp_scale)

    @property
    def mains(self):
        return tuple(self.pieces[i].main for i in (1, 3, 5))


def equip(base, pieces, sets):
    """Compose a panel from six auditable pieces. Main and sub speed may coexist."""
    pieces, sets = tuple(pieces), tuple(sets)
    if tuple(p.slot for p in pieces) != (1, 2, 3, 4, 5, 6) or len(sets) != 6:
        raise ValueError("Supply one piece and set per slot, in slot order")
    stats, counts = Counter(), Counter()
    for piece in pieces:
        stats[piece.main] += MAIN[piece.main]
        stats.update(dict(piece.totals))
        counts.update(piece.initial + piece.upgrades)
    four = SCATTER
    for name, n in Counter(sets).items():
        stat, bonus = LINEUP_PAIR_BONUS[name]
        stats[stat] += bonus * (int(n >= 2) + int(n == 6))
        if n >= 4:
            four = name if name in SOUL_IDS else OTHER
    def total(stat):
        return getattr(base, stat) * (1 + stats[stat + "_rate"]) + stats[stat + "_flat"]
    panel = Panel(total("hp"), total("attack"), total("defense"), base.speed + stats["speed"],
                  min(1., base.crit + stats["crit_rate"]), base.crit_damage + stats["crit_damage"],
                  base.effect_hit + stats["effect_hit"], base.effect_resist + stats["effect_resist"])
    return Particle(base, panel, four, pieces, sets, counts["speed"], counts.total())


@dataclass(frozen=True)
class Build:
    """Proposal for mains in 2/4/6. Focus weights describe the gear prior, not drop rates."""
    mains: tuple[str, str, str]
    focus: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if len(self.mains) != 3 or any(m not in SLOTS[i] for m, i in zip(self.mains, (1, 3, 5))):
            raise ValueError("Invalid main combination")
        weights = dict(self.focus)
        if (len(weights) != len(self.focus) or any(k not in PUBLIC_ROLL or not isfinite(w) or w < 0 for k,w in self.focus)
                or sum(weights.get(k,1.) > 0 for k in PUBLIC_ROLL) < 4):
            raise ValueError("Invalid substat preference")


# Stratify over commonly contrasting panels as well as unrestricted legal mains.
BUILDS = (Build(("speed", "hp_rate", "hp_rate"), (("speed", 35),)),
          Build(("speed", "hp_rate", "hp_rate"), (("speed", 4), ("hp_rate", 5))),
          Build(("hp_rate", "hp_rate", "crit_rate"), (("crit_rate", 9), ("hp_rate", 5))),
          Build(("speed", "hp_rate", "crit_rate"), (("crit_rate", 7), ("speed", 5))),
          Build(("attack_rate", "attack_rate", "crit_damage"), (("crit_rate", 9), ("attack_rate", 4))),
          Build(("attack_rate", "attack_rate", "crit_rate"), (("crit_damage", 8), ("attack_rate", 4))),
          Build(("speed", "effect_hit", "hp_rate"), (("speed", 7), ("effect_hit", 5))),
          Build(("hp_rate", "defense_rate", "hp_rate"), (("hp_rate", 6), ("defense_rate", 4))))


def _pieces(build, profile, rng):
    preferences = dict(build.focus)
    def pick(options):
        return rng.choices(options, weights=[preferences.get(k, 1.) for k in options])[0]
    pieces = []
    for slot, main in enumerate(("attack_flat", build.mains[0], "defense_flat", build.mains[1],
                                 "hp_flat", build.mains[2]), 1):
        names = []
        for _ in range(4):
            names.append(pick([k for k in PUBLIC_ROLL if k not in names]))
        initial = tuple(names[:rng.choice((3, 4))])
        # If a fourth line opens, its first roll consumes one of the five upgrades.
        upgrades = tuple(names[len(initial):]) + tuple(pick(names) for _ in range(1 + len(initial)))
        counts = Counter(initial + upgrades)
        totals = tuple((k, sum(profile.draw(k, slot, rng) for _ in range(n))) for k, n in counts.items())
        pieces.append(Piece(slot, main, initial, upgrades, totals))
    return tuple(pieces)


def generate_particles(base, *, draws=320, souls=SOULS, builds=None, profile=None, seed=0):
    """draws independently generated gear budgets PER soul label, with common proposal support."""
    if type(draws) is not int or draws < 1 or not souls or len(set(souls)) != len(souls):
        raise ValueError("Use a positive draw count and distinct soul labels")
    if not set(souls) <= set(SOULS) or (builds is not None and not builds):
        raise ValueError("Unknown set or empty build pool")
    rng = Random(seed)
    profile = profile if profile is not None else inventory_rolls()
    result = []
    triples = list(product(SLOTS[1], SLOTS[3], SLOTS[5]))
    focuses = [(), *(b.focus for b in BUILDS)]
    for i in range(draws):
        if builds is not None:
            build = builds[i % len(builds)]
        elif i % 2:
            # Stratify the entire 4 x 5 x 5 main space; substats are independent of mains.
            j = (i//2) % len(triples)
            if j == 0:
                rng.shuffle(triples)
            weights = dict(rng.choice(focuses))
            if rng.randrange(3) == 0:
                weights["speed"] = 0.  # Explicit mass at zero sub-speed, including speed mains.
            build = Build(triples[j], tuple(weights.items()))
        else:
            build = BUILDS[(i//2) % len(BUILDS)]
        pieces = _pieces(build, profile, rng)
        for label in souls:
            if label == SCATTER:
                other = rng.sample(list(TWO_PIECE), 6)
                pair_count = rng.randrange(4)
                sets = other[:pair_count] * 2 + other[pair_count:6-pair_count]
            else:
                primary = rng.choice([k for k in TWO_PIECE if k not in SOUL_IDS]) if label == OTHER else label
                offsets = rng.sample([k for k in TWO_PIECE if k != primary], 2)
                tail = rng.choice(([primary, primary], [primary, offsets[0]], offsets, [offsets[0]] * 2))
                sets = [primary] * 4 + list(tail)
            rng.shuffle(sets)
            result.append(equip(base, pieces, sets))
    return tuple(result)


@dataclass(frozen=True)
class GaugeWindow:
    """Normalized endpoints of one unit over the same two frames as the reference.

    natural_resets counts observed full-to-zero natural actions. shift is the observed
    realized displacement, e.g. pushing .1 back by .3 contributes -.1. Mark unusable
    on untracked resets, overflow, a speed change, or a marker pinned at full.
    """
    start: float
    end: float
    natural_resets: int = 0
    shift: float = 0.
    usable: bool = True

    def __post_init__(self):
        if (not 0 <= self.start <= 1 or not 0 <= self.end <= 1 or not isfinite(self.shift)
                or type(self.natural_resets) is not int or self.natural_resets < 0):
            raise ValueError("Invalid gauge window")

    @property
    def travel(self):
        return self.end - self.start + self.natural_resets - self.shift


@dataclass(frozen=True)
class BarHit:
    """One isolated ordinary segment. None for unread shield or crit, clean=False for
    a redirect, a recovery, differential buffs, expiry, or another unresolved change.
    sigma is one HP endpoint's standard error in fractions of the full health bar.
    """
    before: float
    after: float
    critical: bool | None
    shield_before: float | None = None
    shield_after: float | None = None
    sigma: float = .003
    clean: bool = True

    def __post_init__(self):
        if (not 0 <= self.before <= 1 or not 0 <= self.after <= 1 or self.sigma <= 0
                or not isfinite(self.sigma) or (self.critical is not None and type(self.critical) is not bool)
                or any(v is not None and (not isfinite(v) or v < 0) for v in (self.shield_before, self.shield_after))):
            raise ValueError("Invalid normalized bar observation")

    @property
    def loss(self):
        return self.before - self.after

    @property
    def usable(self):
        return (self.clean and self.critical is not None and 0 < self.after < self.before
                and self.shield_before == 0 and self.shield_after == 0)

    def variance(self, jitter):
        # Two independently read HP endpoints plus a moment-matched +/-jitter uniform fluctuation.
        return 2 * self.sigma ** 2 + (self.loss * jitter) ** 2 / 3


@dataclass(frozen=True)
class ScaleEstimate:
    """M_damage * judgment_multiplier(layer) / M_HP for this phase."""
    mean: float
    sd: float
    count: int


class IncompatibleEvidence(ValueError):
    """An observation excludes all proposed teams. The last valid posterior is retained."""


def _logs(values):
    with np.errstate(divide="ignore"):
        return np.log(values)


def _normalized(log_weights):
    largest = np.max(log_weights)
    if not np.isfinite(largest):
        raise IncompatibleEvidence("No surviving particle team; check the observation or enlarge the prior")
    weights = np.exp(log_weights - largest)
    return weights / weights.sum()


def _positive(x):
    if not isfinite(x) or x <= 0:
        raise ValueError("Expected a finite positive value")
    return x


def _layer(n):
    if n is not None and (type(n) is not int or n < 0):
        raise ValueError("Supply the observed judgment layer, or None if unknown")
    return n


def _orb(n):
    if type(n) is not int or not 0 <= n <= 8:
        raise ValueError("Expected a visible orb balance in 0..8")
    return n


def _bonus(souls, hp_ratio, orbs):
    return np.where((souls == "破势") & (hp_ratio > SHADOW_HP_THRESHOLD), 1 + SHADOW_BONUS,
                    np.where(souls == "狂骨", 1 + BONUS_PER_REMAINING_ORB * orbs, 1.))


# Only these three set identities interact between seats. All other gear stays factorized.
_SHARED = ("火灵", "蚌精", "薙魂")
_ORB_PRODUCERS = frozenset(("追月神", "辉夜姬", "千姬", "因幡辉夜姬", "座敷童子", "流光追月神"))


# Weak proposal weights, not empirical ladder frequencies. Every supported set retains mass.
_ROLE_SPECIES = {
    "output": {"封阳君", "鬼王酒吞童子", "伊邪那美", "麓铭大岳丸", "神堕八岐大蛇", "神启荒", "三尾狐"},
    "speed_control": {"阎魔", "大夜摩天阎魔", "卑弥呼", "镰鼬"},
    "orbs": _ORB_PRODUCERS,
    "support": {"禅心云外镜", "神无月", "梦引蝴蝶精", "白藏主", "匣中少女", "不见岳"},
}
_ROLE_WEIGHTS = {
    "output": {"破势": 1.5, "狂骨": 1.5, "青女房": 1.2},
    "speed_control": {SCATTER: 1.6, "招财猫": 1.25},
    "orbs": {"火灵": 1.5, "招财猫": 1.4},
    "support": {"蚌精": 1.5, "薙魂": 1.35, "共潜": 1.25},
}


def role_soul_priors(species):
    """Positive relative weights, including scatter and unmodeled four-piece sets."""
    weights = dict.fromkeys(SOULS, 1.)
    for role, names in _ROLE_SPECIES.items():
        if species in names:
            weights.update(_ROLE_WEIGHTS[role])
    return weights


class SoulInference:
    """Sequential importance weighting on legal gear. Joint opening and guard factors
    are exact on the finite proposal, including multiple holders. No destructive
    resampling, so a soft miss cannot erase a viable loadout.
    """

    def __init__(self, banks: Mapping[str, Sequence[Particle]], ruler: Panel, *,
                 roster=None, soul_priors=None, shield_scales=None, damage_jitter=.01,
                 use_role_priors=False):
        if not 1 <= len(banks) <= 5 or any(not len(bank) for bank in banks.values()):
            raise ValueError("Supply one to five nonempty enemy shikigami banks, separately from the ruler")
        if not 0 <= damage_jitter < 1:
            raise ValueError("Invalid fractional damage jitter")
        self.keys = tuple(banks)
        self.ruler = ruler
        # Named banks already reveal the lineup. Logical slot keys can supply a slot->name map.
        names = banks.keys() if roster is None else roster
        if isinstance(names, Mapping):
            names = names.values()
        self.roster = frozenset((names,) if isinstance(names,str) else names)
        self.jitter = damage_jitter
        # A sensitivity prior, not official rank coefficients. May be replaced by a measured grid.
        grid = (dict.fromkeys(np.linspace(.5, 2., 31), 1.) if shield_scales is None else shield_scales)
        if not grid or any(not isfinite(s) or s <= 0 or not isfinite(w) or w <= 0 for s, w in grid.items()):
            raise ValueError("Shield multiplier prior requires positive finite support and weights")
        self._scales = np.array(list(grid))
        self._scale_log_weights = _logs(np.array(list(grid.values())) / sum(grid.values()))
        self.banks = {k: tuple(v) for k, v in banks.items()}
        self._velocity = {}
        self._labels, self._cats, self._stats, self._local = {}, {}, {}, {}
        for key, bank in self.banks.items():
            base = bank[0].base
            if any(p.base != base for p in bank):
                raise ValueError("All particles of a seat must share one base panel")
            max_hand = max(PUBLIC_ROLL["speed"][1], max(
                (value / (piece.initial + piece.upgrades).count("speed")
                 for p in bank for piece in p.pieces for stat,value in piece.totals if stat == "speed"),
                default=0.))
            self._velocity[key] = (base.speed, base.speed + MAIN["speed"] + 36*max_hand)
            names = [p.soul for p in bank]
            counts = Counter(names)
            species = roster.get(key, key) if isinstance(roster, Mapping) else key
            default = role_soul_priors(species) if use_role_priors else {}
            prior = (soul_priors or {}).get(key, {name: default.get(name, 1.) for name in counts})
            if set(prior) - counts.keys() or any(not isfinite(v) or v < 0 for v in prior.values()):
                raise ValueError("Invalid per-seat soul prior or missing proposed set")
            self._local[key] = _logs([prior.get(name, 0.) / counts[name] for name in names])
            _normalized(self._local[key])
            self._labels[key] = np.array(names)
            self._cats[key] = np.array([_SHARED.index(n) + 1 if n in _SHARED else 0 for n in names])
            self._stats[key] = {field: np.array([getattr(p.panel, field) for p in bank], dtype=float)
                                for field in (*Panel.__dataclass_fields__, "bulk")}
        self._teams = np.array(list(product(range(4), repeat=len(banks))), dtype=np.int8)
        self._team_log = np.zeros(len(self._teams))
        self._shield = None
        self._opening_seen = False
        self._anchors = {}              # layer -> precision, precision*mean, count
        self._single = defaultdict(dict)  # per seat and phase: shared calibration sufficient statistics
        self._cached = None
        self._sealed = {}

    def _check_support(self, team_log, changed_key=None, changed_log=None):
        viable = np.isfinite(team_log)
        for col, key in enumerate(self.keys):
            local = changed_log if key == changed_key else self._local[key]
            present = np.bincount(self._cats[key][np.isfinite(local)], minlength=4) > 0
            viable &= present[self._teams[:, col]]
        if not np.any(viable):
            raise IncompatibleEvidence("Observation outside proposed gear support; prior kept intact")

    def _weight(self, key, log_likelihood):
        previous = self._local[key]
        proposal = previous + log_likelihood
        self._check_support(self._team_log, key, proposal)
        self._local[key] = proposal - np.max(proposal)
        self._cached = None
        return True

    def _team_weight(self, likelihood):
        proposal = self._team_log + _logs(likelihood)
        self._check_support(proposal)
        self._team_log = proposal - np.max(proposal)
        self._cached = None
        return True

    def observe_hp_loss(self, key, damage, fraction, *, shield_unknown=False):
        """An isolated hit measures HP; possible absorption only supplies an upper bound."""
        if not isfinite(damage) or damage <= 0 or not .035 <= fraction < 1:
            return False
        residual = fraction - damage / self._stats[key]["hp"]
        if shield_unknown:
            # HP lost cannot exceed the displayed hit, even if part of it hit a shield.
            residual = np.maximum(residual, 0.)
            if not np.any(residual):
                return False
        sigma = .015 + .08 * fraction
        if np.min(np.abs(residual)) > 3 * sigma:
            return False
        # A small outlier component protects against a coincident second hit.
        return self._weight(key, np.log(.05 + .95 * np.exp(-.5 * (residual / sigma)**2)))

    def observe_equipped_soul(self, key, soul_name, *, confidence=.95):
        """One independent reveal. An empty visual slot (None) is uninformative during a known seal."""
        if isinstance(confidence, bool) or not isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Confidence must be in [0, 1]")
        labels = self._labels[key]
        supported = set(labels)
        if soul_name is None and self._sealed.get(key):
            return False
        label = SCATTER if soul_name is None else soul_name
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Expected a soul name, 散件, or None")
        label = label.strip()
        if label not in supported and label not in SOUL_IDS and label != SCATTER:
            label = OTHER if OTHER in supported else SCATTER
        if label not in supported or len(supported) == 1:
            return False
        confidence = min(max(confidence, 1e-12), 1. - 1e-12)
        miss = (1. - confidence) / (len(supported) - 1)
        return self._weight(key, np.where(labels == label, log(confidence), log(miss)))

    def observe_soul_sealed(self, key, sealed):
        """Sealing masks four-piece effects. Gear, speed and bulk remain inferred."""
        if key not in self.banks:
            raise KeyError(key)
        if type(sealed) is not bool:
            raise ValueError("Expected a boolean seal observation")
        self._sealed[key] = sealed

    @property
    def observed_seals(self):
        return self._sealed.copy()

    def observe_gauge(self, key, known_speed, reference: GaugeWindow, target: GaugeWindow, *, error=.005):
        """error bounds each endpoint in bar-length units, independent of frame rate."""
        _positive(known_speed)
        if not isfinite(error) or error < 0:
            raise ValueError("Invalid gauge tolerance")
        if not (reference.usable and target.usable) or reference.travel <= 2 * error:
            return False
        dt_min, dt_max = ((reference.travel + sign * 2 * error) / known_speed for sign in (-1, 1))
        lo = max(0., target.travel - 2 * error) / dt_max
        hi = (target.travel + 2 * error) / dt_min
        return self._limit_speed(key, lo, hi)

    def observe_order(self, key, known_speed, *, enemy_first, target_start=0., reference_start=0.,
                      error=0., natural=True):
        """Next natural arrivals compared from the same frame, after any observed pulls/pushes."""
        _positive(known_speed)
        if not (0 <= target_start <= 1 and 0 <= reference_start <= 1 and 0 <= error <= 1):
            raise ValueError("Invalid starting positions")
        if not natural:
            return False
        early = max(0., 1-target_start-error)
        late = min(1., 1-target_start+error)
        ref_early = max(0., 1-reference_start-error) / known_speed
        ref_late = min(1., 1-reference_start+error) / known_speed
        if enemy_first:
            if ref_late == 0 and early > 0:
                raise IncompatibleEvidence("A non-full enemy cannot precede an already full reference")
            return self._limit_speed(key, early / ref_late if ref_late else 0., inf)
        return self._limit_speed(key, 0., late / ref_early if ref_early else inf)

    def observe_speed_bounds(self, key, lower=None, upper=None):
        """Condition on a verified panel or measured window, never on a portrait position."""
        if lower is None and upper is None:
            return False
        for value in (lower, upper):
            if value is not None:
                _positive(value)
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("Invalid measured speed window")
        return self._limit_speed(key, lower or 0., upper or inf)

    def _limit_speed(self, key, lo, hi):
        previous_lo, previous_hi = self._velocity[key]
        lo, hi = max(previous_lo, np.nextafter(lo,-inf)), min(previous_hi,np.nextafter(hi,inf))
        speed = self._stats[key]["speed"]
        self._weight(key, _logs((speed >= lo) & (speed <= hi)))
        self._velocity[key] = float(lo), float(hi)
        return True

    def opening_orbs(self, balance, *, clean=True, other_income=None):
        """Strong, lineup-aware evidence. other_income maps possible extra orbs to prior mass."""
        _orb(balance)
        if not clean:
            return False
        if self._opening_seen:
            raise ValueError("Opening fire has already been observed")
        if other_income is None:
            # Nuisance prior for the net opening, not per-shikigami skill mechanics.
            alt = .30 if self.roster & _ORB_PRODUCERS else .03
            other_income = {0: 1-alt, 1: alt/4, 2: alt/4, 3: alt/2}
        if not other_income or any(type(n) is not int or n < 0 or not isfinite(w) or w < 0
                                   for n, w in other_income.items()) or sum(other_income.values()) <= 0:
            raise ValueError("Invalid alternative opening income distribution")
        def likelihood(has_fire):
            return sum(w for n, w in other_income.items()
                       if min(8, 4 + FIRE_SPIRIT_ORBS * has_fire + n) == balance) / sum(other_income.values())
        absent, present = likelihood(False), likelihood(True)
        if balance == 7:
            # An unobserved opening source remains possible even under a sparse supplied prior.
            absent = max(absent, .001)
        self._team_weight(np.where(np.any(self._teams == 1, axis=1), present, absent))
        self._opening_seen = True
        return True

    def opening_shield(self, ratio, *, sigma=.01, isolated=True):
        """Opening white shield / ruler's full bar = .10 * wearer_HP * crit_factor /
        ruler_HP * shield_scale. Both HPs are pre-rank; shared max-HP scaling cancels.
        Use once per ruler. Simultaneous independent opening shields require attribution.
        """
        _positive(sigma)
        if not isfinite(ratio) or ratio < 0:
            raise ValueError("Invalid shield ratio")
        if not isolated:
            return False
        if self._shield is not None:
            raise ValueError("Opening shield has already been observed")
        self._shield = ratio, sigma
        self._cached = None
        return True

    def fortune(self, key, before, after, *, natural=True, isolated=True):
        _orb(before)
        _orb(after)
        if not natural or not isolated or before == 8 or self._sealed.get(key):
            return False
        gained = min(8, before + FORTUNE_ORBS)
        if after not in {before, gained}:
            return False
        is_fortune = self._labels[key] == "招财猫"
        chance = np.where(is_fortune, FORTUNE_CHANCE, 0.)
        return self._weight(key, _logs(chance if after == gained else 1 - chance))

    def guard(self, eligible, guardian=None, *, isolated_single=True):
        """One eligible single-target cast. Exclude the target, dead units and non-observable trials."""
        keys = tuple(eligible)
        if not isolated_single or not keys:
            return False
        if len(set(keys)) != len(keys) or (guardian is not None and guardian not in keys):
            raise ValueError("Invalid eligible guard seats")
        if guardian is not None and self._sealed.get(guardian):
            return False
        indices = [self.keys.index(k) for k in keys if not self._sealed.get(k)]
        if not indices:
            return False
        n = (self._teams[:, indices] == 3).sum(axis=1)
        if guardian is None:
            chance = np.where(n > 0, 1-GUARD_CHANCE, 1.)
        else:
            chance = np.where(self._teams[:, self.keys.index(guardian)] == 3,
                              GUARD_CHANCE / np.maximum(1, n), 0.)
        return self._team_weight(chance)

    def signature(self, key, event, *, attributed=True):
        """Confirmed distinctive lethal ice / end-of-turn cleanse; ambiguous animations are skipped."""
        soul = {"lethal_ice": "青女房", "end_cleanse": "共潜"}[event]
        if not attributed or self._sealed.get(key):
            return False
        return self._weight(key, _logs(self._labels[key] == soul))

    def aoe_pair(self, key, target: BarHit, ruler: BarHit, *, same_segment=True):
        """For the same noncritical ordinary segment, target_drop / ruler_drop =
        ruler_HP*(300+ruler_DEF) / (target_HP*(300+target_DEF)). Both colors must be
        confirmed separately. Skip a differential multiplier, split, shield or overkill.
        """
        if not same_segment or not (target.usable and ruler.usable) or target.critical or ruler.critical:
            return False
        ratio = self.ruler.bulk / self._stats[key]["bulk"]
        variance = target.variance(self.jitter) + ratio**2 * ruler.variance(self.jitter)
        residual = target.loss - ratio * ruler.loss
        return self._weight(key, -.5 * (residual**2 / variance + np.log(variance)))

    def calibrate(self, hit: BarHit, attacker: Panel, multiplier, *, layer, receiver=None, known_bonus=1.):
        """A known attacker on the fixed ruler (or another known panel). One independent segment."""
        _positive(multiplier)
        _positive(known_bonus)
        if _layer(layer) is None or not hit.usable:
            return False
        panel = self.ruler if receiver is None else receiver
        f = attacker.attack * multiplier * (attacker.crit_damage if hit.critical else 1.) * 300 / panel.bulk * known_bonus
        if f <= 0:
            return False
        precision = f*f / hit.variance(self.jitter)
        a, b, n = self._anchors.get(layer, (0., 0., 0))
        self._anchors[layer] = a + precision, b + precision * hit.loss / f, n + 1
        self._cached = None
        return True

    def use_opening_scale(self, damage_taken=1.):
        """Known initial PvP coefficient. HP scaling already lives in Panel.hp."""
        _positive(damage_taken)
        if 0 not in self._anchors:
            # The third component counts measured ruler hits only.
            self._anchors[0]=(1e6,1e6*damage_taken,0)
            self._cached=None

    def scale(self, layer):
        row = self._anchors.get(_layer(layer))
        return None if row is None else ScaleEstimate(row[1]/row[0], sqrt(1/row[0]), row[2])

    def _single_hit(self, key, layer, hit, intrinsic):
        # Sufficient statistics of y = effective_phase_scale * intrinsic + pixel/noise.
        # Integrate a common uncertain scale for all repeated hits of this seat and phase.
        variance = hit.variance(self.jitter)
        xx, xy, yy = self._single[key].get(layer, (0., 0., 0.))
        self._single[key][layer] = xx + intrinsic**2/variance, xy + intrinsic*hit.loss/variance, yy + hit.loss**2/variance
        self._cached = None
        return True

    def incoming(self, key, hit: BarHit, attacker: Panel, multiplier, *, layer, known_bonus=1.):
        """Known own strike on an enemy; retained until an anchor for the same layer is available."""
        _positive(multiplier)
        _positive(known_bonus)
        if _layer(layer) is None or not hit.usable:
            return False
        raw = attacker.attack * multiplier * (attacker.crit_damage if hit.critical else 1.) * known_bonus
        return self._single_hit(key, layer, hit, raw * 300 / self._stats[key]["bulk"])

    def outgoing(self, key, hit: BarHit, receiver: Panel, multiplier, *, layer, paid_orbs, known_bonus=1.):
        """Enemy strike against a known own panel. The observed crit label conditions the damage."""
        _positive(multiplier)
        if paid_orbs is None and layer==0 and 0 in self._anchors and self._anchors[0][2]==0:
            # Hidden remaining fire affects 狂骨. Marginalize instead of
            # assuming zero, only for a fixed opening scale.
            if not hit.usable:
                return False
            stats=self._stats[key]
            crit=stats["crit_damage"] if hit.critical else 1.
            base=stats["attack"]*multiplier*crit*known_bonus*300/receiver.bulk
            scale=self.scale(0).mean
            logp=[]
            for orbs in range(9):
                bonus=1. if self._sealed.get(key) else _bonus(self._labels[key],hit.before,orbs)
                logp.append(-.5*(hit.loss-base*scale*bonus)**2/hit.variance(self.jitter))
            self._weight(key,np.logaddexp.reduce(logp)-log(9))
            return True
        _orb(paid_orbs)
        # Match incoming() and calibrate(). Pass the known referee factor only
        # when it has not already been included in this layer's calibration.
        _positive(known_bonus)
        if _layer(layer) is None or not hit.usable:
            return False
        stats = self._stats[key]
        crit = stats["crit_damage"] if hit.critical else 1.
        bonus = 1. if self._sealed.get(key) else _bonus(self._labels[key], hit.before, paid_orbs)
        raw = stats["attack"] * multiplier * crit * bonus * known_bonus
        return self._single_hit(key, layer, hit, raw * 300 / receiver.bulk)

    def outgoing_pair(self, key, first: BarHit, second: BarHit, *, first_orbs, second_orbs,
                      multiplier_ratio=1., comparable=True, first_sealed=None, second_sealed=None):
        """Two individually crit-labelled ordinary hits on one target, same phase, attack and defense.
        multiplier_ratio is second skill multiplier / first. Use either this contrast or
        its two absolute outgoing observations for the same data, never both.
        """
        _orb(first_orbs)
        _orb(second_orbs)
        _positive(multiplier_ratio)
        if not comparable or not (first.usable and second.usable):
            return False
        labels = self._labels[key]
        first_sealed = self._sealed.get(key, False) if first_sealed is None else first_sealed
        second_sealed = self._sealed.get(key, False) if second_sealed is None else second_sealed
        first_bonus = 1. if first_sealed else _bonus(labels, first.before, first_orbs)
        second_bonus = 1. if second_sealed else _bonus(labels, second.before, second_orbs)
        ratio = multiplier_ratio * second_bonus / first_bonus
        if first.critical != second.critical:
            crit_damage = self._stats[key]["crit_damage"]
            ratio *= crit_damage if second.critical else 1. / crit_damage
        var = second.variance(self.jitter) + ratio**2 * first.variance(self.jitter)
        return self._weight(key, -.5 * ((second.loss - ratio*first.loss)**2 / var + np.log(var)))


    def _scale_components(self):
        """Integrate a phase shared by several seats once for the whole team."""
        logs = {key: values.copy() for key, values in self._local.items()}
        shared = []
        normal = NormalDist()
        for layer in self._anchors:
            rows = [(key, phases[layer]) for key, phases in self._single.items() if layer in phases]
            if not rows:
                continue
            estimate = self.scale(layer)
            if len(rows) > 1:
                shared.append((estimate, rows))
                continue
            key, (xx, xy, yy) = rows[0]
            mu, variance = estimate.mean, estimate.sd**2
            denom = 1 + variance * xx
            residual = yy - 2*mu*xy + mu**2 * xx
            corrected = residual - variance * (xy - mu*xx)**2 / denom
            logs[key] -= .5 * (np.maximum(0., corrected) + np.log(denom))
            # Integrate the positive part of the anchor Gaussian for a single-seat phase.
            post_z = (mu + variance * xy) / (estimate.sd * np.sqrt(denom))
            if np.any(post_z < 8) or mu/estimate.sd < 8:
                logs[key] += _logs([normal.cdf(float(x)) for x in post_z]) - log(normal.cdf(mu/estimate.sd))
        if not shared:
            yield 0., logs
            return
        if len(shared) <= 2:
            x, gh_weights = np.polynomial.hermite.hermgauss(33 if len(shared)==1 else 17)
            indices = np.array(list(product(range(len(x)),repeat=len(shared))))
            nodes = np.column_stack([e.mean + sqrt(2)*e.sd*x[indices[:,col]]
                                     for col,(e,_) in enumerate(shared)])
            weights = np.prod(gh_weights[indices],axis=1)
            good = np.all(nodes > 0,axis=1)
            nodes, weights = nodes[good], weights[good]
        else:
            # Bounded deterministic stratified integration avoids a tensor grid exponential in phases.
            size = 256
            design = np.random.default_rng(0)
            nodes = np.empty((size,len(shared)))
            for col,(estimate,_) in enumerate(shared):
                lower = normal.cdf(-estimate.mean/estimate.sd)
                u = lower + (1-lower)*(design.permutation(size)+.5)/size
                nodes[:,col] = [estimate.mean + estimate.sd*normal.inv_cdf(float(q)) for q in u]
            weights = np.ones(size)
        for values, weight in zip(nodes, weights/weights.sum()):
            local = {key: ll.copy() for key,ll in logs.items()}
            for value, (_,rows) in zip(values, shared):
                for key,(xx,xy,yy) in rows:
                    local[key] -= .5*np.maximum(0., yy-2*value*xy+value**2*xx)
            yield log(weight), local

    def _shield_factors(self, conditional, masks):
        """For each set of clam wearers integrate the maximum shield on ONE ruler.
        For a wearer's candidate x, E[L(max(x,Y))] = L(x) F_Y(x) + sum_{y>x} L(y) p_Y(y).
        No Cartesian product of gear particles and no assumption of a unique wearer.
        """
        bases, all_values = {}, [np.array([0.])]
        for col, key in enumerate(self.keys):
            if (key, 2) not in conditional:
                continue
            match = self._cats[key] == 2
            s = self._stats[key]
            normal = CLAM_MAX_HP_RATIO * s["hp"][match] / self.ruler.hp
            critical = normal * s["crit_damage"][match]
            bases[col] = normal, critical, s["crit"][match]
            all_values.extend((normal, critical))
        grid = np.unique(np.concatenate(all_values))
        observed, sigma = self._shield
        density = -.5 * ((grid[:, None]*self._scales - observed)/sigma)**2 + self._scale_log_weights
        log_l = np.logaddexp.reduce(density, axis=1)
        cdfs = {0: np.ones(len(grid))}
        branches = {}
        for col, (normal, critical, crit_rate) in bases.items():
            indices = np.searchsorted(grid, normal), np.searchsorted(grid, critical)
            w = conditional[self.keys[col], 2]
            mass = np.bincount(indices[0], weights=w*(1-crit_rate), minlength=len(grid))
            mass += np.bincount(indices[1], weights=w*crit_rate, minlength=len(grid))
            cdf = np.minimum(1., mass.cumsum())
            cdf[-1] = 1.
            cdfs[1 << col] = cdf
            branches[col] = *indices, crit_rate

        def distribution(mask):
            if mask not in cdfs:
                bit = mask & -mask
                cdfs[mask] = cdfs[bit] * distribution(mask ^ bit)[0]
            cdf = cdfs[mask]
            return cdf, np.maximum(0., np.diff(cdf, prepend=0.))

        mask_evidence, candidate_evidence = {}, {}
        for mask in masks:
            _, mass = distribution(mask)
            mask_evidence[mask] = float(np.logaddexp.reduce(log_l + _logs(mass)))
            for col, (ordinary, critical, crit_rate) in branches.items():
                if mask & (1 << col):
                    cdf, other_mass = distribution(mask ^ (1 << col))
                    tail = np.logaddexp.accumulate((log_l + _logs(other_mass))[::-1])[::-1]
                    likelihood = np.logaddexp(log_l + _logs(cdf), np.r_[tail[1:], -inf])
                    candidate_evidence[mask, col] = np.logaddexp(likelihood[ordinary] + _logs(1-crit_rate),
                                                                likelihood[critical] + _logs(crit_rate))
        return mask_evidence, candidate_evidence

    def _conditional_team(self, local_weights):
        team_log = self._team_log.copy()
        conditional = {}
        for col, (key, local) in enumerate(local_weights.items()):
            masses = np.full(4, -inf)
            for group in np.unique(self._cats[key]):
                subset = local[self._cats[key] == group]
                if np.any(np.isfinite(subset)):
                    masses[group] = np.logaddexp.reduce(subset)
                    conditional[key, group] = _normalized(subset)
            team_log += masses[self._teams[:, col]]
        masks = np.sum((self._teams == 2) * (1 << np.arange(len(self.keys))), axis=1)
        feasible_masks = np.unique(masks[np.isfinite(team_log)]).tolist()
        candidate_evidence = {}
        if self._shield is not None:
            evidence, candidate_evidence = self._shield_factors(conditional, feasible_masks)
            for mask, ll in evidence.items():
                team_log[masks == mask] += ll
        team = _normalized(team_log)
        mask_prob = np.bincount(masks, weights=team, minlength=1 << len(self.keys))
        marginals = {}
        for col, key in enumerate(self.keys):
            weights = np.zeros(len(self.banks[key]))
            for group in np.unique(self._cats[key]):
                if (key, group) not in conditional:
                    continue
                w = conditional[key, group]
                indices = self._cats[key] == group
                if group == 2 and self._shield is not None:
                    # Accumulate off-array, since NumPy boolean indexing creates a copy.
                    clam_weights = np.zeros(len(w))
                    for mask in feasible_masks:
                        if mask & (1 << col) and mask_prob[mask]:
                            clam_weights += mask_prob[mask] * _normalized(_logs(w) + candidate_evidence[mask, col])
                    weights[indices] = clam_weights
                else:
                    weights[indices] = team[self._teams[:, col] == group].sum() * w
            marginals[key] = weights / weights.sum()
        return float(np.logaddexp.reduce(team_log)), team, marginals

    def _posterior(self):
        if self._cached is not None:
            return self._cached
        log_total = -inf
        self._mixture = []
        self._draw_conditionals = {}
        for log_mass, local in self._scale_components():
            log_z, team, marginals = self._conditional_team(local)
            term = log_mass + log_z
            self._mixture.append((term, team))
            if log_total == -inf:
                mix_team, mix_seats = team, marginals
            else:
                new_total = float(np.logaddexp(term, log_total))
                new, old = exp(term-new_total), exp(log_total-new_total)
                mix_team = old*mix_team + new*team
                for key in self.keys:
                    mix_seats[key] = old*mix_seats[key] + new*marginals[key]
            log_total = float(np.logaddexp(term,log_total))
        self._cached = mix_team, mix_seats
        return self._cached

    def sample_enemy_team(self, rng: Random) -> dict[str, Particle]:
        """Draw a whole posterior world, including shared phase scales and correlated clam HP."""
        team_weights, _ = self._posterior()
        team_index = rng.choices(range(len(team_weights)), weights=team_weights)[0]
        groups = self._teams[team_index]
        component = 0
        if len(self._mixture) > 1:
            component_log = [weight + (log(team[team_index]) if team[team_index] else -inf)
                             for weight, team in self._mixture]
            component = rng.choices(range(len(component_log)), weights=_normalized(component_log))[0]
        if component not in self._draw_conditionals:
            _, local = next(islice(self._scale_components(), component, None))
            conditional = {}
            for key, weights in local.items():
                for group in np.unique(self._cats[key]):
                    indices = np.flatnonzero(self._cats[key] == group)
                    if np.isfinite(weights[indices]).any():
                        conditional[key, group] = indices, _normalized(weights[indices])
            # Keep quadrature memory bounded even for a large multi-phase bank.
            if len(self._draw_conditionals) >= 4:
                self._draw_conditionals.pop(next(iter(self._draw_conditionals)))
            self._draw_conditionals[component] = conditional
        conditional = self._draw_conditionals[component]
        clam_mask = sum(1 << i for i, group in enumerate(groups) if group == 2)
        clams = {(key, 2): conditional[key, 2][1] for key, group in zip(self.keys, groups) if group == 2}
        result = {}
        for col, (key, group) in enumerate(zip(self.keys, groups)):
            indices, weights = conditional[key, group]
            if group == 2 and self._shield is not None:
                # Fix preceding clam wearers one at a time. The likelihood depends on
                # the maximum shield, so independent within-label marginals are insufficient.
                _, evidence = self._shield_factors(clams, (clam_mask,))
                weights = _normalized(_logs(weights) + evidence[clam_mask, col])
            picked = rng.choices(range(len(indices)), weights=weights)[0]
            result[key] = self.banks[key][indices[picked]]
            if group == 2 and self._shield is not None:
                fixed = np.zeros(len(indices))
                fixed[picked] = 1.
                clams[key, 2] = fixed
        return result

    def probabilities(self, key):
        return self._posterior()[1][key].copy()

    def top_souls(self, key, k=None):
        weights = self.probabilities(key)
        masses = {str(n): min(1.,float(weights[self._labels[key] == n].sum())) for n in set(self._labels[key])}
        return sorted(masses.items(), key=lambda item: (-item[1], item[0]))[:k]

    def main_probabilities(self, key):
        result = Counter()
        for particle, weight in zip(self.banks[key], self.probabilities(key)):
            result[particle.mains] += float(weight)
        return result

    def loadout_probabilities(self, key):
        """Joint posterior of four-piece, 2/4/6 mains and capped-crit status."""
        result = Counter()
        for particle, weight in zip(self.banks[key], self.probabilities(key)):
            result[particle.soul, particle.mains, particle.panel.crit == 1.] += float(weight)
        return result

    def team_probability(self, soul):
        """Probability of at least one holder of a shared opening or guard effect."""
        group = _SHARED.index(soul) + 1
        return min(1., float(self._posterior()[0][np.any(self._teams == group, axis=1)].sum()))

    def interval(self, key, stat, quantiles=(.1, .9)):
        """Posterior weighted quantiles; bulk is HP*(300+D), the directly identified product."""
        lo, hi = quantiles
        if not 0 <= lo <= hi <= 1:
            raise ValueError("Invalid credible interval")
        stats=self._stats[key]
        x=stats["attack"]*stats["crit_damage"] if stat=="crit_power" else stats[stat]
        w=self.probabilities(key)
        idx = np.flatnonzero(w > 0)
        idx = idx[np.argsort(x[idx])]
        cdf = np.cumsum(w[idx])
        cdf[-1] = 1.
        return tuple(float(x[idx[i]]) for i in np.searchsorted(cdf, (lo, hi)))

    def _hard_support(self, key):
        possible = np.isfinite(self._team_log)
        for col, seat in enumerate(self.keys):
            local = np.isfinite(self._local[seat])
            cats = np.bincount(self._cats[seat][local], minlength=4) > 0
            possible &= cats[self._teams[:, col]]
        allowed = np.unique(self._teams[possible, self.keys.index(key)])
        return np.isfinite(self._local[key]) & np.isin(self._cats[key], allowed)

    def speed_bounds(self, key):
        """Continuous bounds from the legal budget and measured gauge windows."""
        return self._velocity[key]

    def particle_speed_bounds(self, key):
        """The sampled support can be narrower than the physical velocity bounds."""
        speed = self._stats[key]["speed"][self._hard_support(key)]
        return float(speed.min()), float(speed.max())

    def non_speed_cap(self, key):
        return max(p.sub_rolls - p.speed_rolls for p, ok in zip(self.banks[key], self._hard_support(key)) if ok)
