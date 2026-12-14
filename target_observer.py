"""Offline target-selection probe. Only project() crosses from truth to public input."""
from collections import Counter
from dataclasses import dataclass, field
from random import Random

import numpy as np

from action_evaluator import _TurnPolicy, _policy, best_options, SKIP
from combat_sim import Battle
from duel_ranks import RANK_PROFILES
from match_loadouts import combatant
from policy_weights import FEATURES, dot

# Five units, commander, optional summon, repeated on the other side.
PER_SIDE = 7
N = 2 * PER_SIDE
FIELDS = ("present", "own", "commander", "summon", "actor", "alive", "hp_fraction",
          "rail_order", "rail_known", "shield_fraction", "shield_seen", "soul_sealed",
          "passive_sealed", "blocked", "invulnerable_mark", "dream_mark",
          "panel_known", "hp_prior", "atk_prior", "def_prior", "speed_prior", "crit_prior",
          "soul_known", "acted", "time_since_act", "times_acted", "was_target",
          "time_since_target", "times_targeted", "last_basic", "cooldown_visible",
          "skill2_cd", "skill3_cd")
CONTEXT = ("own_orbs", "enemy_orbs_known", "enemy_orbs", "turn", "basic", "cost",
           "n_buttons", "target_count", "ban_mode")
MARKS = ("不洁之力", "入梦")


@dataclass
class History:
    turn: int = 0
    last: dict = field(default_factory=dict)
    hit: dict = field(default_factory=dict)
    used: Counter = field(default_factory=Counter)
    targeted: Counter = field(default_factory=Counter)

    def append(self, unit, action):
        """Only completed public actions enter the next observation."""
        self.turn += 1
        if action == SKIP:
            return
        basic = any(s.name == action.skill_name and s.kind == "basic" for s in unit.skills)
        self.used[unit.key] += 1
        self.last[unit.key] = (self.turn, action.skill_name, basic)
        if action.target_key is not None and action.effect_scope in ("ally", "enemy", "any"):
            self.hit[action.target_key] = self.turn
            self.targeted[action.target_key] += 1


def visible_roster(advisor, ally, enemy):
    # Never copy enemy skills, gear, stats, or guide opener into the proxy.
    return tuple(ally) + tuple(combatant(u.species, advisor.public_panel(u.species),
                                         "enemy", u.key) for u in enemy)


@dataclass
class Decision:
    inputs: dict
    options: dict
    baseline: int | None
    name: str
    tied_targets: tuple[int, ...] = ()


class OutsideProbe(Exception):
    """A decision outside the supervised task, never a training label."""


def fraction(value):
    return min(1., max(.01, round(value, 2))) if value > 0 else 0.


def project(b, roster, history, options, weights):
    """Idealised HUD: fractions, order, public icons and the acting player's legal buttons.

    All exact enemy stats stop here. Rebuild an independent board for the linear
    comparator instead of masking selected fields on a clone of the truth.
    """
    actor = b.next_actor
    if actor not in {u.key for u in roster[:6]} or b._teams.lotus.get(actor):
        raise OutsideProbe("special_actor")
    keys = [u.key for u in roster[:6]] + [None] + [u.key for u in roster[6:]] + [None]
    units = {u.key: u for u in roster}
    for key, u in b._units.items():
        if key not in units and b._field.living(key):
            i = 6 if u.side == "ally" else 13
            if keys[i] is not None:
                raise OutsideProbe("extra_summons")
            keys[i] = key
    if any(o.target_key is not None and o.target_key not in units for o in options):
        raise OutsideProbe("summon_selection")
    # Only relative ordering, never absolute time to move or the opponent's speed.
    rail = [k for k in keys if k in b._gauges and b._field.living(k)]
    rail.sort(key=lambda k: (k != actor, -b.gauge_of(k)))
    order = {k: round(1 - i / max(1, len(rail)), 3) for i, k in enumerate(rail)}
    seats = np.zeros((N, len(FIELDS)), np.float32)
    tags = [["", "", ""] for _ in range(N)]
    rows = {}
    for i, key in enumerate(keys):
        if key is None:
            continue
        u = units.get(key)
        own = i < PER_SIDE
        live = b._field.living(key)
        hp = fraction(b.hp_of(key) / b.max_hp_of(key)) if live else 0.
        shield = fraction(b.shield_of(key) / b.max_hp_of(key)) if live else 0.
        sealed = b._field.flag(key, "seals_soul")
        states = b._field.states[key]
        if u is not None:
            rows[key] = dict(hp=hp, shield=shield, dead=not live, gauge=order.get(key), sealed=sealed)
        # Own panel is known pre-battle. Enemy panel is the fixed species prior.
        stats = (u.hp / 50000, u.attack / 10000, u.defense / 1500, u.speed / 300,
                 u.crit) if u else (0.,) * 5
        when, last, basic = history.last.get(key, (history.turn, "", False))
        delta = history.turn - history.hit.get(key, history.turn)
        known = own and u is not None
        tags[i] = [u.species if u else "召唤物", (u.soul or "散件") if known else "", last]
        timers = []
        if actor == key:
            for s in u.skills:
                if s.kind != "basic":
                    cd = b._kit.cooldowns.get((key, s.name))
                    timers.append(min(1., cd.turns / 5) if cd else 0.)
        seats[i] = (1, own, i in (5, 12), not u, key == actor, live, hp,
                    order.get(key, 0), key in order, shield, shield > 0, sealed,
                    b._field.flag(key, "seals_passive"), b._field.blocked(key),
                    *(m in states for m in MARKS), known, *stats, known, key in history.last,
                    min(1., (history.turn - when) / 20), min(1., history.used[key] / 10),
                    key in history.hit, min(1., delta / 20), min(1., history.targeted[key] / 10),
                    basic, key == actor, *(timers + [0, 0])[:2])
    orbs = b.orbs_for("ally")
    proxy = Battle(roster, rng=Random(0), rank=b.rank, rank_profiles={b.rank: RANK_PROFILES[b.rank]})
    proxy.observe_input_phase(actor, rows, {"ally": orbs})
    scorer = _TurnPolicy(proxy, proxy._units[actor], weights)
    # A fresh board may still have opening untargetability or lack a mid-game
    # allegiance change. Never infer hidden marks from an illegal proxy action.
    try:
        features = {o: scorer.features(o) for o in options}
    except ValueError as error:
        if not str(error).startswith(("Select a living unit", "Select one living unit")):
            raise
        raise OutsideProbe("proxy_selection") from error
    leaders = best_options(options, lambda o: dot(features[o], weights))
    name = leaders[0].skill_name
    group = [o for o in options if o.skill_name == name]
    if len(group) < 2 or any(o.target_key is None for o in group):
        return leaders[0]
    by_seat = {keys.index(o.target_key): o for o in group}
    if len(by_seat) != len(group):
        raise OutsideProbe("ambiguous_command")
    skill = scorer.skills[name]
    valid = np.zeros(N, bool)
    linear = np.zeros((N, len(FEATURES)), np.float32)
    for i, option in by_seat.items():
        valid[i] = True
        linear[i] = [features[option].get(k, 0.) for k in FEATURES]
    context = [orbs / 8, 0., 0., min(history.turn / 80, 1.), skill.kind == "basic",
               skill.cost / 4, len({o.skill_name for o in options}) / 4, len(group) / N,
               b.rank == "duel_celebrity"]
    x = dict(seats=seats, tags=tags, context=np.array(context, np.float32),
             skill=name, valid=valid, linear=linear)
    top = tuple(sorted(keys.index(o.target_key) for o in leaders))
    if len(top) > 1:
        return Decision(x, by_seat, None, name, top)
    return Decision(x, by_seat, top[0], name)


def reference(b, decision, weights):
    action = _policy(b, tuple(decision.options.values()), weights)
    return next(i for i, o in decision.options.items() if o == action)
