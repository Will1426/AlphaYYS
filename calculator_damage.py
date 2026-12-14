"""Exact capped-crit output and calculator ranking for a four-piece set with a paired bonus."""
from dataclasses import dataclass
from itertools import combinations, product
from math import prod

import numpy as np

from calculator_search import EPS, NAMES, PAIR_NAMES, display_panel, main_stat, outward


@dataclass(frozen=True)
class DamageGoal:
    four: str
    pair: str
    min_speed: float
    min_crit: float = 100.0


def _part(index, groups):
    indices = np.stack(np.meshgrid(*groups, indexing="ij"), axis=-1).reshape(-1, len(groups))
    # Attack, speed, raw crit and crit damage, all in calculator display units.
    values = index.raw[:, (1, 3, 4, 5)][indices].sum(axis=1)
    order = np.lexsort((-values[:, 3], -values[:, 0], -np.floor(values[:, 2] / 3)))
    return indices[order], values[order]


def groupings(index, goal, mains):
    if goal.four not in index.names:
        return
    allowed = np.ones(len(index.items), dtype=bool)
    for slot, value in zip((1, 3, 5), mains):
        if value:
            allowed &= (index.slots != slot) | (index.main == value)
    groups = tuple(tuple(np.flatnonzero(allowed & (index.codes == name * 6 + slot))
                         for slot in range(6)) for name in range(len(index.names)))
    four = index.names.index(goal.four)
    for other, name in enumerate(index.names):
        bonus = index.bonuses.get(name)
        if name != goal.pair and (not bonus or PAIR_NAMES[bonus[0]] != goal.pair):
            continue
        base = (index.naked + index.bonus[four] + index.bonus[other])[[1, 3, 4, 5]]
        positions = ((),) if other == four else combinations(range(6), 2)
        for outside in positions:
            slots = tuple(groups[other if s in outside else four][s] for s in range(6))
            if all(len(g) for g in slots):
                yield slots, base


def best_damage(index, goal, mains, *, by_cd=False, min_attack=0.):
    """Return the best two distinct physical kits across the *feasible* search space.

    Pair bonuses are fixed by the two named sets in each partition. Block maxima
    are upper bounds for all four additive stats, so a discarded block cannot
    contain a better feasible kit. The final comparisons use unrounded panels.
    """
    winners = []
    floors = np.array([min_attack, goal.min_speed, goal.min_crit, 0.])
    part_cache = {}
    def part(slots, side):
        groups = [slots[s] for s in side]
        key = tuple(g.tobytes() for g in groups)
        if key not in part_cache:
            part_cache[key] = _part(index, groups)
        return part_cache[key]
    block = 64
    for slots, base in groupings(index, goal, mains):
        maxima = base + sum(index.raw[g][:, (1, 3, 4, 5)].max(axis=0) for g in slots)
        upper = maxima[3] if by_cd else maxima[0] * maxima[3] / 100.
        if np.any(maxima + EPS < floors) or (len(winners) == 2 and upper < winners[1][0] - EPS):
            continue
        # Balance the two Cartesian products before joining them.
        sizes = tuple(len(g) for g in slots)
        def larger_side(side):
            return max(prod(sizes[i] for i in side), prod(sizes[i] for i in range(6) if i not in side))
        left = min(combinations(range(6), 3), key=larger_side)
        right = tuple(i for i in range(6) if i not in left)
        li, lv = part(slots, left)
        ri, rv = part(slots, right)
        lm = np.maximum.reduceat(lv, np.arange(0, len(lv), block), axis=0)
        rm = np.maximum.reduceat(rv, np.arange(0, len(rv), block), axis=0)
        bounds = lm[:, None, :] + rm + base
        upper = bounds[:, :, 3] if by_cd else bounds[:, :, 0] * bounds[:, :, 3] / 100.
        keep = np.all(bounds + EPS >= floors, axis=2)
        if len(winners) == 2:
            keep &= upper >= winners[1][0] - EPS
        a, b = np.nonzero(keep)
        for at in np.argsort(-upper[a, b], kind="stable"):
            row, col = a[at], b[at]
            if len(winners) == 2 and upper[row, col] < winners[1][0] - EPS:
                break
            ls, rs = row * block, col * block
            vals = lv[ls:ls+block, None, :] + rv[rs:rs+block] + base
            feasible = np.all(vals + EPS >= floors, axis=2)
            scores = vals[:, :, 3] if by_cd else vals[:, :, 0] * vals[:, :, 3] / 100.
            flat = np.flatnonzero(feasible)
            if not len(flat):
                continue
            scores = scores.ravel()
            if len(flat) > 2:
                flat = flat[np.argpartition(scores[flat], -2)[-2:]]
            for i in flat:
                x, y = divmod(int(i), vals.shape[1])
                score = float(scores[i])
                if len(winners) == 2 and score < winners[1][0] - EPS:
                    continue
                members = sorted((*li[ls+x], *ri[rs+y]), key=lambda j: index.items[j].slot)
                winners.append((score, tuple(index.items[j] for j in members)))
                winners.sort(key=lambda v: -v[0])
                del winners[2:]
    return winners


def damage_recipe(index, kit, goal):
    """Check the actual CD dropdown, never substitute the allocation's damage proxy for the game's score."""
    mains = tuple(main_stat(kit[s]) for s in (1, 3, 5))
    panel = display_panel(index.base, kit, index.bonuses)
    keys = {g.key for g in kit}
    for attack in dict.fromkeys((0., outward(panel[1])[0])):
        winners = best_damage(index, goal, mains, by_cd=True, min_attack=attack)
        if not winners:
            continue
        value, winner = winners[0]
        second = winners[1][0] if len(winners) > 1 else None
        if keys != {g.key for g in winner} or (second is not None and value - second <= EPS):
            continue
        limits = {NAMES[d]: [v, None] for d, v in ((3, goal.min_speed), (4, goal.min_crit), (1, attack)) if v}
        return dict(verified=True, metric=NAMES[5], four_filter=goal.four, pair_filter=goal.pair,
                    limits=limits, cutoff_independent=False, pre_ties=None, at_best_after_limits=1,
                    top=value, runner_up=second, rank_basis="after_limits",
                    output_proxy=float(panel[1] * panel[5] / 100.))
    return dict(verified=False)
