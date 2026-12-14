"""Bounded equipment search, independent of fight RNG and the battle simulator."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import inf

import numpy as np

from calculator_search import main_stat
from optimizer_inventory import stat_sum


@dataclass(frozen=True)
class Role:
    objective: str
    sets: tuple = ()  # Empty means unrestricted, including mixed and four-piece sets.
    min_speed: float = 0.
    max_speed: float = inf
    min_crit: float = 0.
    slot4_main: str | None = None

    def __post_init__(self):
        if (self.objective not in {"fast", "control", "support", "attack"} or
                not 0 <= self.min_speed <= self.max_speed or not 0 <= self.min_crit <= 1):
            raise ValueError("无效的配装目标或速度/暴击约束")


SUPPORT_SETS = ("火灵", "招财猫", "轮入道", "油赤子", "共潜", "蚌精")
DEFAULTS = {
    "阎魔": Role("fast", slot4_main="effect_hit"),
    "封阳君": Role("control", ("魅妖", "钟灵"), 235, 249),
    "鬼王酒吞童子": Role("support", SUPPORT_SETS, 245, 274),
    "神无月": Role("support", SUPPORT_SETS, 246, 277),
    "禅心云外镜": Role("support", SUPPORT_SETS, 238, 263),
    "神启荒": Role("attack", ("地藏像", "伤魂鸟"), 128.01, 185, 1.),
}


def value(p, role):
    """Monotone role objectives, also applicable to arrays of partial panels."""
    hp, atk, defense, speed, crit, cd, hit, resist = np.moveaxis(p, -1, 0)
    bulk = np.log(hp) + np.log1p(defense / 300.)
    if role.objective == "fast":
        return speed + .00001 * (bulk + np.log1p(hit))
    if role.objective == "control":
        return bulk + np.log(np.maximum(.001, hit))
    if role.objective == "attack":
        return np.log(atk) + np.log(cd) + bulk
    return bulk + .12 * np.log1p(resist)


def frontier(values, *, bounded_speed=False):
    """Return indices undominated within one set and slot. Equal pieces stay distinct.

    A slower piece may be indispensable below a hard cap or in an ordered team.
    In that case compare only equal speeds before pruning.
    """
    values = np.asarray(values)
    dominates = np.all(values[:, None] >= values[None, :], axis=2)
    dominates &= np.any(values[:, None] > values[None, :], axis=2)
    if bounded_speed:
        dominates &= np.isclose(values[:, None, 3], values[None, :, 3], atol=1e-10, rtol=0)
    return np.flatnonzero(~dominates.any(axis=0))


@dataclass(frozen=True)
class Outfit:
    items: tuple
    panel: object
    four: str
    score: float

    @property
    def ids(self):
        return frozenset(i.identity for i in self.items)


def make_outfit(base, items, bonuses, role):
    six = tuple(sorted(items, key=lambda g: g.slot))
    panel = base.panel(six, bonuses)
    counts = Counter(g.name for g in six)
    four = next((name for name, n in counts.items() if n >= 4 and name in bonuses), "散件")
    p = np.array([getattr(panel, k) for k in panel.__slots__])
    return Outfit(six, panel, four, float(value(p, role)))


def fits(o, role):
    return (not role.slot4_main or main_stat(o.items[3]) == role.slot4_main) and (not role.sets or o.four in role.sets) and (
        role.min_speed - 1e-9 <= o.panel.speed <= role.max_speed + 1e-9 and o.panel.crit >= role.min_crit - 1e-10)


def disjoint(outfits):
    return len(set.union(set(), *(set(o.ids) for o in outfits))) == 6 * len(outfits)


def ordered(outfits, pairs):
    return all(outfits[i].panel.speed > outfits[j].panel.speed for i, j in pairs)


def _best(scores, k):
    return np.argsort(-scores, kind="stable")[:k]


class Search:
    def __init__(self, base, pool, bonuses, role, width=18):
        if role.slot4_main:
            pool = tuple(g for g in pool if g.slot != 4 or main_stat(g) == role.slot4_main)
        self.base, self.pool, self.bonuses, self.role, self.width = base, pool, bonuses, role, width
        self.naked = np.asarray(base.naked)
        self.sets = sorted({item.name for item in pool})
        codes = {name: i for i, name in enumerate(self.sets)}
        self.codes = np.array([codes[item.name] for item in pool], dtype=int)
        self.vector = np.array([base.contribution(stat_sum((item,), bonuses)) for item in pool])
        self.bonus = np.array([base.contribution(dict([bonuses[s]]) if s in bonuses else {}) for s in self.sets])
        self.by_slot = {}
        self.groups = defaultdict(list)
        for i, item in enumerate(pool):
            self.groups[(item.slot, item.name)].append(i)
        # Reuse the global front until an excluded identity could expose another layer.
        self.fronts = {}
        for key, ids in self.groups.items():
            self.fronts[key] = self._front(ids)
        for slot in range(1, 7):
            self.by_slot[slot] = [(k, ids) for k, ids in self.groups.items() if k[0] == slot]

    def _front(self, ids):
        if not ids:
            return []
        arr = self.vector[ids].copy()
        used = {"fast": [0, 2, 3, 6], "support": [0, 2, 3, 7], "control": [0, 2, 3, 6],
                "attack": [0, 1, 2, 3, 4, 5]}[self.role.objective]
        arr[:, [i for i in range(8) if i not in used]] = 0.
        return [ids[i] for i in frontier(arr, bounded_speed=self.role.max_speed < inf)]

    def _shortlist(self, ids, limit=6):
        if len(ids) <= limit:
            return ids
        vec = self.vector[ids]
        base_score = value(self.naked + vec, self.role)
        variants = [base_score, base_score + .025 * vec[:, 3], vec[:, 3] + .0001 * base_score]
        if self.role.min_crit:
            variants += [base_score + 2 * vec[:, 4], vec[:, 4] + .001 * base_score]
        return list(dict.fromkeys(ids[i] for scores in variants for i in _best(scores, limit)))

    def fastest_four_pieces(self, blocked=(), allowed=None):
        """Exact best attainable speed for each ordinary four-piece, respecting exclusions."""
        if self.role.objective != "fast" or self.role.min_crit or self.role.max_speed != inf:
            raise ValueError("逐槽速度证明仅适用于无限速、无暴击门槛的一速目标")
        if any(s == "speed" for s, _ in self.bonuses.values()):
            raise ValueError("目录含速度两件套，需要显式的套装速度搜索")
        ban = set(blocked)
        by_slot = defaultdict(dict)
        for (slot, name), entries in self.groups.items():
            legal = [i for i in entries if self.pool[i].identity not in ban]
            if legal:
                by_slot[slot][name] = max(legal, key=lambda i: (self.vector[i,3], self.vector[i,6], -i))
        if any(s not in by_slot for s in range(1,7)):
            return []
        free = [max(by_slot[s].values(), key=lambda i:(self.vector[i,3],self.vector[i,6],-i)) for s in range(1,7)]
        result = []
        for name in sorted(allowed if allowed is not None else self.bonuses):
            slots = [s for s in range(6) if name in by_slot[s+1]]
            best = None
            for four in combinations(slots,4):
                row = free.copy()
                for pos in four:
                    row[pos] = by_slot[pos+1][name]
                rank = (sum(self.vector[i,3] for i in row),sum(self.vector[i,6] for i in row))
                if best is None or rank > best[0]:
                    best = rank,row
            if best and self.naked[3]+best[0][0] >= self.role.min_speed-1e-9:
                result.append(make_outfit(self.base,[self.pool[i] for i in best[1]],self.bonuses,self.role))
        return sorted(result,key=lambda o:(-o.panel.speed,-o.panel.effect_hit,o.four))

    def candidates(self, blocked=(), k=6):
        if self.role.objective == "fast" and self.role.sets and self.role.max_speed == inf and not self.role.min_crit:
            return self.fastest_four_pieces(blocked, self.role.sets)[:k]
        ban = set(blocked)
        by_slot = {}
        for slot, groups in self.by_slot.items():
            by_slot[slot] = {}
            for key, full in groups:
                front = self.fronts[key]
                if ban and any(self.pool[i].identity in ban for i in front):
                    front = self._front([i for i in full if self.pool[i].identity not in ban])
                if front:
                    by_slot[slot][key[1]] = front
        if any(not choices for choices in by_slot.values()):
            return []
        if self.role.objective == "fast" and not self.role.sets and self.role.max_speed == inf and not self.role.min_crit:
            # There are no speed pair bonuses in the current catalog. Independent slot
            # maxima are therefore an attainable, rigorous upper bound for mixed sets.
            if any(s == "speed" for s, _ in self.bonuses.values()):
                raise ValueError("目录含速度两件套，需要显式的套装速度搜索")
            best = []
            for choices in by_slot.values():
                ids = [i for group in choices.values() for i in group]
                best.append(sorted(ids, key=lambda i: (-self.vector[i, 3], -self.vector[i, 6], i))[:k])
            choices = [[ids[0] for ids in best]]
            for pos, ids in enumerate(best):
                for i in ids[1:]:
                    variant = choices[0].copy()
                    variant[pos] = i
                    choices.append(variant)
            options = [make_outfit(self.base, [self.pool[i] for i in row], self.bonuses, self.role) for row in choices]
            return sorted((o for o in options if fits(o, self.role)), key=lambda o: (-o.panel.speed, -o.score))[:k]
        found = {}
        slot_order = (2, 6, 4, 1, 3, 5)
        free = {s: self._shortlist([i for front in by_slot[s].values() for i in front], 10) for s in slot_order}
        for name in self.role.sets or (None,):
            required = self.sets.index(name) if name in self.sets else -1
            if name and sum(name in by_slot[s] for s in slot_order) < 4:
                continue
            choices = [np.array(list(dict.fromkeys(free[s] + self._shortlist(by_slot[s].get(name, []), 9))),
                                dtype=int) for s in slot_order]
            max_left = np.zeros((7, 8))
            for pos in range(5, -1, -1):
                max_left[pos] = max_left[pos+1] + self.vector[choices[pos]].max(axis=0)
            positions = np.empty((1, 0), dtype=int)
            p = self.naked[None, :].copy()
            for pos, ids in enumerate(choices):
                codes = self.codes[ids]
                previous = self.codes[positions]
                same = (previous[:, None, :] == codes[None, :, None]).sum(axis=2)
                a = p[:, None, :] + self.vector[ids][None, :, :] + (
                    ((same == 1) | (same == 5))[:, :, None] * self.bonus[codes])
                count = (previous == required).sum(axis=1)[:, None] + (codes == required)[None, :].astype(int)
                remaining = 5 - pos
                feasible = ((count + remaining >= 4) if name else np.ones(count.shape, dtype=bool))
                feasible &= (a[:, :, 3] <= self.role.max_speed + 1e-9)
                feasible &= (a[:, :, 3] + max_left[pos+1, 3] >= self.role.min_speed - 1e-9)
                feasible &= (a[:, :, 4] + max_left[pos+1, 4] + remaining * .15 >= self.role.min_crit - 1e-9)
                rows, cols = np.where(feasible)
                if not len(rows):
                    break
                panels = a[rows, cols]
                scores = value(panels, self.role)
                if remaining:
                    # Preserve different speed/crit budgets, and partial paths to the required set.
                    scores += np.minimum(0., panels[:, 3] + .66 * max_left[pos+1, 3] - self.role.min_speed) * .06
                    scores += np.minimum(0., panels[:, 4] + .55 * max_left[pos+1, 4] - self.role.min_crit) * 3.
                chosen = []
                for n in np.unique(count[rows, cols]):
                    idx = np.flatnonzero(count[rows, cols] == n)
                    chosen.extend(idx[_best(scores[idx], self.width)])
                    if remaining:
                        chosen.extend(idx[_best(scores[idx] + .042 * panels[idx, 3], max(3, self.width//3))])
                        if self.role.min_crit:
                            chosen.extend(idx[_best(scores[idx] + 2 * np.minimum(1., panels[idx, 4]), self.width//2)])
                chosen = np.unique(chosen)
                positions = np.column_stack((positions[rows[chosen]], ids[cols[chosen]]))
                p = panels[chosen]
            else:
                for row in positions:
                    key = tuple(sorted(row))
                    if key in found:
                        continue
                    o = make_outfit(self.base, [self.pool[i] for i in row], self.bonuses, self.role)
                    if fits(o, self.role):
                        found[key] = o
        ranked = sorted(found.values(), key=lambda o: -o.score)
        # Keep some set diversity before the combat reranker.
        leaders = {}
        for o in ranked:
            leaders.setdefault(o.four, o)
        return list(dict.fromkeys([*list(leaders.values())[:k], *ranked]))[:k]


def joint_assign(options, order_pairs=(), width=36):
    """Beam over whole six-piece options, with hard identity and speed-order constraints."""
    states = [((), frozenset(), 0.)]
    for seat, choices in enumerate(options):
        expanded = []
        for prefix, used, score in states:
            for outfit in choices:
                if outfit.ids & used:
                    continue
                team = prefix + (outfit,)
                if ordered(team, [(a, b) for a, b in order_pairs if max(a, b) <= seat]):
                    expanded.append((team, used | outfit.ids, score + outfit.score))
        states = sorted(expanded, key=lambda row: -row[2])[:width]
    return [team for team, _, _ in states]
