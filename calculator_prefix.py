"""Exact primary-metric maximization over legal, distinct six-slot outfits.

A prefix with unknown capacity cannot cut a unique global maximum. Compute that
maximum *before* looking at the user's numeric limits. The DP assigns disjoint
slot subsets to named sets; only the second and sixth piece activate pair bonuses.
"""
from collections import defaultdict
from itertools import combinations, product
import numpy as np

from calculator_search import NAMES, PAIR_NAMES, SCALE, display_panel, main_stat, outward
from optimizer_inventory import stat_sum

BITS = np.asarray([[int(bool(m & (1<<s))) for s in range(6)] for m in range(64)])
SIZE = BITS.sum(axis=1)
OLD, ADD = np.array([(a,b) for a in range(64) for b in range(64) if not (a&b)]).T
END = OLD | ADD
EPS = 1e-7


class MetricIndex:
    def __init__(self, base, items, bonuses):
        self.base,self.bonuses = base,bonuses
        self.items = tuple(g for g in items if g.stars==6 and g.level==15 and not g.garbage)
        self.names = sorted({g.name for g in self.items})
        self.codes = np.array([self.names.index(g.name)*6+g.slot-1 for g in self.items],dtype=int)
        self.main = np.array([main_stat(g) for g in self.items])
        self.slots = self.codes%6
        self.raw = np.array([base.contribution(stat_sum((g,),{})) for g in self.items])*SCALE
        self.bonus = np.array([base.contribution(dict([bonuses[n]]) if n in bonuses else {}) for n in self.names])*SCALE
        self.naked = np.array(base.naked)*SCALE

    def best(self, metric, mains, four=None, *, secondary=None, witnesses=False, pair=None, omit=None):
        if (four and four not in self.names) or (pair and not four):
            return None
        valid = np.ones(len(self.items),bool)
        if omit is not None:
            valid[omit] = False
        for slot,stat in zip((2,4,6),mains):
            if stat:
                valid &= (self.slots!=slot-1) | (self.main==stat)
        ids = np.flatnonzero(valid)
        ng = len(self.names)*6
        if len(set(self.slots[ids])) < 6:
            return None
        weights = np.zeros(8) if secondary is None else np.asarray(secondary)
        primary = self.raw[:,metric]
        side = self.raw @ weights
        top = np.full(ng,-np.inf)
        np.maximum.at(top,self.codes[ids],primary[ids])
        tied = ids[primary[ids]>=top[self.codes[ids]]-EPS]
        best_side = np.full(ng,-np.inf)
        np.maximum.at(best_side,self.codes[tied],side[tied])
        winners = tied[side[tied]>=best_side[self.codes[tied]]-EPS]
        chosen = np.full(ng,len(self.items))
        np.minimum.at(chosen,self.codes[winners],winners)
        best = np.full(64,-np.inf)
        second = best.copy()
        best[0]=second[0]=0.
        back,history,local_scores = [],[],[]
        order=sorted(range(len(self.names)),key=lambda i:self.names[i]!=four)
        if pair:
            def matches_pair(i):
                name = self.names[i]
                return name == pair or (name in self.bonuses and PAIR_NAMES[self.bonuses[name][0]] == pair)
            order = [i for i in order if self.names[i] == four or matches_pair(i)]
        for group in order:
            sl=slice(group*6,group*6+6)
            validmask = BITS @ (~np.isfinite(top[sl])).astype(int)==0
            if self.names[group]==four:
                validmask &= SIZE>=4
                if pair:
                    validmask &= (SIZE==4) | ((SIZE==6) & matches_pair(group))
            elif pair:
                validmask &= (SIZE==0) | (SIZE==2)
            pairs=(SIZE>=2).astype(int)+(SIZE==6)
            score = BITS @ np.where(np.isfinite(top[sl]),top[sl],0.) + self.bonus[group,metric]*pairs
            tie = BITS @ np.where(np.isfinite(best_side[sl]),best_side[sl],0.) + (self.bonus[group]@weights)*pairs
            score[~validmask]=-np.inf
            total=best[OLD]+score[ADD]
            live=np.isfinite(total)
            old,add,end=OLD[live],ADD[live],END[live]
            total=total[live]
            prev=best
            best=np.full(64,-np.inf)
            np.maximum.at(best,end,total)
            ok=total>=best[end]-EPS
            old,add,end=old[ok],add[ok],end[ok]
            quality=second[old]+tie[add]
            second=np.full(64,-np.inf)
            np.maximum.at(second,end,quality)
            win=quality>=second[end]-EPS
            route=np.full(64,-1)
            route[end[win]]=add[win]
            back.append(route)
            if witnesses:
                history.append(prev)
                local_scores.append(score)
        if not np.isfinite(best[63]):
            return None
        mask=63
        selected=[]
        for group,route in reversed(list(zip(order,back))):
            subset=route[mask]
            selected.extend(chosen[group*6+s] for s in range(6) if subset&(1<<s))
            mask ^= subset
        kit=tuple(sorted((self.items[i] for i in selected),key=lambda g:g.slot))
        value=best[63]+self.naked[metric]
        if not witnesses:
            return kit,value
        by_code=defaultdict(list)
        for i in tied:
            by_code[self.codes[i]].append(i)
        def walk(pos,mask,target):
            if mask==0:
                yield ()
                return
            if pos<0:
                return
            subset=mask
            while True:
                before=history[pos][mask^subset]
                if np.isfinite(before) and abs(before+local_scores[pos][subset]-target)<=EPS:
                    groups=[by_code[order[pos]*6+s] for s in range(6) if subset&(1<<s)]
                    for prefix in walk(pos-1,mask^subset,before):
                        for suffix in product(*groups):
                            yield prefix+suffix
                if not subset:break
                subset=(subset-1)&mask
        return kit,value,walk(len(order)-1,63,best[63])


def minimal_limits(panel, rivals, metric):
    """Minimize entered endpoints, then the number of sliders, under the UI precision."""
    if not rivals:
        return {}, 1
    values = np.asarray(rivals)
    endpoints = []
    for dim in (3, 0, 6, 1, 2, 4, 5, 7):
        if dim == metric:
            continue
        lo, hi = outward(panel[dim])
        for side, bound, outside in ((0, lo, values[:, dim] < lo - .05 - EPS),
                                     (1, hi, values[:, dim] > hi + .05 + EPS)):
            if outside.any():
                excluded = int.from_bytes(np.packbits(outside, bitorder="little").tobytes(), "little")
                endpoints.append((dim, side, float(bound), excluded))
    remaining = len(rivals)
    best_rank = (remaining, 0, 0)
    best = {}
    for size in range(1, min(len(endpoints), 8) + 1):
        for choices in combinations(endpoints, size):
            dims = {choice[0] for choice in choices}
            if len(dims) > 4:
                continue
            excluded = 0
            for _, _, _, mask in choices:
                excluded |= mask
            rank = (remaining - excluded.bit_count(), size, len(dims))
            if rank < best_rank:
                best_rank = rank
                best = {}
                for dim, side, value, _ in choices:
                    best.setdefault(NAMES[dim], [None, None])[side] = value
        if best_rank[0] == 0:
            break
    return best, 1 + best_rank[0]


def certify(index, kit, metric, four, *, max_ties=20000, pair=None, require_unique=False):
    """Prove rank against the entered set filters, before any numeric limits."""
    panel = display_panel(index.base, kit, index.bonuses)
    mains = [main_stat(kit[i]) for i in (1, 3, 5)]
    result = index.best(metric, mains, four, witnesses=True, pair=pair)
    proof = dict(metric=NAMES[metric], four_filter=four, pair_filter=pair)
    if result is None:
        return dict(proof, verified=False, reason="套装与主属性条件无解")
    best, top, rivals = result
    target_keys = {g.key for g in kit}
    if abs(panel[metric] - top) > EPS:
        return dict(proof, top=float(top), goal=float(panel[metric]), verified=False,
                    blocker=[g.key for g in best if g.key not in target_keys],
                    reason="目标未达该指标的全库最高分")
    ties = 0
    seen = False
    differences = []
    for ids in rivals:
        ties += 1
        row = [index.items[i] for i in ids]
        if {g.key for g in row} == target_keys:
            seen = True
        elif require_unique:
            return dict(proof, verified=False, blocker=[g.key for g in row if g.key not in target_keys],
                        reason="有其他六件并列最高分")
        else:
            differences.append(display_panel(index.base, row, index.bonuses))
        if ties > max_ties:
            return dict(proof, verified=False, top=float(top), reason="同分解过多，未完成唯一性核验")
    if not seen:
        raise ValueError("预筛最大值包含关系验证失败")
    limits, count = minimal_limits(panel, differences, metric)
    return dict(proof, top=float(top), pre_ties=ties, at_best_after_limits=count,
                verified=count == 1, cutoff_independent=ties == 1, limits=limits)
