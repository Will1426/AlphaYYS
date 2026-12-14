"""Exact inverse loadout search. All displayed rates are percentages, including uncapped crit."""
from collections import Counter
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import ceil, floor, prod
import numpy as np

from import_inventory import SUPPORT_SETS
from optimizer_inventory import FIELDS, STAT_NAMES, stat_sum, validate_six

EPS = 1e-7
NAMES = ("生命","攻击","防御","速度","暴击","暴击伤害","效果命中","效果抵抗")
SCALE = np.array([1.,1.,1.,1.,100.,100.,100.,100.])
PAIR_NAMES = {"hp_rate":"生命加成","attack_rate":"攻击加成","defense_rate":"防御加成","crit_rate":"暴击",
              "crit_damage":"暴击伤害","effect_hit":"效果命中","effect_resist":"效果抵抗"}


def main_stat(item):
    return next(stat for kind,stat,_,_ in item.lines if kind=="main")


def target_sets(six, bonuses):
    counts=Counter(i.name for i in six)
    four=next((n for n,k in counts.items() if k>=4 and n in bonuses),None)
    if four is None:
        return None,None,None
    counts[four]-=4
    pair=next((n for n,k in counts.items() if k==2 and n not in SUPPORT_SETS),None)
    return four,pair,PAIR_NAMES[bonuses[pair][0]] if pair in bonuses else pair


def display_panel(base,items,bonuses):
    # The simulator caps battle crit at 100%. The calculator shows equipment crit above 100%.
    return (np.asarray(base.naked)+base.contribution(stat_sum(items,bonuses)))*SCALE


def outward(value):
    lo=floor(value*10+1e-7)/10
    hi=ceil(value*10-1e-7)/10
    return (max(0.,lo),hi if hi>lo else lo+.1)


class Proof:
    def __init__(self,items,base,bonuses,target,exclude=(),unused=False):
        validate_six(target)
        self.base,self.bonuses,self.target=base,bonuses,tuple(sorted(target,key=lambda g:g.slot))
        self.panel=display_panel(base,self.target,bonuses)
        self.four,self.pair,self.bucket=target_sets(self.target,bonuses)
        forbidden=set(exclude)
        if forbidden.intersection(g.identity for g in target):
            raise ValueError("前序排除与目标御魂冲突")
        self.items=[g for g in items if not g.garbage and g.account==target[0].account and g.stars==6 and g.level==15 and g.identity not in forbidden
                    and (not unused or g.owner is None) and (g.slot%2 or main_stat(g)==main_stat(self.target[g.slot-1]))]
        self.ids={g.identity:i for i,g in enumerate(self.items)}
        self.wanted=tuple(self.ids[g.identity] for g in self.target)
        self.groups=tuple(np.array([i for i,g in enumerate(self.items) if g.slot==slot],dtype=int) for slot in range(1,7))
        self.raw=np.asarray([base.contribution(stat_sum((g,),{})) for g in self.items])*SCALE
        self.naked=np.asarray(base.naked)*SCALE
        self.bonus={name:np.array(base.contribution({stat:v}))*SCALE for name,(stat,v) in bonuses.items()}
        self.zero=np.zeros(8)

    def masks(self):
        if not self.four:
            yield self.groups
            return
        names=np.array([g.name for g in self.items])
        for n in range(4,7):
            if self.pair and n==5: continue
            for mask in combinations(range(6),n):
                groups=tuple(g[(names[g]==self.four) if j in mask else (names[g]!=self.four)] for j,g in enumerate(self.groups))
                if not all(len(g) for g in groups):continue
                if self.pair:
                    if n==6:
                        if self.bucket==PAIR_NAMES[self.bonuses[self.four][0]]:yield groups
                    elif n==4:
                        others=[j for j in range(6) if j not in mask]
                        eligible=set(names[groups[others[0]]]) & set(names[groups[others[1]]])
                        for name in sorted(eligible):
                            if (PAIR_NAMES[self.bonuses[name][0]] if name in self.bonuses else name)==self.bucket:
                                yield tuple(g[names[g]==name] if j in others else g for j,g in enumerate(groups))
                else:
                    yield groups

    def hypotheses(self,groups,dims):
        def v(name):
            return tuple(self.bonus.get(name,self.zero)[list(dims)])
        zero=(0.,)*len(dims)
        if self.four:
            majority=sum(self.items[g[0]].name==self.four for g in groups)
            fixed=np.asarray(v(self.four))*(1+int(majority==6))
            tail=[g for g in groups if self.items[g[0]].name!=self.four]
            candidates={zero}
            if len(tail)==2:
                a,b=({self.items[i].name for i in g} for g in tail)
                candidates.update(v(n) for n in a & b)
                if len(a)==len(b)==1 and a==b: candidates={v(next(iter(a)))}
            return sorted({tuple(fixed+bonus) for bonus in candidates})
        variants={v(n) for n in self.bonuses}|{zero}
        return sorted({tuple(sum(z) for z in zip(*t)) for t in combinations_with_replacement(variants,3)})

    def verify(self,dimensions, engine=None, *, display_margin=.05):
        dims=tuple(dimensions)
        limits=[outward(self.panel[i]) for i in dims]
        lower=np.array([p[0]-display_margin-EPS for p in limits]); upper=np.array([p[1]+display_margin+EPS for p in limits])
        picked=set()
        def check(indices):
            indices=tuple(sorted(indices,key=lambda i:self.items[i].slot))
            if indices in picked:return
            vector=display_panel(self.base,[self.items[i] for i in indices],self.bonuses)[list(dims)]
            if np.all(vector>=lower) and np.all(vector<=upper):
                picked.add(indices)
        for groups in self.masks():
            if engine is None:
                for ids in product(*groups):check(ids)
                continue
            # Each projected set bonus is a superset; final reconstruction verifies actual named sets.
            for bonus in self.hypotheses(groups,dims):
                low=lower-self.naked[list(dims)]-bonus
                high=upper-self.naked[list(dims)]-bonus
                for ids in engine.find(self.raw[:,dims],groups,low,high):
                    check(ids)
        if self.wanted not in picked:
            raise ValueError("全库反验未找回目标，请检查范围或库存版本")
        return limits,picked
