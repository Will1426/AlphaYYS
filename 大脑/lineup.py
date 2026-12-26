"""阵容强度模型（自对战回归得到的系数）及据此配装、选人。"""
import itertools
import json
import math
import time
import numpy as np
import gear
import feat

PN = ['atk', 'crit', 'cd', 'dps', 'hp', 'def', 'spd', 'hit', 'res']
LEAD_ACT = {'晴明': [1004, 1005, 1007, 1008, 1009, 1011], '神乐': [1102, 1104, 1105, 1107, 1111], '八百比丘尼': [1202, 1203, 1204, 1208],
            '源博雅': [1302, 1304, 1305], '源赖光': [1502, 1503, 1504, 1507], '藤原道长': [1602, 1603, 1604, 1607]}
LO = np.array([-.75, -.5, -.3, -.6, -.8, -.7, -.9, -.3, -.3])
HI = np.array([.85, .7, 1.6, 1.0, 1.9, 1.6, 1.4, 1.2, 1.2])


def pf(hp, atk, de, spd, cr, cd, hit, res):
    c = np.minimum(cr, 1)
    return np.stack([np.log(atk / 5000), np.minimum(cr, 1.2) - .5, cd - .8, np.log(atk * (1 + c * cd) / 8000), 2 * np.log(hp / 17000),
                     2 * np.log(de / 700), 3 * np.log(spd / 150), np.minimum(hit, 1.5) - .3, np.minimum(res, 1.5) - .3], -1)


def pf_panel(p):
    return pf(*(np.float64(p[k]) for k in ('hp', 'attack', 'defense', 'speed', 'crit', 'crit_damage', 'effect_hit', 'effect_resist')))


class Lineup:
    def __init__(self, coef, rng=None, noise=0.):
        """noise>0 时按标准误抽一套系数（探索用）"""
        self.c = {}
        for k, (b, s) in coef.items():
            self.c[k] = b + (noise * s * rng.gauss(0, 1) if noise else 0.)
        g = self.c.get
        self.P = {c: np.array([g(f'p|{c}|{k}', 0.) for k in PN]) for c in 'AS'}
        self.Q = {c: np.array([g(f'q|{c}|{k}', 0.) for k in PN]) for c in 'AS'}
        self.souls = {n: g('s|' + n, 0.) for n in gear.NORMAL}
        self.s0 = g('s|散件', 0.)
        self.dup = g('dup|', -.8)
        self.sl = {}
        A = []
        for l, xs in LEAD_ACT.items():
            for x in itertools.combinations(xs, 2):
                A.append((g('l|' + l, 0.) + sum(g(f'a|{y}', 0.) for y in x) + g('aa|%d|%d' % tuple(sorted(x)), 0.), l, x))
        self.lead = sorted(A, reverse=True)

    def cls(self, n):
        return 'A' if feat.BASE[n][1] >= 2800 else 'S'

    def slope(self, n):
        r = self.sl.get(n)
        if r is None:
            c = self.cls(n)
            r = self.sl[n] = (self.P[c] + np.array([self.c.get(f'ph|{n}|{k}', 0.) for k in PN]), self.Q[c], self.c.get('h|' + n, 0.))
        return r

    def value(self, n, x):
        """式神 n 在面板特征 x(...,9) 下的强度，不含御魂"""
        p, q, h = self.slope(n)
        y = np.clip(x, LO, HI)
        return h + x @ p * 1. + (y * y) @ q

    def soul(self, n, s):
        return (self.souls.get(s, self.s0) if s != '散件' else self.s0) + self.c.get(f'hs|{n}|{s}', 0.) + self.c.get(f'sc|{self.cls(n)}|{s}', 0.)

    def pair(self, a, b):
        if a == b:
            return self.dup + self.c.get('dh|' + a, 0.)
        if a > b:
            a, b = b, a
        return self.c.get(f'pr|{a}|{b}', 0.)

    def match(self, a, e):
        if a == e:
            return 0.
        return self.c.get(f'm|{a}|{e}', 0.) if a < e else -self.c.get(f'm|{e}|{a}', 0.)

    def best_team(self, names, vals, k=5, fixed=0, enemy=()):
        """names/vals: 候选；前 fixed 个必选。返回按分数排序的 (分数, 组合)"""
        n = len(names)
        M = np.array([[self.pair(a, b) if i != j else 0. for j, b in enumerate(names)] for i, a in enumerate(names)])
        v = np.array(vals) + np.array([sum(self.match(a, e) for e in enemy) for a in names])
        fx = tuple(range(fixed))
        C = np.array([fx + c for c in itertools.combinations(range(fixed, n), min(k, n) - fixed)])
        T = v[C].sum(1)
        for i, j in itertools.combinations(range(C.shape[1]), 2):
            T = T + M[C[:, i], C[:, j]]
        if any(k.startswith('cl|') for k in self.c):
            at = np.array([self.cls(x) == 'A' for x in names])
            T = T + np.array([self.c.get(f'cl|{i}', 0.) for i in range(6)])[at[C].sum(1)]
        return C, T


def fit(pool, L, u, sweeps, pats, k, free_eval=None):
    n = u['name']
    obj = lambda S: L.value(n, pf(*gear.panel(b, S)))
    b = gear.base(u)
    ss = sorted(((L.soul(n, s) - L.soul(n, '散件'), s) for s in gear.NORMAL), reverse=True)[:k]
    o = gear.best(pool, b, obj, {s: v for v, s in ss}, sweeps=sweeps, need4=False, pats=pats)
    if o is None:
        return None
    return o[0] + L.soul(n, '散件'), o[1], o[2]


def plan(acc, pool, units, L, t0, limit=5., ncand=28, extra=1, rng=None, fast=False):
    need = acc['min_species']
    if fast:
        ncand = 18
    first, copies = {}, {}
    for u in units:
        first.setdefault(u['name'], u); copies.setdefault(u['name'], []).append(u)
    q = []
    for n, u in first.items():
        b = u['bare']
        x = pf(*(np.float64(z) for z in (b['hp'] * 1.35, b['attack'] * 1.8 + 500, b['defense'] * 1.3 + 100, b['speed'] + 25, b['crit'] + .5, 1.1, b['effect_hit'] + .15, b['effect_resist'] + .15)))
        q.append((float(L.value(n, x)), n))
    q.sort(reverse=True)
    cand = []
    for v, n in q[:ncand]:
        o = fit(pool, L, first[n], 1, 1, 3 if fast else 5)
        if o is None:
            continue
        for u in copies[n][:2]:
            cand.append((o[0], u))
        if time.time() - t0 > limit * .4:
            break
    cand.sort(key=lambda x: -x[0])
    L.ban_pick = None
    mode = L.c.get('ban|smart', 0.)
    if acc.get('mode') == 'ban' and mode:
        # 禁用一只对手很可能放进核心、而自己绕开代价最小的式神；配装时就不用它
        ns = [u['name'] for _, u in cand[:17]]; vs = [v for v, _ in cand[:17]]
        C, T = L.best_team(ns, vs)
        bi = C[int(np.argmax(T))]; full = float(T.max())
        cost = {}
        for n in {ns[i] for i in bi}:
            keep = [i for i, x in enumerate(ns) if x != n]
            cost[n] = full - float(L.best_team([ns[i] for i in keep], [vs[i] for i in keep])[1].max())
        if mode < 1.5:
            x = min(cost, key=cost.get)
        else:
            x = max(cost, key=lambda n: L.c.get('h|' + n, 0.))
        L.ban_pick = x
        cand = [c for c in cand if c[1]['name'] != x]
        q = [z for z in q if z[1] != x]; ncand = min(ncand, len(q))
    top = cand[:17]
    C, T = L.best_team([u['name'] for _, u in top], [v for v, _ in top])
    core = [top[i] for i in C[int(np.argmax(T))]]
    core.sort(key=lambda x: -x[0])
    ids = {u['id'] for _, u in core}
    # 给核心分配：多种顺序取总分最高，再逐只重配
    res = None
    orders = [core]
    if len(pool.ids) <= 1500 and not fast:
        orders += [core[::-1], core[2:] + core[:2]]
    for od in orders:
        pool.free[:] = True
        got = {}
        for v, u in od:
            o = fit(pool, L, u, 1, 2, 5 if fast else 8)
            if o is None:
                break
            got[u['id']] = (o, u); pool.free[o[1]] = False
        if len(got) < 5:
            continue
        for _ in range(1 if fast else 2):
            for i, (o, u) in list(got.items()):
                if time.time() - t0 > limit:
                    break
                pool.free[o[1]] = True
                o2 = fit(pool, L, u, 1, 2, 7) if fast else fit(pool, L, u, 2, 4, 12)
                if o2 is not None and o2[0] > o[0]:
                    got[i] = (o2, u); o = o2
                pool.free[o[1]] = False
        tot = sum(o[0] for o, _ in got.values())
        if res is None or tot > res[0]:
            res = (tot, got)
    pool.free[:] = True
    out = []
    for o, u in res[1].values():
        pool.free[o[1]] = False
        out.append((u, o[1]))
    names = {u['name'] for u, _ in out}
    k = 0
    for v, u in cand + [(0, first[n]) for _, n in q[ncand:]]:
        if u['id'] in ids or (k >= extra and len(names) >= need):
            continue
        if k >= extra and u['name'] in names:
            continue
        o = fit(pool, L, u, 1, 1 if fast or time.time() - t0 > limit else 2, 3 if fast else 6)
        if o is None:
            continue
        pool.free[o[1]] = False
        out.append((u, o[1])); names.add(u['name']); k += 1
        if k >= extra and len(names) >= need:
            break
    return {'plan': [{'unit': u['id'], 'items': [pool.ids[i] for i in ix]} for u, ix in out]}
