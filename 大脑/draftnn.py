"""阵容价值网络的 numpy 推理：单体、整队、对位。"""
import json
import math
from pathlib import Path
import numpy as np
import feat


def pf_arr(name, hp, atk, de, spd, cr, cd, hit, res):
    b = feat.BASE[name]
    hp, atk, de, spd, cr, cd, hit, res = (np.asarray(x, float) for x in (hp, atk, de, spd, cr, cd, hit, res))
    o = np.ones_like(hp)
    return np.stack([np.log(atk / 5000), np.minimum(cr, 1.2) - .5, cd - .8, np.log(atk * (1 + np.minimum(cr, 1) * cd) / 8000),
                     2 * np.log(hp / 17000), 2 * np.log(de / 700), 3 * np.log(spd / 150), np.minimum(hit, 1.5) - .3, np.minimum(res, 1.5) - .3,
                     o * (b[1] - 2900) / 500, o * (b[3] - 115) / 8], -1)


def pf_panel(name, p):
    return pf_arr(name, p['hp'], p['attack'], p['defense'], p['speed'], p['crit'], p['crit_damage'], p['effect_hit'], p['effect_resist'])


def split(p, n):
    if n == p.shape[-1]:
        return p
    c = p[..., 9:10] > -.2
    return np.concatenate([p * c, p * ~c], -1)


class DN:
    def __init__(self, path):
        path = Path(path)
        z = np.load(path)
        info = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        self.HI = {n: i for i, n in enumerate(info['heroes'])}
        self.SI = {n: i for i, n in enumerate(info['souls'])}
        self.leaders, self.actives = info['leaders'], info['actives']
        self.AI = {a: i for i, a in enumerate(self.actives)}
        self.n = 1 + max(int(k.split('.')[0]) for k in z.files)
        self.m = [{k.split('.', 1)[1]: z[k].astype(np.float64) for k in z.files if k.startswith(f'{i}.')} for i in range(self.n)]

    def h(self, name):
        return self.HI[name]

    def s(self, soul):
        return self.SI.get(soul, self.SI['散件'])

    def unit(self, h, s, p):
        """h,s: (N,) p: (N,11) → [(标量 (N,), 向量 (N,V))]*模型数"""
        out = []
        for m in self.m:
            x = np.concatenate([m['h.weight'][h], m['s.weight'][s], p], -1)
            y = np.maximum(x @ m['u1.weight'].T + m['u1.bias'], 0) @ m['u2.weight'].T + m['u2.bias']
            out.append((y[:, 0] + m['hb.weight'][h, 0] + m['sb.weight'][s, 0] + split(p, m['pl.weight'].shape[1]) @ m['pl.weight'][0], y[:, 1:]))
        return out

    def act_vec(self, leader, acts):
        a = np.zeros(len(self.leaders) + len(self.actives))
        a[self.leaders.index(leader)] = 1
        for x in acts:
            if x in self.AI:
                a[len(self.leaders) + self.AI[x]] = 1
        return a

    def team(self, us, combos, avecs, enemy=None, h=None):
        """us: unit() 结果；combos: (C,k) 下标；avecs: (A,32)。返回 (C,A) 平均分。enemy: 每模型一个敌方向量和"""
        tot = 0
        dup = 0
        if h is not None:
            c = h[combos]
            dup = ((c[:, :, None] == c[:, None, :]).sum((1, 2)) - c.shape[1]) / 2.
        for i, (m, (v, e)) in enumerate(zip(self.m, us)):
            S = v[combos].sum(1); Eo = e[combos].sum(1)
            z = S[:, None] + (avecs @ m['t.weight'][0])[None]
            hx = (Eo / 3) @ m['t1.weight'][:, :Eo.shape[1]].T + m['t1.bias']
            ha = avecs @ m['t1.weight'][:, Eo.shape[1]:].T
            y = np.maximum(hx[:, None] + ha[None], 0) @ m['t2.weight'][0] + m['t2.bias'][0]
            z = z + y
            if h is not None and 'dup' in m:
                z = z + (m['dup'][0] * dup)[:, None]
            if enemy is not None:
                z = z + ((Eo @ (m['M'] - m['M'].T)) @ enemy[i])[:, None] / 5
            tot = tot + z
        return tot / self.n
