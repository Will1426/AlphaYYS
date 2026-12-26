"""操作打分：手写特征的线性组合，加上每个技能、目标式神的偏置。
参数由整局扰动的自对战回归得到：练习时每局给参数加一组固定扰动，看胜负与扰动的关系。"""
import json
import math
import zlib
from pathlib import Path
import feat

HERE = Path(__file__).resolve().parent
MU0 = {'v': 14.}
SIG = {'v': 5., 'basic': 1.5, 'cost': .5, 'thp': 1.5, 'kill': 1., 'tlead': 1., 'tsum': 1., 'tbar': 1., 'tatk': 1., 'tdef': 1., 'tbuff': .7, 'tdeb': .7, 'tctrl': .7,
       'ahp': 2., 'aatk': 1., 'aself': 1., 'abar': 1., 'lowf': .7, 'aoe': 3., 'fr': 3.}
CLS = {'k': 1.5, 'e': 1., 'u': 1., 'o': 1.5, 'x': 1.5, 'y': 1.5}


def sigma(n):
    return SIG[n] if n in SIG else CLS[n[0]]


def game_key(ours):
    """由本方备战面板得到的本局标识，日志里可以重算。"""
    return zlib.crc32(json.dumps([[u['id'], round(u['panel']['speed'], 4), round(u['panel']['attack'], 2), round(u['panel']['hp'], 1)] for u in ours]).encode())


def eps(key, name):
    a = zlib.crc32(f'{key}:{name}:a'.encode()); b = zlib.crc32(f'{key}:{name}:b'.encode())
    u, v = (a + .5) / 4294967296., (b + .5) / 4294967296.
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


class Pilot:
    def __init__(self, mu=None, scale=0.):
        self.mu = dict(MU0)
        if mu:
            self.mu.update(mu)
        self.scale = scale
        self.key = 0
        self.c = {}

    def begin(self, ours):
        self.key = game_key(ours)
        self.c = {}

    def w(self, n):
        r = self.c.get(n)
        if r is None:
            r = self.mu.get(n, 0.)
            if self.scale:
                r += self.scale * sigma(n) * eps(self.key, n)
            self.c[n] = r
        return r

    def feats(self, d, e):
        """每个动作 → {参数名: 特征值}"""
        sc = d['screen']; seats = sc['seats']; F = e['F']; AF = e['AF']; K = feat.NSK
        actor = sc['actor'] or 0
        me = seats[actor]
        myhp = me['hp'] / 480.
        us = sc['usable']
        maxatk = max([s['panel']['attack'] for s in seats if s['ours'] and s['alive'] and 'panel' in s] + [1])
        out = []
        for j, a in enumerate(d['actions'][:feat.MAXA]):
            x = AF[j, K:]
            f = {'v': float(x[8]), 'fr': float(x[3]), 'aoe': float(x[5]), 'kill': float(x[4])}
            sid = a['id']; t = a['target']
            cost = x[1] * 4.
            f[f'k:{sid}'] = 1.
            f[f'x:{sid}'] = 2 * (myhp - .6)
            if x[0]: f['basic'] = 1.
            if cost:
                f['cost'] = cost
                f[f'y:{sid}'] = (us - 5.) / 3.
                if us - cost < 2: f['lowf'] = 1.
            if a['option'] is not None: f[f"o:{sid}:{a['option']}"] = 1.
            if t is not None and t < len(seats) and t < feat.MAXS:
                s = seats[t]; g = F[t]
                if not s['ours']:
                    f['thp'] = float(g[2] + min(g[5], 1)); f['tbar'] = float(g[4]) - .5
                    if g[7]: f['tlead'] = 1.
                    elif g[8]: f['tsum'] = 1.
                    f['tatk'] = 2 * float(g[14]); f['tdef'] = float(g[13] + g[15])
                    f['tbuff'] = float(g[10]) * 1.7; f['tdeb'] = float(g[11]) * 1.7; f['tctrl'] = float(min(g[12], 2))
                    f['e:' + s['species']] = 1.
                else:
                    f['ahp'] = float(1 - g[2]); f['abar'] = float(g[4]) - .5
                    if t == actor: f['aself'] = 1.
                    f['aatk'] = s['panel']['attack'] / maxatk if 'panel' in s else 0.
                    f['u:' + s['species']] = 1.
            out.append(f)
        return out

    def scores(self, d, e):
        w = self.w
        return [sum(v * w(k) for k, v in f.items()) for f in self.feats(d, e)]
