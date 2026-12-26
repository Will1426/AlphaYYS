"""配装。对每只式神在若干套装、属性取向下做坐标上升，按优先级依次占用御魂。"""
import itertools
import math
import numpy as np

STATS = ['attack_flat', 'attack_rate', 'hp_flat', 'hp_rate', 'defense_flat', 'defense_rate',
         'speed', 'crit_rate', 'crit_damage', 'effect_hit', 'effect_resist']
SI = {k: i for i, k in enumerate(STATS)}
SINGLE = {1: (1, .08), 2: (3, .08), 3: (5, .16), 4: (7, .08), 5: (9, .08), 6: (10, .08)}
TWO = {}
for names, stat, v in [
    ('雪幽魂 招财猫 反枕 日女巳时 木魅 珍珠 魅妖 雨降 出世螺 火之车 奉海图', 5, .30),
    ('地藏像 涅槃之火 被服 镜姬 钟灵 薙魂 树妖 夜啼石 涂佛 恶楼 叠叩', 3, .15),
    ('蝠翼 轮入道 狰 鸣屋 心眼 阴摩罗 狂骨 尘冢 兵主部 贝吹坊 隐念', 1, .15),
    ('三味 网切 伤魂鸟 破势 镇墓兽 针女 片叶之苇 青女房 海月火玉 应声虫', 7, .15),
    ('魍魉之匣 骰子鬼 返魂香 幽谷响 夜送犬 共潜 钓瓶火', 10, .15),
    ('火灵 蚌精 飞缘魔 油赤子 遗念火 元兴寺', 9, .15),
    ('无刀取', 8, .20)]:
    for n in names.split():
        TWO[n] = (stat, v)
NORMAL = list(TWO)
NI = {n: i for i, n in enumerate(NORMAL)}
BON = np.zeros((len(NORMAL) + 1, 11))
for n, (s, v) in TWO.items():
    BON[NI[n], s] = v
NONE = len(NORMAL)
PATTERNS = list(itertools.combinations(range(6), 4))


class Pool:
    def __init__(self, items):
        n = len(items)
        self.ids = [it['id'] for it in items]
        self.X = np.zeros((n, 11))
        self.setid = np.full(n, NONE)
        self.slot = np.array([it['slot'] - 1 for it in items])
        for i, it in enumerate(items):
            for _, stat, _, v in it['lines']:
                self.X[i, SI[stat]] += float(v)
            sa = it.get('single_attr')
            if sa:
                s, v = SINGLE[int(sa)]
                self.X[i, s] += v
            self.setid[i] = NI.get(it['name'], NONE)
        self.free = np.ones(n, bool)
        self.by = [np.where(self.slot == s)[0] for s in range(6)]


def panel(b, S):
    """b: 基础面板数组 hp atk def spd crit cd hit res ; S: (...,11)"""
    hp = b[0] * (1 + S[..., 3]) + S[..., 2]
    atk = b[1] * (1 + S[..., 1]) + S[..., 0]
    de = b[2] * (1 + S[..., 5]) + S[..., 4]
    return hp, atk, de, b[3] + S[..., 6], b[4] + S[..., 7], b[5] - 1 + S[..., 8], b[6] + S[..., 9], b[7] + S[..., 10]


def score(b, S, w):
    if callable(w):
        return w(S)
    hp, atk, de, spd, cr, cd, hit, res = panel(b, S)
    c = np.minimum(cr, 1.0)
    return (w['dmg'] * np.log(atk * (1 + c * cd)) + w['spd'] * np.log(spd)
            + w['ehp'] * np.log(hp * (300 + de)) + w['hit'] * np.minimum(hit, w.get('hitcap', 1.2))
            + w['res'] * np.minimum(res, 1.2) + w.get('hp', 0) * np.log(hp) + w.get('def', 0) * np.log(de)
            + w.get('crit', 0) * np.minimum(cr, 1.2) + w.get('atk', 0) * np.log(atk) + w.get('cd', 0) * cd)


def base(u):
    p = u['bare']
    return np.array([p['hp'], p['attack'], p['defense'], p['speed'], p['crit'], p['crit_damage'], p['effect_hit'], p['effect_resist']])


def best(pool, b, w, sets, sweeps=2, need4=True, pats=4):
    """sets: {套装名: 加分}。返回 (分数, 物品下标列表, 套装名)"""
    X, sid = pool.X, pool.setid
    fr = [ix[pool.free[ix]] for ix in pool.by]
    if any(len(f) == 0 for f in fr):
        return None
    # 起点：以当前权重线性化
    S0 = np.array([486, .5, 2052, .5, 104, .2, 60, .4, .4, .1, .1])
    g = np.zeros(11)
    f0 = score(b, S0, w)
    for k in range(11):
        h = 1e-3 * (abs(S0[k]) + .1)
        T = S0.copy(); T[k] += h
        g[k] = (score(b, T, w) - f0) / h
    lin = X @ g
    # 预筛
    cand_any = []
    for s in range(6):
        ix = fr[s]
        k = min(len(ix), 60)
        cand_any.append(ix[np.argpartition(-lin[ix], k - 1)[:k]])
    out = None
    for name, bonus in sets.items():
        q = NI[name]
        cs = []
        for s in range(6):
            ix = fr[s][sid[fr[s]] == q]
            if len(ix) > 14:
                ix = ix[np.argpartition(-lin[ix], 13)[:14]]
            cs.append(ix)
        have = [s for s in range(6) if len(cs[s])]
        if len(have) < 4:
            continue
        ba = [cs[s][np.argmax(lin[cs[s]])] if len(cs[s]) else -1 for s in range(6)]
        an = [cand_any[s][np.argmax(lin[cand_any[s]])] for s in range(6)]
        pl = []
        for p in PATTERNS:
            if all(s in have for s in p):
                v = sum(lin[ba[s]] for s in p) + sum(lin[an[s]] for s in range(6) if s not in p)
                pl.append((-v, p))
        pl.sort()
        for _, p in pl[:pats]:
            cur = [ba[s] if s in p else an[s] for s in range(6)]
            off = [s for s in range(6) if s not in p]
            val = -1e9
            for _ in range(sweeps):
                for s in range(6):
                    ix = cs[s] if s in p else cand_any[s]
                    rest = [cur[t] for t in range(6) if t != s]
                    R = X[rest].sum(0) + BON[q]
                    if s in off:
                        o = [t for t in off if t != s][0]
                        so = sid[cur[o]]
                        same = (sid[ix] == so) & (so != NONE) & (so != q)
                        S = X[ix] + R + same[:, None] * BON[so]
                    else:
                        a, c = off
                        S = X[ix] + R
                        if sid[cur[a]] == sid[cur[c]] and sid[cur[a]] not in (NONE, q):
                            S = S + BON[sid[cur[a]]]
                    v = score(b, S, w)
                    j = int(np.argmax(v))
                    cur[s] = ix[j]
                    val = v[j]
            val += bonus
            if out is None or val > out[0]:
                out = (float(val), list(cur), name)
    if out is None or not need4:
        cur = [cand_any[s][np.argmax(lin[cand_any[s]])] for s in range(6)]
        val = -1e9
        for _ in range(2):
            for s in range(6):
                R = X[[cur[t] for t in range(6) if t != s]].sum(0)
                v = score(b, X[cand_any[s]] + R, w)
                j = int(np.argmax(v)); cur[s] = cand_any[s][j]; val = v[j]
        if out is None or val > out[0]:
            out = (float(val), list(cur), '散件')
    return out


def stats_of(pool, b, idx):
    S = pool.X[idx].sum(0)
    ids = pool.setid[idx]
    for q in set(ids.tolist()):
        if q != NONE and (ids == q).sum() >= 2:
            S = S + BON[q]
    return panel(b, S)
