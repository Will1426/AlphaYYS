"""整套决策：配装、禁选、翻牌、主角、操作。"""
import json
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import gear
import feat
import infer
import draftnn
import pilot
import lineup
import itertools

HERE = Path(__file__).resolve().parent


def load(name, default):
    p = HERE / name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default


CFG = load('config.json', {})
RATE = load('rating.json', {})
DPS_SETS = '破势 针女 狂骨 心眼 鸣屋 网切 隐念 尘冢 海月火玉 无刀取 兵主部 贝吹坊 片叶之苇 伤魂鸟 轮入道 青女房 应声虫 蝠翼 火之车 镇墓兽 阴摩罗 狰'.split()
SUP_SETS = '招财猫 火灵 薙魂 蚌精 被服 地藏像 涂佛 树妖 珍珠 共潜 钓瓶火 遗念火 青女房 涅槃之火 夜啼石 奉海图 油赤子 出世螺 雨降 火之车 木魅 镜姬 日女巳时 返魂香 骰子鬼 幽谷响 三味 恶楼 夜送犬'.split()
CON_SETS = '钟灵 魅妖 雪幽魂 反枕 魍魉之匣 飞缘魔 元兴寺 日女巳时 火灵 招财猫 遗念火 蚌精'.split()


LEAD_ACT = {'晴明': [1004, 1005, 1007, 1008, 1009, 1011], '神乐': [1102, 1104, 1105, 1107, 1111], '八百比丘尼': [1202, 1203, 1204, 1208],
            '源博雅': [1302, 1304, 1305], '源赖光': [1502, 1503, 1504, 1507], '藤原道长': [1602, 1603, 1604, 1607]}


class Bot:
    def __init__(self):
        self.rng = random.Random(int.from_bytes(os.urandom(8), 'little') if CFG.get('explore') else 7)
        self.explore = CFG.get('explore', 0)
        self.step = 0
        self.t0 = time.time()
        w = HERE / 'net.npz'
        self.net = infer.Ensemble(sorted(HERE.glob('net*.npz'))) if w.exists() else None
        self.pilot = pilot.Pilot(load('act.json', None), CFG.get('pnoise', 1.) if self.explore else 0.)
        w = HERE / 'draft.npz'
        self.dn = draftnn.DN(w) if w.exists() else None
        if self.dn is not None and self.explore and self.rng.random() < .5:
            self.dn.m = [self.rng.choice(self.dn.m)]; self.dn.n = 1
        c = load('lineup.json', None)
        nz = CFG.get('noise', 0.) if self.explore else 0.
        self.tag = 'main'
        pool = sorted((HERE / 'pool').glob('*.json')) if self.explore and (HERE / 'pool').exists() else []
        if pool:
            f = self.rng.choice(pool); c = json.loads(f.read_text(encoding='utf-8')); self.tag = f.stem
            if self.rng.random() > CFG.get('pnoisy', .4): nz = 0.
        self.nz0 = nz
        self.L = lineup.Lineup(c, self.rng, nz) if c else None

    # ---------- 配装 ----------
    def rate(self, k, d=0.):
        v = RATE.get(k)
        return v[0] if v else d

    def soft(self, xs, vals, beta):
        z = np.array(vals, float) * beta
        p = np.exp(z - z.max()); p /= p.sum()
        return self.rng.choices(range(len(xs)), weights=p.tolist())[0]

    def gear(self, acc):
        t0 = time.time()
        pool = gear.Pool(acc['items'])
        bans = set(acc.get('public_bans') or [])
        units = [u for u in acc['units'] if u['raised'] and u['name'] not in bans]
        if self.explore and self.rng.random() < CFG.get('pexp', 1.0):
            return self.gear_explore(acc, pool, units, t0)
        if self.L is not None:
            extra = CFG.get('extra_ban', 3) if acc.get('mode') == 'ban' else CFG.get('extra', 1)
            return lineup.plan(acc, pool, units, self.L, t0, extra=extra, rng=self.rng, fast=bool(self.explore))
        if self.dn is not None and self.rng.random() < CFG.get('pnn', 1.0):
            return self.gear_nn(acc, pool, units, t0)
        return self.gear_best(acc, pool, units, t0)

    # ---------- 网络配装与选人 ----------
    def all_avecs(self):
        A, meta = [], []
        for l, acts in LEAD_ACT.items():
            for x in itertools.combinations(acts, 2):
                A.append(self.dn.act_vec(l, x)); meta.append((l, x))
        return np.array(A), meta

    def nn_weights(self, h, s, p11, ctx):
        """对某只式神的面板特征求数值梯度，转成配装权重。ctx: 每模型 (其余四只标量和, 向量和), 主角向量"""
        eps = .15
        P = np.repeat(p11[None], 12, 0)
        for k in range(9):
            P[k + 1, k] += eps
        z = self.solo(np.full(12, h), np.full(12, s), P, ctx)
        g = (z[1:10] - z[0]) / eps
        # 特征: ln atk, crit, cd, ln dps, 2ln hp, 2ln def, 3ln spd, hit, res
        f = lambda x, lo: float(max(x, lo))
        return dict(dmg=f(g[3], .15), atk=f(g[0], 0), crit=f(g[1], 0), cd=f(g[2], 0), spd=f(3 * g[6], .2), hp=f(2 * g[4], .3), ehp=0., hit=f(g[7], .02), res=f(g[8], .02), **{'def': f(2 * g[5], .2)})

    def solo(self, h, s, P, ctx):
        """在阵容背景 ctx 下单体的边际价值"""
        us = self.dn.unit(h, s, P)
        tot = 0
        av = ctx['a']
        for (v, e), m, (cv, ce) in zip(us, self.dn.m, ctx['u']):
            n = ce.shape[0]
            hx = ((e + ce) / 3) @ m['t1.weight'][:, :n].T + m['t1.bias'] + m['t1.weight'][:, n:] @ av
            tot = tot + v + np.maximum(hx, 0) @ m['t2.weight'][0]
        return tot / self.dn.n

    def gear_nn(self, acc, pool, units, t0):
        dn = self.dn
        need = acc['min_species']
        ban = acc.get('mode') == 'ban'
        noise = CFG.get('noise', 0.) if self.explore else 0.
        r = self.rng
        limit = CFG.get('gear_time', 6.0)
        # 初始背景：零向量
        A, meta = self.all_avecs()
        V = dn.m[0]['u2.weight'].shape[0] - 1
        ctx = dict(a=A.mean(0), u=[(0., np.zeros(V))] * dn.n)
        gw = dict(dmg=1.3, spd=1.3, hp=1.3, ehp=0., hit=.3, res=.3, **{'def': .8})
        first = {}
        for u in units:
            first.setdefault(u['name'], u)
        names = list(first)
        # 粗筛：用典型面板估计
        q = []
        for n in names:
            b = first[n]['bare']
            q.append(draftnn.pf_arr(n, b['hp'] * 1.45, b['attack'] * 1.6 + 500, b['defense'] * 1.3 + 110, b['speed'] + 45, b['crit'] + .35, .85, b['effect_hit'] + .2, b['effect_resist'] + .25))
        q = np.array(q)
        hs = np.array([dn.h(n) for n in names])
        soulv = {}
        S = len(gear.NORMAL)
        base_v = self.solo(hs, np.full(len(names), dn.s('青女房')), q, ctx)
        if noise:
            self.nz = {n: r.gauss(0, noise * (RATE.get('h:' + n) or [0, .45])[1] / .3) for n in names}
            base_v = base_v + np.array([self.nz[n] for n in names])
        order = np.argsort(-base_v)[:CFG.get('ncand', 26)]
        # 参考背景：前若干名的平均单体
        us = dn.unit(hs[order[:8]], np.full(min(8, len(order)), dn.s('青女房')), q[order[:8]])
        ctx = dict(a=A.mean(0), u=[(0., 4 * e.mean(0)) for v, e in us])
        jit = np.array([r.gauss(0, noise * .4) for _ in range(S + 1)]) if noise else np.zeros(S + 1)

        def souls(h, p11, k):
            z = self.solo(np.full(S + 1, h), np.array([dn.s(n) for n in gear.NORMAL + ['散件']]), np.repeat(p11[None], S + 1, 0), ctx) + jit
            o = np.argsort(-z[:S])[:k]
            return {gear.NORMAL[i]: float(z[i] - z[S]) for i in o}

        def fit(n, sweeps, pats, k, p0, s0):
            u = first[n]
            w = self.nn_weights(dn.h(n), dn.s(s0), p0, ctx)
            o = gear.best(pool, gear.base(u), w, souls(dn.h(n), p0, k), sweeps=sweeps, need4=False, pats=pats)
            if o is None:
                return None
            p1 = draftnn.pf_arr(n, *gear.stats_of(pool, gear.base(u), o[1]))
            return o[1], p1, o[2]
        cand = []
        for i in order:
            n = names[i]
            o = fit(n, 1, 1, 6, q[i], '青女房')
            if o is None:
                continue
            c = len([u for u in units if u['name'] == n])
            for j in range(min(c, 2)):
                cand.append((n, o[1], o[2], (self.nz[n] if noise else 0) - .02 * j))
            if time.time() - t0 > limit * .5:
                break
        # 选最佳五人
        hh = np.array([dn.h(c[0]) for c in cand]); ss = np.array([dn.s(c[2]) for c in cand]); pp = np.array([c[1] for c in cand])
        nz = np.array([c[3] for c in cand])
        val = self.solo(hh, ss, pp, ctx) + nz
        keep = np.argsort(-val)[:16]
        us = [(v + nz[keep], e) for v, e in dn.unit(hh[keep], ss[keep], pp[keep])]
        C = np.array(list(itertools.combinations(range(len(keep)), 5)))
        T = dn.team(us, C, A, h=hh[keep])
        ci, ai = np.unravel_index(np.argmax(T), T.shape)
        core = [keep[i] for i in C[ci]]
        extra = CFG.get('extra_ban', 3) if ban else CFG.get('extra', 1)
        # 背景改为核心阵容
        cu = dn.unit(hh[core], ss[core], pp[core])
        core.sort(key=lambda i: -val[i])
        rest = [i for i in np.argsort(-val) if i not in core]
        seq = list(core)
        nms = {cand[i][0] for i in core}
        for i in rest:
            if len(seq) < 5 + extra or len(nms) < need:
                if len(seq) >= 5 + extra and cand[i][0] in nms:
                    continue
                seq.append(i); nms.add(cand[i][0])
        plan = []
        cnt = {}
        for t, i in enumerate(seq):
            n, p0, s0, _ = cand[i]
            others = [j for j in core if j != i][:4]
            ctx = dict(a=A[ai], u=[(0., e[others].sum(0)) for v, e in [(None, x[1]) for x in dn.unit(hh, ss, pp)]])
            slow = time.time() - t0 > limit
            o = fit(n, 1 if slow else 2, 1 if slow else 4, 4 if slow else 10, p0, s0)
            if o is None:
                continue
            k = cnt.get(n, 0)
            us_n = [u for u in units if u['name'] == n]
            if k >= len(us_n):
                continue
            cnt[n] = k + 1
            pool.free[o[0]] = False
            plan.append({'unit': us_n[k]['id'], 'items': [pool.ids[x] for x in o[0]]})
        if len(cnt) < need:
            for n in names:
                if n not in cnt and len(cnt) < need:
                    o = gear.best(pool, gear.base(first[n]), gw, {}, sweeps=1, need4=False)
                    if o is None:
                        break
                    cnt[n] = 1
                    pool.free[o[1]] = False
                    plan.append({'unit': first[n]['id'], 'items': [pool.ids[x] for x in o[1]]})
        return {'plan': plan}

    def nn_team(self, d, opts):
        """在已选基础上枚举余下组合，返回 (每个可选项的最好分, 最佳主角与技能)"""
        dn = self.dn
        ou = {u['id']: u for u in d['ours']}
        ids = list(d['picked']) + [x for x in opts if x in ou and x not in d['picked']]
        k0 = len(d['picked'])
        h = np.array([dn.h(ou[x]['name']) for x in ids]); so = np.array([dn.s(ou[x]['soul'] if ou[x]['suits'] else '散件') for x in ids])
        P = np.array([draftnn.pf_panel(ou[x]['name'], ou[x]['panel']) for x in ids])
        us = dn.unit(h, so, P)
        self.hh = h
        enemy = None
        rv = [x for x in d['revealed'] if x in dn.HI]
        if rv:
            Q = []
            for n in rv:
                b = feat.BASE[n]
                Q.append(draftnn.pf_arr(n, b[0] * 1.5, b[1] * 1.7 + 400, b[2] * 1.3 + 110, b[3] + 50, .5, .9, .2, .3))
            enemy = [e.sum(0) for v, e in dn.unit(np.array([dn.h(n) for n in rv]), np.full(len(rv), dn.s('青女房')), np.array(Q))]
        A, meta = self.all_avecs()
        if d.get('leader'):
            ix = [i for i, m in enumerate(meta) if m[0] == d['leader']]
            A, meta = A[ix], [meta[i] for i in ix]
        return dn, ids, k0, us, enemy, A, meta

    def nn_draft(self, d):
        opts, ph = d['options'], d['phase']
        ex = self.explore
        beta = CFG.get('dbeta', 2.) if ex else 1e4
        dn, ids, k0, us, enemy, A, meta = self.nn_team(d, opts if ph == 'pick' else [])
        if ph == 'pick':
            m = len(ids) - k0
            left = min(5 - k0, m)
            fix = tuple(range(k0))
            C = np.array([fix + c for c in itertools.combinations(range(k0, len(ids)), left)])
            T = dn.team(us, C, A, enemy, self.hh).max(1)
            vals = []
            pos = {x: i for i, x in enumerate(ids)}
            sc = dn.team(us, np.array([[i] for i in range(len(ids))]), A).max(1)
            for x in opts:
                i = pos[x]
                has = (C == i).any(1)
                vals.append(T[has].max() + 1e-3 * sc[i])
            return {'choice': self.soft(opts, vals, beta)}
        T = dn.team(us, np.array([list(range(len(ids)))]), A, enemy)[0]
        if ph == 'commander':
            return {'choice': self.soft(opts, [max(T[i] for i, m in enumerate(meta) if m[0] == x) for x in opts], beta)}
        look = {tuple(sorted(m[1])): T[i] for i, m in enumerate(meta)}
        return {'choice': self.soft(opts, [look.get(tuple(sorted(x)), -9.) for x in opts], beta)}

    def weights(self, u):
        """由回归得到的面板边际价值；攻击型与辅助型分开。"""
        k = 'A' if u['bare']['attack'] >= 2800 else 'S'
        c = lambda n, d: max(self.rate('p:' + n + k, self.rate('p:' + n, d)), 0.)
        return dict(dmg=c('dps', 1.), spd=c('spd', 1.), hp=c('hp', 1.2), ehp=0., hit=c('hit', .2), res=c('res', .2), **{'def': c('def', .8)})

    def unit_value(self, name, attack0, p, soul):
        """p 为面板字典"""
        w = self.weights({'bare': {'attack': attack0}})
        v = self.rate('h:' + name) + self.rate('s:' + soul)
        v += w['dmg'] * math.log(p['attack'] * (1 + min(p['crit'], 1) * p['crit_damage']) / 8000) + w['spd'] * math.log(p['speed'] / 150)
        v += w['hp'] * math.log(p['hp'] / 15000) + w['def'] * math.log(p['defense'] / 700)
        return v + w['hit'] * min(p['effect_hit'], 1.2) + w['res'] * min(p['effect_resist'], 1.2)

    def gear_best(self, acc, pool, units, t0):
        need = acc['min_species']
        ban = acc.get('mode') == 'ban'
        K0 = math.log(8000) , math.log(150), math.log(15000), math.log(700)
        noise = CFG.get('noise', 0.) if self.explore else 0.
        sets_all = sorted(gear.NORMAL, key=lambda n: -self.rate('s:' + n))
        top = {n: self.rate('s:' + n) + (self.rng.gauss(0, noise * .5) if noise else 0) for n in sets_all[:14]}
        few = dict(sorted(top.items(), key=lambda x: -x[1])[:5])

        def ev(u, sets, sweeps, pats=2):
            w = self.weights(u)
            o = gear.best(pool, gear.base(u), w, sets, sweeps=sweeps, need4=False, pats=pats)
            if o is None:
                return None
            c = w['dmg'] * K0[0] + w['spd'] * K0[1] + w['hp'] * K0[2] + w['def'] * K0[3]
            return o[0] - c, o[1], o[2]
        cand = []
        seen = {}
        for u in sorted(units, key=lambda u: -self.rate('h:' + u['name'])):
            if u['name'] in seen:
                v = seen[u['name']] - .15 * (u['copy'] - 1)
            else:
                o = ev(u, few, 1, 1)
                if o is None:
                    continue
                v = o[0] + self.rate('h:' + u['name']) + (self.rng.gauss(0, noise) if noise else 0)
                seen[u['name']] = v
            cand.append((v, u))
            if time.time() - t0 > 3.5 or len(seen) >= CFG.get('ncand', 999):
                break
        cand.sort(key=lambda x: -x[0])
        extra = CFG.get('extra_ban', 3) if ban else CFG.get('extra', 1)
        order, names = [], set()
        for v, u in cand:
            if len(order) < 5 + extra:
                order.append(u); names.add(u['name'])
            elif len(names) < need and u['name'] not in names:
                order.append(u); names.add(u['name'])
            if len(order) >= 5 + extra and len(names) >= need:
                break
        plan = []
        for u in order:
            o = ev(u, top, 2, 4) if time.time() - t0 < 6.5 else ev(u, few, 1, 1)
            if o is None:
                continue
            pool.free[o[1]] = False
            plan.append({'unit': u['id'], 'items': [pool.ids[i] for i in o[1]]})
        return {'plan': plan}

    def gear_explore(self, acc, pool, units, t0):
        r = self.rng
        need = acc['min_species']
        by = {}
        for u in units:
            by.setdefault(u['name'], []).append(u)
        names = list(by)
        beta = CFG.get('hbeta', 3.)
        keyed = sorted(names, key=lambda n: -(self.rate('h:' + n) * beta - math.log(-math.log(max(r.random(), 1e-12)))) if r.random() > .2 else -r.random() * 6)
        most = min(len(f) for f in pool.by)
        k = min(len(names), max(need, 8), most)
        chosen = [by[n][0] for n in keyed[:k]]
        chosen += [by[n][1] for n in keyed[:k] if len(by[n]) > 1][:max(0, min(2, most - k))]
        plan = []
        for u in chosen:
            b = gear.base(u)
            pa = min(.85, max(.15, (u['bare']['attack'] - 2200) / 1000))
            x = r.random()
            if x < pa:
                w = dict(dmg=r.uniform(.8, 2.2), spd=r.uniform(0, 2.2), ehp=r.uniform(.05, 1.6), hit=r.uniform(0, .2), res=r.uniform(0, .3))
                sets = r.sample(DPS_SETS, 8)
            elif x < pa + (1 - pa) * .6:
                w = dict(dmg=r.uniform(0, .6), spd=r.uniform(.8, 4), ehp=r.uniform(.5, 2), hit=r.uniform(0, .3), res=r.uniform(0, .6))
                sets = r.sample(SUP_SETS, 8)
            else:
                w = dict(dmg=r.uniform(0, .8), spd=r.uniform(.8, 4), ehp=r.uniform(.3, 2), hit=r.uniform(.4, 1.5), res=r.uniform(0, .3))
                sets = r.sample(CON_SETS, 7)
            out = gear.best(pool, b, w, {s: self.rate('s:' + s) + r.uniform(0, .35) for s in sets}, need4=False)
            if out is None:
                continue
            pool.free[out[1]] = False
            plan.append({'unit': u['id'], 'items': [pool.ids[i] for i in out[1]]})
            if time.time() - t0 > 7 and len(plan) >= need:
                break
        return {'plan': plan}

    # ---------- 选人 ----------
    def draft(self, d):
        if d['phase'] == 'commander' and self.explore and os.environ.get('DUEL_PRACTICE_DIR'):
            try:   # 仅练习：记下本局用的是哪份阵容模型
                with open(os.path.join(os.environ['DUEL_PRACTICE_DIR'], f'tag{os.getpid()}.txt'), 'a', encoding='utf-8') as fp:
                    fp.write(f"{pilot.game_key(d['ours'])} {self.tag} {self.nz0}\n")
            except Exception:
                pass
        if d['phase'] in ('commander', 'actives'):
            self.pilot.begin(d['ours'])
        opts = d['options']
        ph = d['phase']
        ex = self.explore
        beta = CFG.get('dbeta', 2.) if ex else 1e4
        if self.L is not None:
            return self.lm_draft(d)
        if self.dn is not None and ph != 'ban':
            return self.nn_draft(d)
        if ph == 'ban':
            return {'choice': self.soft(opts, [self.ban_value(x, d) for x in opts], beta)}
        if ph == 'pick':
            ou = {u['id']: u for u in d['ours']}
            vals = [self.unit_value(ou[x]['name'], feat.BASE.get(ou[x]['name'], [0, 3000])[1], ou[x]['panel'], ou[x]['soul'] if ou[x]['suits'] else '散件') for x in opts]
            return {'choice': self.soft(opts, vals, beta)}
        if ph == 'commander':
            return {'choice': self.soft(opts, [self.rate('l:' + x) + self.best_act(x) for x in opts], beta)}
        return {'choice': self.soft(opts, [sum(self.rate('a:%d' % y) for y in x) for x in opts], beta)}

    def lm_draft(self, d):
        L, opts, ph = self.L, d['options'], d['phase']
        ou = {u['id']: u for u in d['ours']}
        beta = CFG.get('dbeta', 4.) if self.explore else 1e4
        if ph == 'ban':
            own = {u['name'] for u in ou.values()}
            x = getattr(L, 'ban_pick', None)
            if x in opts and x not in own:
                return {'choice': opts.index(x)}
            vs = []
            for n in opts:
                b = feat.BASE[n]
                x = lineup.pf(*(np.float64(z) for z in (b[0] * 1.35, b[1] * 1.8 + 500, b[2] * 1.3 + 100, b[3] + 25, .55, 1.1, .15, .15)))
                vs.append(float(L.value(n, x)) - (100. if n in own else 0.))
            return {'choice': self.soft(opts, vs, beta)}
        if ph == 'pick':
            ids = list(d['picked']) + list(opts)
            vals = [float(L.value(ou[i]['name'], lineup.pf_panel(ou[i]['panel']))) + L.soul(ou[i]['name'], ou[i]['soul'] if ou[i]['suits'] else '散件') for i in ids]
            C, T = L.best_team([ou[i]['name'] for i in ids], vals, 5, len(d['picked']), [e for e in d['revealed'] if e in feat.BASE])
            pos = {x: i for i, x in enumerate(ids)}
            return {'choice': self.soft(opts, [T[(C == pos[x]).any(1)].max() + 1e-3 * vals[pos[x]] for x in opts], beta)}
        if ph == 'commander':
            return {'choice': self.soft(opts, [max(v for v, l, x in L.lead if l == o) for o in opts], beta)}
        look = {tuple(sorted(x)): v for v, l, x in L.lead if l == d['leader']}
        return {'choice': self.soft(opts, [look.get(tuple(sorted(x)), -9.) for x in opts], beta)}

    def best_act(self, leader):
        v = sorted((self.rate('a:%d' % y) for y in LEAD_ACT[leader]), reverse=True)
        return v[0] + v[1]

    def ban_value(self, name, d):
        """优先禁掉强但自己没有配装的名字。"""
        own = {u['name'] for u in d['ours']}
        if self.dn is not None:
            if not hasattr(self, 'banv'):
                A = self.all_avecs()[0]
                V = self.dn.m[0]['u2.weight'].shape[0] - 1
                ctx = dict(a=A.mean(0), u=[(0., np.zeros(V))] * self.dn.n)
                ns = d['options']
                Q = np.array([draftnn.pf_arr(n, feat.BASE[n][0] * 1.5, feat.BASE[n][1] * 1.7 + 400, feat.BASE[n][2] * 1.3 + 110, feat.BASE[n][3] + 50, .5, .9, .2, .3) for n in ns])
                z = self.solo(np.array([self.dn.h(n) for n in ns]), np.full(len(ns), self.dn.s('青女房')), Q, ctx)
                self.banv = dict(zip(ns, z))
            return self.banv[name] - (10. if name in own else 0.)
        return self.rate('h:' + name) - (10. if name in own else 0.)

    # ---------- 操作 ----------
    def act(self, d):
        e = feat.encode(d, self.step)
        self.step += 1
        m = min(len(d['actions']), feat.MAXA)
        if self.net is not None:
            z = self.net(e, m)[0].astype(float)
            if self.explore and not CFG.get('greedy'):
                p = np.exp((z - z.max()) / CFG.get('temp', 1.0)); p /= p.sum()
                return {'choice': self.rng.choices(range(m), weights=p.tolist())[0]}
        else:
            z = self.pilot.scores(d, e)
        return {'choice': int(np.argmax(z))}
