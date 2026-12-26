"""局面与动作的特征。训练和对局共用。"""
import json
import math
import zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
_sk = json.loads((HERE / 'skills.json').read_text(encoding='utf-8'))
SKN = _sk['names']
SK = {int(k): np.array(v, np.float32) for k, v in _sk['skills'].items()}
NSK = len(SKN)
K = {k: i for i, k in enumerate(SKN)}
BASE = json.loads((HERE / 'base.json').read_text(encoding='utf-8'))  # 名字 -> [hp, atk, def, spd]
LEADERS = ('晴明', '神乐', '八百比丘尼', '源博雅', '源赖光', '藤原道长')
CTRL = {'晕眩', '眩晕', '冰冻', '沉默', '沉睡', '混乱', '变形', '束缚', '深度冰冻', '封印', '禁锢', '放逐', '嘲讽', '挑衅', '石化', '霜冻', '凝视', '缴械', '压制'}
NS, NE, NA = 4096, 4096, 8192
MAXS, MAXE, MAXA = 20, 12, 48
NF, NG, NH = 34, 16, 10
WINDOWS = {'cmd': 0, 'extra': 1, 'extra_curse': 2, 'extra_moon': 3}


def hb(s, n):
    return 1 + zlib.crc32(s.encode('utf-8')) % (n - 1)


_cs, _ce, _ca = {}, {}, {}


def hs(s):
    v = _cs.get(s)
    if v is None:
        v = _cs[s] = hb(s, NS)
    return v


def he(s):
    v = _ce.get(s)
    if v is None:
        v = _ce[s] = hb(s, NE)
    return v


def ha(s):
    v = _ca.get(s)
    if v is None:
        v = _ca[s] = hb(s, NA)
    return v


ZSK = np.zeros(NSK, np.float32)


def encode(q, step):
    """q 是 act 请求的 data。返回定长数组字典和启发式打分。"""
    sc = q['screen']
    seats = sc['seats'][:MAXS]
    n = len(seats)
    actor = sc['actor']
    F = np.zeros((MAXS, NF), np.float32)
    sp = np.zeros(MAXS, np.int64)
    su = np.zeros(MAXS, np.int64)
    ei = np.zeros((MAXS, MAXE), np.int64)
    ew = np.zeros((MAXS, MAXE), np.float32)
    mask = np.zeros(MAXS, np.float32)
    defs, hps, rem, atks = [0.] * n, [1.] * n, [0.] * n, [0.] * n
    nours = nen = 0
    hours = hen = 0.0
    for i, s in enumerate(seats):
        name = s['species']
        ours = s['ours']
        lead = name in LEADERS
        unit = 'unit' in s
        summ = s['summoner'] is not None or name not in BASE
        b = BASE.get(name)
        f = F[i]
        hp = s['hp'] / 480.
        alive = 1. if s['alive'] else 0.
        mask[i] = 1
        sp[i] = hs(name)
        f[0] = ours; f[1] = alive; f[2] = hp; f[3] = hp < .3; f[4] = s['bar'] / 480.; f[5] = min(s['shield'] / 480., 2)
        f[6] = i == actor; f[7] = lead; f[8] = summ; f[9] = s['selectable']
        nb = nd = nc = 0
        for j, e in enumerate(s['effects']):
            if e['kind'] == 1: nb += 1
            elif e['kind'] == 2: nd += 1
            if e['name'] in CTRL: nc += 1
            if j < MAXE:
                ei[i, j] = he(e['name'])
                ew[i, j] = 1 + .5 * math.log1p(max(0, e['stacks']))
        f[10] = nb / 5.; f[11] = nd / 5.; f[12] = nc
        if b:
            f[13] = b[0] / 12000. - 1; f[14] = b[1] / 3000. - 1; f[15] = b[2] / 450. - 1; f[16] = b[3] / 115. - 1
        p = s.get('panel')
        if p:
            f[17] = 1
            f[18] = math.log(max(p['attack'], 1) / 5000.); f[19] = math.log(max(p['defense'], 1) / 700.)
            f[20] = math.log(max(p['hp'], 1) / 40000.); f[21] = p['speed'] / 150. - 1
            f[22] = p['crit']; f[23] = p['crit_damage']; f[24] = min(p['effect_hit'], 3); f[25] = min(p['effect_resist'], 3)
            f[26] = s['shield_value'] / 20000.
            defs[i], hps[i], atks[i] = p['defense'], max(p['hp'], 1), p['attack']
        else:
            if lead:
                defs[i], hps[i], atks[i] = 850, 56000, 6400
            elif b:
                defs[i], hps[i], atks[i] = b[2] * 1.7, b[0] * 3.6, b[1] * 1.7
            else:
                defs[i], hps[i], atks[i] = 600, 15000, 2000
        for x in s.get('suits') or []:
            su[i] = he('suit:' + (x if isinstance(x, str) else str(x)))
        rem[i] = alive * (hp + s['shield'] / 480.)
        if alive and not summ:
            if ours: nours += 1; hours += hp
            else: nen += 1; hen += hp
        f[27] = alive * (1 - hp)
    G = np.zeros(NG, np.float32)
    G[0] = sc['fire'] / 8.; G[1] = sc['usable'] / 8.
    G[2 + WINDOWS.get(q['window'], 0)] = 1
    G[6] = nours / 6.; G[7] = nen / 6.; G[8] = hours / 6.; G[9] = hen / 6.
    G[10] = min(step, 60) / 30.; G[11] = math.log1p(step) / 4.
    G[12] = (hours - hen) / 3.
    acts = q['actions']
    m = min(len(acts), MAXA)
    btn = {x['id']: x for x in sc['buttons']}
    A = np.zeros(MAXA, np.int64); At = np.zeros(MAXA, np.int64); Ao = np.zeros(MAXA, np.int64)
    AF = np.zeros((MAXA, NSK + NH), np.float32)
    H = np.zeros(MAXA, np.float32)
    am = np.zeros(MAXA, np.float32); am[:m] = 1
    en = [i for i in range(n) if not seats[i]['ours'] and seats[i]['alive']]
    al = [i for i in range(n) if seats[i]['ours'] and seats[i]['alive']]
    dead = sum(1 for i in range(n) if seats[i]['ours'] and not seats[i]['alive'])
    mul = 1.
    if actor is not None and actor < n and 'panel' in seats[actor]:
        p = seats[actor]['panel']
        mul = atks[actor] * (1 + min(p['crit'], 1) * p['crit_damage'])
    maxatk = max([atks[i] for i in al] + [1])

    def hit(i, c):
        fr = mul * c * 300. / (300. + defs[i]) / hps[i]
        thr = .45 if F[i, 8] else (.8 if F[i, 7] else .7 + .5 * atks[i] / 6000.)
        kill = fr >= rem[i] * .95
        v = thr * (min(fr, rem[i]) * (1.4 - .5 * min(rem[i], 1)) + (.45 if kill else 0))
        return v, fr, kill
    aoecache = {}
    for j in range(m):
        a = acts[j]
        sid = a['id']; t = a['target']
        s = SK.get(sid, ZSK)
        b = btn.get(sid, {})
        A[j] = ha(str(sid)); At[j] = 0 if t is None or t >= MAXS else t + 1
        Ao[j] = 0 if a['option'] is None else ha(str(a['option']) + ':' + str(sid))
        AF[j, :NSK] = s
        basic = b.get('kind') == 'basic'
        cost = b.get('cost', 0) or 0
        x = AF[j, NSK:]
        x[0] = basic; x[1] = cost / 4.; x[2] = cost / max(sc['usable'], 1) if sc['usable'] else 0
        v = 0.
        c1, c2 = s[K['single']], s[K['aoe']]
        if sid not in SK:
            c1 = 1.5
        enemy_t = t is not None and t < n and not seats[t]['ours']
        if c1 or c2:
            if enemy_t:
                hv, fr, kl = hit(t, c1 + c2)
                x[3] = min(fr, 2); x[4] = kl
                v += hv
            elif c1 and en:
                hv = sum(hit(i, c1)[0] for i in en) / len(en)
                v += hv; x[3] = hv
            if c2:
                if c2 not in aoecache:
                    aoecache[c2] = [hit(i, c2) for i in en]
                w = sum(z[0] for i, z in zip(en, aoecache[c2]) if i != t)
                x[5] = w; v += w
        if t is not None and t < n:
            x[6] = 1 - F[t, 2] if seats[t]['ours'] else 0
        miss = [max(0., 1 - F[i, 2]) for i in al]
        if s[K['healall']]:
            h = sum(min(z, s[K['healall']]) for z in miss); v += .9 * h; x[7] = h
        if s[K['heal']]:
            if t is not None and t < n and seats[t]['ours']:
                h = min(1 - F[t, 2], s[K['heal']] * 1.0)
            else:
                h = min(max(miss + [0]), s[K['heal']])
            v += .9 * h; x[7] += h
        if s[K['revive']]:
            v += .7 * dead - (.5 if dead == 0 else 0)
        for k, z in (('shield', .16), ('control', .13), ('debuff', .05), ('buff', .07), ('pull', .35), ('push', .06), ('field', .22), ('summon', .18), ('fire', .1), ('extra', .15)):
            v += z * s[K[k]]
        if s[K['dispel']]:
            v += .08 * min(3, sum(F[i, 12] for i in al))
        if not basic:
            v += .03 - .035 * cost
        if t is not None and t < n and seats[t]['ours'] and not (s[K['heal']] or s[K['revive']]):
            v += .15 * atks[t] / maxatk - (.12 if F[t, 8] else 0)
        H[j] = v * 14.
        x[8] = v; x[9] = m / 20.
    H[:m] -= H[:m].max() if m else 0
    return dict(F=F, sp=sp, su=su, ei=ei, ew=ew, mask=mask, G=G, A=A, At=At, Ao=Ao, AF=AF, H=H, am=am, actor=np.int64((actor or 0) if (actor or 0) < MAXS else 0))
