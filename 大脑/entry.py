"""按行读取协议，按行回复。任何内部错误都退回到合法的简单选择。"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    sys.stdin.reconfigure(encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

rng = random.Random(12345)
STATE = {'bot': None}


def note(where):
    import traceback
    print(where, traceback.format_exc()[-1500:], file=sys.stderr, flush=True)


def simple_gear(account):
    units = {}
    for u in account['units']:
        if u['raised'] and u['name'] not in account['public_bans']:
            units.setdefault(u['name'], u['id'])
    slots = [[] for _ in range(6)]
    for it in account['items']:
        slots[it['slot'] - 1].append(it['id'])
    return {'plan': [{'unit': uid, 'items': [s.pop() for s in slots]} for uid in list(units.values())[:account['min_species']]]}


def check_gear(account, result):
    raised = {u['id']: u['name'] for u in account['units'] if u['raised']}
    slot = {it['id']: it['slot'] for it in account['items']}
    used, seen = set(), set()
    for p in result['plan']:
        if p['unit'] not in raised or p['unit'] in seen or [slot.get(i) for i in p['items']] != [1, 2, 3, 4, 5, 6] or used & set(p['items']):
            raise ValueError('bad plan')
        seen.add(p['unit']); used |= set(p['items'])
    if len({raised[u] for u in seen}) < account['min_species']:
        raise ValueError('few species')
    return result


def answer(op, data):
    if op == 'start':
        try:
            import bot
            STATE['bot'] = bot.Bot()
        except Exception:
            note('start')
        return {'ready': True}
    b = STATE['bot']
    if op == 'gear':
        try:
            return check_gear(data, b.gear(data))
        except Exception:
            note('gear')
            return simple_gear(data)
    if op == 'draft':
        n = len(data['options'])
        try:
            r = b.draft(data)
            if 0 <= int(r['choice']) < n:
                reply = {'choice': int(r['choice'])}
                if 'advice' in r:
                    reply['advice'] = r['advice']
                return reply
        except Exception:
            note('draft')
        return {'choice': rng.randrange(n)}
    if op == 'act':
        n = len(data['actions'])
        try:
            r = b.act(data)
            if 0 <= int(r['choice']) < n:
                return {'choice': int(r['choice'])}
        except Exception:
            note('act')
        return {'choice': rng.randrange(n)}
    if op == 'finish':
        return {'ack': True}
    return {}


def main():
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        if not line.strip():
            continue
        q = json.loads(line)
        r = answer(q['op'], q['data'])
        sys.stdout.write(json.dumps({'v': q['v'], 'id': q['id'], 'result': r}) + '\n')
        sys.stdout.flush()


main()
