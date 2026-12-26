"""Full PingAnZhi export -> anonymous arena account -> checked physical outfits."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
from time import perf_counter_ns

from duel_book import GUIDE, HEROES, PANELS, ROSTER, RULES
from duel_bridge import APP, Brain, PolicyError, PolicyTimeout, revision
from import_inventory import ExportError, SUPPORT_SETS, current_snapshot, _check_format

SESSION = Path('private') / 'outfits.json'
LOCK = SESSION.with_name('session.lock')
STATS = dict(hp_flat='生命', attack_flat='攻击', defense_flat='防御', speed='速度',
             crit_rate='暴击', crit_damage='暴击伤害', effect_hit='效果命中', effect_resist='效果抵抗',
             hp_rate='生命加成', attack_rate='攻击加成', defense_rate='防御加成')
SINGLE = {1: ('attack_rate', .08), 2: ('hp_rate', .08), 3: ('defense_rate', .16),
          4: ('crit_rate', .08), 5: ('effect_hit', .08), 6: ('effect_resist', .08)}
PAIR = {'攻击加成15%': ('attack_rate', .15), '效果命中15%': ('effect_hit', .15),
        '效果抵抗15%': ('effect_resist', .15), '暴击15%': ('crit_rate', .15),
        '暴击伤害20%': ('crit_damage', .20), '生命加成15%': ('hp_rate', .15),
        '防御加成30%': ('defense_rate', .30)}
BONUS = {name: PAIR[txt] for _, name, kind, txt, count in ROSTER['sets'] if kind == '御魂' and count == 4}
BOSS = {row[1] for row in ROSTER['sets'] if row[2] == '首领御魂'}
FLATS = ('hp_flat', 'attack_flat', 'defense_flat', 'speed', 'crit_rate', 'crit_damage', 'effect_hit', 'effect_resist')
PANEL_ORDER = ('hp', 'attack', 'defense', 'speed', 'crit_rate', 'crit_damage_bonus', 'effect_hit', 'effect_resist')


def stat_text(line, digits=2):
    _, name, unit, number = line
    value = float(number) * (100 if unit == 'fraction' else 1)
    amount = f'{value:.{digits}f}'.rstrip('0').rstrip('.') if digits else str(round(value))
    return STATS[name] + ' +' + amount + ('%' if unit == 'fraction' else '')


def totals(kit):
    """Only normal sets grant duelling pair bonuses. Count each fixed boss line once."""
    stats = Counter()
    for g in kit:
        for _, key, _, value in g['lines']:
            stats[key] += float(value)
        if g.get('single_attr'):
            key, value = SINGLE[g['single_attr']]
            stats[key] += value
    for name, n in Counter(g['name'] for g in kit).items():
        if name in BONUS and n >= 2:
            key, value = BONUS[name]
            stats[key] += value * (2 if n == 6 else 1)
        if name in SUPPORT_SETS and n == 6:
            raise ValueError('六件套加成尚未核验')
    return stats


def naked_panel(rows, worn):
    stats = totals(worn)
    naked, base = {}, {}
    for no, field in enumerate(PANEL_ORDER):
        label = STATS[FLATS[no]]
        raw, flat, rate, total = rows[field]
        total = float(total)
        if not math.isfinite(total) or total < 0:
            raise ValueError(label + '总值无效')
        if no < 6:
            raw, flat, rate = map(float, (raw, flat, rate))
            if not math.isclose(raw * (1 + rate) + flat, total, rel_tol=0., abs_tol=1e-6):
                raise ValueError(label + '分项与合计不符')
        key = PANELS[no]
        if no < 3:
            if raw <= 0 or not math.isclose(stats[FLATS[no]], flat, abs_tol=1e-6):
                raise ValueError(label + '与已穿御魂不符')
            extra = rate - stats[key + '_rate']
            if extra < -1e-6:
                raise ValueError(label + '加成无法还原')
            base[key] = raw
            value = raw * (1 + extra)
        else:
            value = total + int(no == 5) - stats[FLATS[no]]
            if no < 6:
                initial = raw + int(no == 5)
                if no == 4 and total == 1. and initial + stats['crit_rate'] >= 1:
                    value = initial
                if value < initial - 1.e-6:
                    raise ValueError(label + '与已穿御魂不符')
        if not math.isfinite(value) or value < -1.e-6 or (no < 4 and value <= 0):
            raise ValueError(label + '基础值无效')
        naked[key] = max(0., value)
    return naked, base


def panel_for(unit, kit, bases):
    sums = totals(kit)
    panel = dict(unit['bare'])
    for i, key in enumerate(PANELS):
        panel[key] += sums[FLATS[i]]
        if i < 3:
            panel[key] += bases[unit['id']][key] * sums[key + '_rate']
    # In combat the protocol uses the bonus above 100%, not total critical damage.
    panel['crit_damage'] -= 1.
    if not all(math.isfinite(value) for value in panel.values()):
        raise ValueError('面板出现无效数值（L12）')
    return panel


def _item(row, lines, idx):
    _, _, _, _, name, slot, stars, level, garbage, *_ = row
    if type(slot) is not int or slot not in range(1, 7):
        raise ExportError('御魂位置须为 1 至 6，请刷新后重新导出（I06）')
    if name not in GUIDE['suits']:
        return None
    g = dict(id=f'g{idx:05d}', name=name, slot=slot, star=stars, level=level, lines=[])
    for kind, key, unit, number in lines:
        if key not in STATS or unit == 'unknown' or not (0 <= float(number) <= (10 if unit == 'fraction' else 100000)):
            return None
        if kind == 'fixed':
            sid = next((k for k, (stat, value) in SINGLE.items()
                        if key == stat and math.isclose(value, float(number), abs_tol=1e-6)), None)
            if name not in BOSS or sid is None or 'single_attr' in g:
                return None
            g['single_attr'] = sid
        else:
            g['lines'].append([kind, key, unit, number])
    if name in BOSS and stars == 6 and 'single_attr' not in g:
        return None
    return g


def normalize(raw, mode='auto'):
    """Validate the original format before remapping. Neither player identity nor source IDs survive."""
    _check_format(raw)
    try:
        moment = datetime.fromisoformat(raw.get('capturedAt', '').replace('Z', '+00:00'))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ExportError('快照时间 capturedAt 缺失或无效，请重新导出（I24）') from exc
    if moment.tzinfo is None:
        raise ExportError('导出时间缺少时区，请更新平安志后重新导出（I25）')
    names = {str(row[0]): row[1] for row in ROSTER['units']}
    names.update({id_: h['name'] for id_, h in GUIDE['heroes'].items()})
    sets = {row[1]: row[0] for row in ROSTER['sets']}
    _, db = current_snapshot(raw, secrets.token_bytes(32), names, sets)
    worn, attrs, rows, labels = defaultdict(list), defaultdict(list), defaultdict(dict), defaultdict(list)
    for _, key, _, kind, stat, unit, value, _ in db['soul_stat']:
        attrs[key].append((kind, stat, unit, value))
    for _, key, _, stat, _, *values in db['hero_panel']:
        rows[key][stat] = values
    item_map, eligible, unsupported = {}, [], 0
    support_slots = defaultdict(set)
    for idx, row in enumerate(db['soul']):
        key = row[1]
        g = item_map[key] = _item(row, attrs[key], idx)
        if row[6:8] != (6, 15) or row[8]:
            continue
        if g is None:
            unsupported += 1
            continue
        eligible.append((key, g))
        if g['name'] in SUPPORT_SETS:
            support_slots[g['name']].add(g['slot'])
    blocked = {k for k, v in support_slots.items() if len(v) == 6}
    notices = [f'{k}可组成六件套，效果尚未核验，本次未参与计算。' for k in sorted(blocked)]
    if unsupported:
        notices.append(f'{unsupported} 件满级御魂的套装或词条无法核验，已跳过。')
    for _, hero, item, slot in db['equipment']:
        if slot in {x[1] for x in worn[hero]}:
            raise ExportError('同一式神同一位置有多件御魂，请刷新后全量导出（I06）')
        worn[hero].append((item, slot))
    for _, hero, _, sid, level in db['hero_skill']:
        if sid.isdecimal() and type(level) is int and 1 <= level <= 10:
            labels[hero].append((int(sid), level))
    units, bases, excluded, copies, owners, levels = [], {}, set(), Counter(), {}, {}
    for idx, (_, key, _, name, level, stars, awake, _) in enumerate(db['hero_instance']):
        if name not in HEROES:
            continue
        uid = f'u{idx:04d}'
        copies[name] += 1
        trained = (level, stars, awake) == (40, 6, 1)
        for item, _ in worn[key]:
            if item_map[item]:
                owners[item_map[item]['id']] = [name, copies[name]]
        if trained:
            worn_items = [item_map[x] for x, _ in worn[key]]
            try:
                if None in worn_items:
                    raise ValueError('现装有未识别词条')
                bare, base = naked_panel(rows[key], worn_items)
            except ValueError as exc:
                excluded.update(k for k, _ in worn[key])
                notices.append(f'{name} · {exc}，已跳过这只式神和现装。')
                continue
            bases[uid] = base
            levels[uid] = [lv for sid, lv in labels[key] if sid in HEROES[name]['skills']]
        else:
            # Unraised copies may be banned but cannot wear a new outfit.
            bare = {k: float(rows[key][field][-1]) + int(i == 5)
                    for i, (k, field) in enumerate(zip(PANELS, PANEL_ORDER))}
            if not all(math.isfinite(v) and v >= 0 for v in bare.values()):
                continue
        units.append(dict(id=uid, name=name, copy=copies[name], raised=trained,
                          rarity=RULES['rarity'][name], bare=bare))
    items = [g for key, g in eligible if key not in excluded and g['name'] not in blocked]
    slot_counts = Counter(g['slot'] for g in items)
    species = len({u['name'] for u in units if u['raised']})
    if mode not in ('ordinary', 'ban', 'auto'):
        raise ExportError('请选择普通或禁选模式（I26）')
    capacity = min([species] + [slot_counts[i] for i in range(1, 7)])
    if mode == 'auto':
        mode = 'ban' if capacity >= 7 else 'ordinary'
    need = 7 if mode == 'ban' else 5
    if species < need:
        raise ExportError(f'仅找到 {species} 种可用式神。需要至少 {need} 种六星、40 级且已觉醒的式神（L02）')
    if capacity < need:
        shortage = '、'.join(f'{i} 号位 {slot_counts[i]} 件' for i in range(1, 7) if slot_counts[i] < need)
        raise ExportError(f'满级六星御魂不足，每个位置需要 {need} 件。请核对{shortage}（L03）')
    account = dict(units=units, items=items, public_bans=[], mode=mode, min_species=need)
    return dict(account=account, bases=bases, owners=owners, levels=levels, notices=notices,
                counts=dict(species=species, total=len(db['soul']), eligible=len(items), capacity=capacity))


def read_export(path, mode='auto'):
    source = Path(path)
    if not source.is_file() or source.suffix.lower() != '.json':
        raise ExportError('请选择一个完整的平安志 JSON 导出文件（I01）')
    try:
        raw = json.loads(source.read_text('utf-8-sig'), parse_float=Decimal)
        return normalize(raw, mode)
    except ExportError:
        raise
    except json.JSONDecodeError as exc:
        raise ExportError(f'JSON 第 {exc.lineno} 行第 {exc.colno} 列无法解析，请重新导出（I03）') from exc
    except UnicodeDecodeError as exc:
        raise ExportError('文件编码应为 UTF-8，请使用原始导出文件（I04）') from exc
    except (KeyError, ValueError, AttributeError, TypeError, IndexError, OverflowError, RecursionError) as exc:
        raise ExportError('式神、技能或御魂字段异常，请更新平安志后重新全量导出（I07）') from exc


def validate(snapshot, plan):
    """Never repair bad choices or substitute a local ranking."""
    account = snapshot['account']
    units = {u['id']: u for u in account['units'] if u['raised'] and u['name'] not in account['public_bans']}
    items = {g['id']: g for g in account['items']}
    seen, used, outfits = set(), set(), []
    fail = '配装包含重复、缺失或错位的御魂或式神，未采用（L10）'
    if not isinstance(plan, list) or len(items) != len(account['items']):
        raise PolicyError(fail)
    for choice in plan:
        if not isinstance(choice, dict):
            raise PolicyError(fail)
        key, pieces = choice.get('unit'), choice.get('items')
        if (not isinstance(key, str) or key not in units or key in seen or not isinstance(pieces, list)
                or len(pieces) != 6 or any(not isinstance(s, str) or s not in items for s in pieces)
                or len(set(pieces)) != 6 or not used.isdisjoint(pieces)
                or [items[s]['slot'] for s in pieces] != [1, 2, 3, 4, 5, 6]):
            raise PolicyError(fail)
        u = units[key]
        kit = [items[s] for s in pieces]
        seen.add(key)
        used.update(pieces)
        equipment = [g['name'] for g in kit]
        counts = Counter(equipment)
        suits = [s for s, n in counts.most_common() if n >= 4 and s in BONUS]
        panel = panel_for(u, kit, snapshot['bases'])
        outfits.append(dict(id=key, name=u['name'], copy=u['copy'], equipment=equipment,
                            panel=panel, suits=suits, soul=suits[0] if suits else '散件'))
    if len({u['name'] for u in outfits}) < account['min_species']:
        raise PolicyError('决策程序返回的不同式神数量不足，未覆盖上次结果（L11）')
    return outfits


def remaining_kits(snapshot):
    """Add only intact, verifiable worn sets. Never count a soul that the plan moves."""
    if not snapshot.get('owners') or not snapshot.get('plan'):
        return []
    plan = snapshot['plan']
    dressed = {row['unit'] for row in plan}
    moved = {g for p in plan for g in p['items']}
    by_owner = defaultdict(list)
    for g in snapshot['account']['items']:
        owner = snapshot['owners'].get(g['id'])
        if owner and g['id'] not in moved:
            by_owner[tuple(owner)].append((g['slot'], g['id']))
    extras = []
    for u in snapshot['account']['units']:
        if not u['raised'] or u['id'] in dressed or u['name'] in snapshot['account']['public_bans']:
            continue
        kit = sorted(by_owner.get((u['name'],u['copy']), ()))
        if [slot for slot, _ in kit] == [1,2,3,4,5,6]:
            extras.append(dict(unit=u['id'], items=[v for _,v in kit]))
    return extras


def prepared(snapshot):
    """Freeze the entire bench before drafting. The main page still shows the issued plan."""
    extras = remaining_kits(snapshot)
    return validate(snapshot, [*snapshot['plan'], *extras]) if extras else list(snapshot['ours'])


@contextmanager
def exclusive(home=APP):
    path = Path(home) / LOCK
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('a+b') as f:
        f.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ExportError('请先关闭侧栏或另一个配装任务，再重试（I02）') from exc
        yield


def store(snapshot, home=APP):
    target = Path(home) / SESSION
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as stage:
        file = Path(stage) / 'checked.json'
        file.write_text(json.dumps({k: v for k, v in snapshot.items() if k != 'ours'},
                                   ensure_ascii=False, separators=(',', ':'), allow_nan=False), encoding='utf8')
        os.replace(file, target)


def recover(home=APP, *, current=True):
    target = Path(home) / SESSION
    if not target.is_file():
        return None
    try:
        snapshot = json.loads(target.read_bytes())
        if snapshot['format'] != 2 or type(snapshot.get('rank', 8)) is not int or snapshot.get('rank', 8) not in range(1, 9):
            raise ValueError
        snapshot['ours'] = validate(snapshot, snapshot['plan'])
        if current and snapshot['revision'] != revision():
            raise PolicyError('检测到决策程序已更新，请重新计算配装（B05）')
        return snapshot
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ExportError('上次结果不完整，请重新导入原始 JSON（I27）') from exc


def draft_capacity(policy, snapshot, progress, clock=perf_counter_ns):
    """Measure this revision's first pick on this computer, outside live matches.

    The roster always stays intact. Grow the option count gradually to avoid
    sending hundreds of candidates to a combinatorial search in a single jump.
    An over-budget probe brackets the boundary for a binary search.
    """
    roster = prepared(snapshot)
    ids = [u['id'] for u in roster]
    account = snapshot['account']
    base = dict(phase='pick', ours=roster, picked=[], revealed=[],
                bans=account['public_bans'], mode=account['mode'])
    low, high = 0, len(ids)+1
    probe = min(len(ids), account['min_species'])
    while low+1 < high:
        progress(f'正在试算翻牌速度  ·  {probe} 位候选')
        if not policy.proc:
            validate(snapshot, policy.begin(account))
        started = clock()
        try:
            policy.ask('draft', dict(base, options=ids[:probe]))
            elapsed = (clock()-started) / 1_000_000_000
        except PolicyTimeout:
            elapsed = math.inf
        if elapsed <= 1.:
            low = probe
        else:
            high = probe
            if not low:
                break
        if high <= len(ids):
            probe = (low+high)//2
        else:
            growth = .5 if elapsed < .08 else .24 if elapsed < .3 else .1
            probe = min(len(ids), low+max(1, int(low*growth)))
    return low, len(roster)


def calculate(snapshot, home=APP, *, progress=lambda text: None, folder=None):
    with exclusive(home):
        progress('正在启动本地决策程序')
        fingerprint = revision(folder)
        with Brain(folder) as policy:
            progress('正在按式神和御魂计算配装')
            plan = policy.begin(snapshot['account'])
            progress('正在核对每个位置和每件御魂')
            outfits = validate(snapshot, plan)
            result = dict(snapshot, plan=plan, ours=outfits, revision=fingerprint, format=2)
            limit, total = draft_capacity(policy, result, progress)
            result.update(draft_limit=limit, draft_total=total)
            if policy.proc:
                policy.finish(0)
        if fingerprint != revision(folder):
            raise PolicyError('计算期间决策程序已更新，请重新计算配装（B05）')
        store(result, home)
        return result


def prepare(path, home=APP, *, mode='auto', progress=lambda text: None, folder=None, rank=8):
    progress('正在核对导出格式与穿戴记录')
    if type(rank) is not int or rank not in range(1, 9):
        raise ExportError('请检查斗技段位（I28）')
    return calculate(dict(read_export(path, mode), rank=rank), home, progress=progress, folder=folder)

