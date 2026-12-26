"""Only visible facts and confirmed outfits cross the decision boundary."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
import math

from duel_book import HEROES, LEADERS, NAMES, by_title, lookup, skill, effect
from duel_bridge import Brain, PolicyError
from duel_inventory import validate, prepared
from duel_states import Observed, battle_panel
from duel_history import Ledger
from duel_prices import estimate
from duel_present import Disk, disks, extra_route
from duel_options import secondary_actions, SELECTIONS, EXTRA_ACTORS, SECONDARY

PICK = (2, 3, 5, 1, 6)
ORDER = tuple(f'{side}-{i}' for side in ('ally', 'enemy') for i in (*PICK, 4))
CAMPS = ('ally', 'enemy')
TARGET_NAMES = dict(all_enemies='敌方全体，点谁都行', all_allies='我方全体，无需挑人',
                    field='直接放', self='直接放，无需选目标')
SEALS = {1205: '复活印', 1206: '反伤印', 1207: '治疗印'}
CONTROL = {'眩晕', '晕眩', '睡眠', '沉睡', '深度睡眠', '深度冰冻', '冰冻', '放逐', '石化', '混乱'}
UNTARGETABLE = {'放逐', '隐匿', '无法选中', '不可选中'}


@dataclass(frozen=True)
class PickAdvice:
    # Labels distinguish copies of the same unit on this account.
    choices: tuple[tuple[str, float], ...]


def pick_advice(reply, hand, options, by_id, copies):
    """Use at most three rates from this request, with the chosen unit first."""
    advice = reply.get('advice')
    if hand not in (4, 5) or not isinstance(advice, dict):
        return None
    rows = advice.get('list')
    if not isinstance(rows, list) or not 2 <= len(rows) <= len(options):
        return None
    rates = {}
    for item in rows:
        if not isinstance(item, dict):
            return None
        option, rate = item.get('option'), item.get('rate')
        if (type(option) is not int or not 0 <= option < len(options)
                or option in rates or type(rate) not in (int, float) or not 0 <= rate <= 1):
            return None
        rates[option] = rate
    first = reply['choice']
    order = sorted(rates, key=lambda i: (-rates[i], i != first))
    if order[0] != first:
        return None
    return PickAdvice(tuple(
        (card_name(by_id[options[i]], copies), rates[i]) for i in order[:3]))


@dataclass(frozen=True)
class Hint:
    state: str
    title: str
    note: str = ''
    phase: str = ''
    target: str = ''
    actor: str = ''
    path: str = ''
    seat: str = ''
    action_id: int = 0
    unit: str = ''
    slots: tuple = ()
    alternatives: tuple = ()
    fire: int | None = None
    burnt: int = 0
    warning: str = ''
    picks: tuple = ()
    bans: tuple = ()
    turn: int = 0
    camera: str = ''
    holder: str = ''
    missing: tuple = ()
    switches: tuple = ()
    conditions: tuple = ()
    shields: tuple = ()
    gear: tuple = ()
    buttons: tuple = ()
    scope: str = ''
    route: tuple = ()
    exact_hp: tuple = ()
    exact_shields: tuple = ()
    advice: PickAdvice | None = None
    # Timer ticks should not reset or replace the decision.
    timer: int | None = field(default=None, compare=False)


def error_hint(exc):
    if isinstance(exc, PolicyError):
        return Hint('error', '决策程序未能响应', str(exc))
    if isinstance(exc, PermissionError):
        return Hint('error', '目录不可写', '请将整个文件夹解压到可写位置后再试。')
    if isinstance(exc, OSError):
        return Hint('error', '文件读取失败', '请检查目录权限，并确认解压完整（C31）。')
    return Hint('error', '识别暂时中断', '本次建议已清除。请重试或重新打开侧栏（C32）。')


def gear_map(ours):
    by_name = defaultdict(set)
    for card in ours:
        by_name[card['name']].update(card['suits'])
    return dict(by_name)


def card_name(card, copies):
    label = card['name']
    if copies[label] > 1 or card['copy'] > 1:
        label += f" · {card['copy']} 号"
    return label


def _scaled(value, default, max_value=1.):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        value = default
    return round(min(max_value, max(0., value)) * 480)


def legal_targets(s, seats, actor, seen, dead, *, visible=None, marks=()):
    """Separate the policy's per-seat choice from the player-facing area of effect."""
    def enabled(j):
        if visible is None:
            return True
        slot = visible[j]
        if slot.get('selectable') is False or slot.get('merged') or slot.get('entombed'):
            return False
        ids = slot.get('selectable_by')
        return ids is None or s['id'] in ids
    scope, use = s['scope'], s.get('use')
    if scope == 'revive':
        return tuple(j for j in sorted(dead) if j < 5 and seats[j]['species'] and not seats[j]['alive'] and enabled(j))
    if use == 'none':
        return (None,)
    if use == 'self':
        return (actor,) if enabled(actor) else ()
    if use not in ('ally', 'foe', 'ally_not_self', 'any'):
        return ()
    if s['id'] == 6003:
        # Its currently held blade changes which side can be selected.
        use = 'ally' if '垂悯之刃' in marks else 'foe' if '断罪之刃' in marks else 'any'
        if use == 'any' and not any(v.get('selectable_by') is not None for v in visible or ()):
            # Other spells' orange/blue rings say nothing about this blade.
            camps = {seats[j]['ours'] for j,slot in enumerate(visible or ())
                     if slot.get('ring') and slot.get('marked_button') == s['slot'] and j in seen}
            if len(camps) != 1:
                return ()
            use = 'ally' if True in camps else 'foe'
    targets = []
    for j, seat in enumerate(seats):
        if j not in seen or not seat['alive'] or not seat['species'] or not enabled(j):
            continue
        if use != 'any' and (use != 'foe') != seat['ours']:
            continue
        if (s.get('other') or use == 'ally_not_self') and j == actor:
            continue
        if j in (5, 11) and s.get('shikigami_only'):
            continue
        conditions = {e['name'] for e in seat['effects']}
        if UNTARGETABLE & conditions:
            continue
        if s['id'] == 6132 and seat['species'] == '刻世命':
            continue
        if s['id'] == 3622 and not {'凝结', '凝结形态'} & conditions:
            continue
        targets.append(j)
    return tuple(targets)


class Match:
    """Own the policy lifecycle. Keep all transient identities strictly local to one match."""
    def __init__(self, snapshot, brain=None):
        self.snapshot = snapshot
        self.ours = prepared(snapshot)
        self.planned = {u['id'] for u in snapshot['ours']}
        limit = snapshot.get('draft_limit')
        self.plan_only = len(self.ours) > (limit if type(limit) is int else len(self.planned))
        self.account = snapshot['account']
        self.brain = brain or Brain()
        self.by_id = {u['id']: u for u in self.ours}
        self.by_name = {}
        for kit in self.ours:  # Issued outfits precede complete, unmoved worn sets.
            self.by_name.setdefault(kit['name'], []).append(kit)
        self.copies = Counter(u['name'] for u in self.account['units'])
        self.mid = None
        self.begun = False
        self.reset()

    def reset(self):
        self.observed = Observed()
        self.events = Ledger(ORDER)
        self.evidence = {}
        self.manual = {}
        self.picks = {c: [None] * 5 for c in CAMPS}
        self.bans = dict.fromkeys(CAMPS)
        self.revealed = 0
        self.draft_key = self.draft_hint = None
        self.act_key = self.act_hint = None
        self.last_menu_stamp = self.last_countdown = self.menu_turn = None
        self.menu_covered = False
        self.turns = 0
        self.life = {}
        self.dead_since = {}
        self.tombs = {}
        self.last_seen = {}
        self.before_shade = {}
        self.host_gaps = {}
        self.revealed_gear = {}
        self.history = {}
        self.outcome = 'unscored'
        self.latest_data = None
        self.leader = None

    def start(self):
        # A policy may initialize private per-game state during gear. Always call it, even
        # for a restored plan. Draft/act must describe what the player actually confirmed.
        fresh = self.brain.begin(self.account)
        validate(self.snapshot, fresh)
        self.begun = True

    def _finish(self):
        seats = self.latest_data['screen']['seats'] if self.latest_data else ()
        self.brain.finish(self.events.count, self.outcome, self.events.pending(seats))

    def close(self):
        try:
            if self.begun and self.brain.proc:
                self._finish()
        finally:
            self.begun = False
            self.brain.close()

    def change_match(self, mid):
        if self.mid is not None and self.begun:
            self._finish()
            self.begun = False
            self.reset()
        self.mid = mid

    def correct(self, key, name):
        if name and name not in NAMES and name not in self.by_id:
            raise ValueError('请从已收录的名称中选择。')
        if name:
            self.manual[key] = name
        else:
            self.manual.pop(key, None)
        if key in ORDER and not key.endswith('-4'):
            self.picks[key[:-2]][PICK.index(int(key[-1]))] = None
        if key.endswith('-ban'):
            self.bans[key[:-4]] = None
        if key in ORDER:
            self.observed.confirmed.pop(ORDER.index(key), None)
        self.life.pop(key, None)
        self.dead_since.pop(key, None)
        self.last_seen.pop(key, None)
        self.history.pop(key, None)
        self.revealed_gear.pop(key,None)
        self.act_key = self.draft_key = None

    def _name(self, value):
        return self.by_id[value]['name'] if value in self.by_id else value

    def corrections(self, mid):
        if self.mid is not None and mid != self.mid:
            return {}, None
        return ({i: self._name(self.manual[k]) for i, k in enumerate(ORDER[:5], 1) if k in self.manual},
                self.manual.get('ally-4'))

    def _observe(self, row):
        for camp in CAMPS:
            bans = row.get('bans', {})
            name = self.manual.get(camp + '-ban') or bans.get(camp)
            if name in HEROES:
                self.bans[camp] = name
            observed = row.get('picks', {}).get(camp, {})
            for i, floor in enumerate(PICK, 1):
                name = self.manual.get(f'{camp}-{floor}') or observed.get(i) or observed.get(str(i))
                if name in HEROES or name in self.by_id:
                    self.picks[camp][i-1] = name
        if not row.get('ban_phase') and row.get('revealed_rounds') in range(6):
            self.revealed = max(self.revealed, row['revealed_rounds'])

    def _outfit(self, key, name, gear, taken):
        manual = self.manual.get(key)
        if manual in self.by_id:
            u = self.by_id[manual]
            return u if manual not in taken and u['name'] == name else None
        reserved = {v for k,v in self.manual.items() if k != key and k in ORDER[:5] and v in self.by_id}
        choices = [c for c in self.by_name.get(name, ()) if c['id'] not in taken and c['id'] not in reserved]
        if len(choices) > 1 and gear:
            matching = [c for c in choices if gear in c['suits']]
            if matching:
                return matching[0]
        return choices[0] if choices else None

    def _lineup(self, names, observed=None):
        """Match each owned copy only once. A missing or wrong flash cannot veto a plan."""
        seen = observed or {}
        keys = ORDER[:len(names)]
        units = dict(zip(keys, names))
        used = {}
        taken = set()
        # Reserve explicit corrections, then resolve the informative copies first,
        # even if a later seat carries the only way to distinguish two namesakes.
        def priority(k):
            if self.manual.get(k) in self.by_id:
                return 0
            gear = seen.get(k)
            if gear and any(gear in u['suits'] for u in self.by_name.get(units[k], ())):
                return 1
            return 2
        for key in sorted(keys, key=priority):
            kit = self._outfit(key, units[key], seen.get(key), taken)
            if kit:
                taken.add(kit['id'])
                used[key] = kit
        return {key:used[key] for key in keys if key in used}

    def _issues(self, names, count=5, lineup=None):
        used = self._lineup(names[:count]) if lineup is None else lineup
        taken = [u['id'] for u in used.values()]
        missing = [key for key in ORDER[:min(len(names),count)] if key not in used]
        switches = []
        for key,u in used.items():
            options = [c for c in self.ours if c['name'] == u['name']
                       and (c == u or c['id'] not in taken)]
            if len(options) >= 2:
                nxt = options[(options.index(u)+1)%len(options)]
                switches.append((key, u['name'], u['copy'], nxt['copy'], nxt['id']))
        return taken,tuple(missing),tuple(switches)

    def _decision(self, request, phase, options, **extra):
        if not options:
            raise PolicyError('已核验的候选不足，请检查禁选与配装（D05）')
        payload = dict(request, phase=phase, options=options, **extra)
        return self.brain.ask('draft', payload)

    def _choose(self, request, phase, options, **extra):
        choice = self._decision(request, phase, options, **extra)['choice']
        return options[choice]

    def _draft(self, row):
        ally, enemy = self.picks.values()
        picks = tuple(tuple(map(self._name, team)) for team in (ally, enemy))
        bans = tuple(self.bans.values())
        state = dict(picks=picks, bans=bans)
        choosing_ban = bool(row.get('ban_phase') and not any(ally + enemy))
        if choosing_ban and (bans[0] or row.get('ban_locked')):
            return Hint('scanning', '等待禁选结果', '双方确认后会自动进入翻牌。', '禁选', **state)
        if not choosing_ban and row.get('ban_seen') and not all(bans):
            return Hint('unclear', '请核对禁选', '点「校正」补齐双方禁用，避免推荐已禁式神。', '禁选', **state)
        key = (choosing_ban, tuple(ally), tuple(enemy), bans, self.revealed)
        if key == self.draft_key:
            return self.draft_hint
        count = max(self.revealed, sum(bool(x) for x in ally))
        picked, missing, switches = self._issues(picks[0], count=count)
        state.update(missing=missing, switches=switches)
        revealed = [n for n in enemy if n in HEROES]
        blocked = list(dict.fromkeys([*self.account['public_bans'], *(v for v in bans if v)]))
        if any(u in blocked for u in picks[0] if u):
            return Hint('unclear','请核对禁选','已翻牌的式神与禁用记录冲突。点「校正」核对。','翻牌',**state)
        request = dict(ours=self.ours, picked=picked, revealed=revealed, bans=blocked, mode=self.account['mode'])
        if choosing_ban:
            options = list(dict.fromkeys(u['name'] for u in self.account['units'] if u['name'] not in blocked))
            name = self._choose(request, 'ban', options)
            hint = Hint('advice', '禁用 ' + name, '从已拥有且未被禁用的式神中选择。', '禁选', unit=name, **state)
        elif count < 5:
            candidates = self.snapshot['ours'] if self.plan_only else self.ours
            options = [u['id'] for u in candidates if u['id'] not in picked and u['name'] not in blocked
                       and not (missing and u['name'] in picks[0])]
            if self.plan_only:
                state['warning'] = '选人只在配装单里推荐'
            if not options or len(options) + count < 5 and not missing:
                return Hint('empty', '可选式神不足', '禁用后凑不齐 5 位。请核对禁选或重新配装。', '翻牌', **state)
            decision = self._decision(request, 'pick', options)
            uid = options[decision['choice']]
            state['advice'] = pick_advice(decision, count+1, options, self.by_id, self.copies)
            u = self.by_id[uid]
            note = f"{u['soul']}  ·  速度 {u['panel']['speed']:.1f}  ·  已见对方 {len(revealed)} 位"
            if uid not in self.planned:
                note = '保留现装  ·  ' + note
            hint = Hint('advice', '选 ' + card_name(u, self.copies), note,
                        f'翻牌  {count+1} / 5', unit=uid, **state)
        else:
            name = self.manual.get('ally-4') or self._choose(request, 'commander', list(LEADERS))
            self.leader = name
            options = [list(pair) for pair in combinations(LEADERS[name]['actives'], 2)]
            pair = self._choose(request, 'actives', options, leader=name)
            hint = Hint('advice', '选 ' + name, '请在游戏内确认两项主动技能。', '阴阳师',
                        target='  +  '.join(skill(i)['name'] for i in pair), unit=name, **state)
        self.draft_key, self.draft_hint = key, hint
        return hint

    def _seats(self, row):
        # Use the locked card for identity. Do not reuse the conflicting lane's health.
        stamp = row['timestamp']
        observed = {s['slot']: s for s in row.get('slots', ())}
        slots = {}
        for i, key in enumerate(ORDER):
            seat = dict(observed.get(key, {}))
            camp = key[:-2]
            picked = self.picks[camp][i % 6] if i % 6 < 5 else None
            name = self._name(self.manual.get(key) or picked)
            if name and (seat.get('conflict') or seat.get('unit') not in (name, None)):
                seat.update(registered=False, hp=None, shield=None, equipment=None)
            if not name and not seat.get('conflict') and seat.get('identity'):
                name = seat.get('unit')
            if key == row.get('actor_slot') and row.get('panel_owner') and not name:
                name = row.get('actor')
            if name not in NAMES:
                name = None
            seat['unit'] = name
            if self.history.get(key) != name:
                self.life.pop(key, None)
                self.dead_since.pop(key, None)
                self.last_seen.pop(key, None)
                self.before_shade.pop(key, None)
                self.history[key] = name
                self.revealed_gear.pop(key,None)
            positive = bool(seat.get('registered') and (seat.get('hp') or 0) > 0 and not seat.get('conflict'))
            ring = bool(seat.get('ring') and not seat.get('conflict') and seat.get('life') != 'dead')
            actor = key == row.get('actor_slot') and row.get('panel_owner') and row.get('panel')
            emblem = seat.get('life_proof') in ('emblem','marker') and not seat.get('conflict')
            if seat.get('foreign_bar') or seat.get('obscured'):
                self.life.pop(key, None)
                self.last_seen.pop(key, None)
                self.dead_since.pop(key, None)
                seat.update(unavailable=True, registered=False, hp=None, shield=None)
            elif seat.get('merged'):
                self.life[key] = 'alive'
                self.dead_since.pop(key, None)
                self.last_seen.pop(key, None)
            elif seat.get('entombed') or seat.get('life_proof') == 'defeat':
                self.life[key] = 'dead'
                self.dead_since.pop(key, None)
                self.last_seen.pop(key, None)
            elif positive or ring or actor or emblem or seat.get('life_proof') == 'menu':
                self.life[key] = 'alive'
                self.dead_since.pop(key, None)
                if positive:
                    self.last_seen[key] = stamp, seat['hp'], seat.get('shield')
            elif seat.get('life') == 'dead' and not seat.get('conflict') and not row.get('detail'):
                # A moving effect can erase a bar for about a second. Never present that as a KO.
                first = self.dead_since.setdefault(key, stamp)
                if stamp - first >= (1.25 if camp == 'enemy' else .7):
                    self.life[key] = 'dead'
                    self.last_seen.pop(key, None)
            else:
                self.dead_since.pop(key, None)
            # Losing the detector's seat label for a frame cannot restore a
            # target. Require fresh evidence before using that lane again.
            if camp == 'enemy' and seat.get('unavailable') and self.life.get(key) == 'alive' and not (
                    actor or positive or ring or emblem or seat.get('merged')):
                self.life[key] = 'pending'
            if self.life.get(key) == 'pending':
                seat['unavailable'] = True
            seat['alive'] = self.life.get(key) != 'dead'
            last, hp, shield = self.last_seen.get(key, (-100., None, None))
            # A missing bar is not a defeat. Preserve a confirmed position
            # through a short effect or a camera change.
            seat['visible'] = self.life.get(key) == 'alive' and not seat.get('conflict')
            if not positive:
                seat['hp'] = hp if stamp - last < 3.0 else None
                seat['shield'] = shield if stamp - last < .8 else None
            if seat.get('merged') or seat.get('entombed') or seat.get('unavailable') or seat.get('life') == 'dead' and not positive and not actor:
                seat['visible'] = False
            self.evidence[key] = (None if not seat['visible'] else 'ring' if ring else
                                  'bar' if positive else 'actor' if actor else seat.get('life_proof') if emblem else 'prior')
            slots[key] = seat
        if row.get('button_check') and row.get('panel'):
            # One empty lane in an otherwise clear formation can still be
            # labelled alive while the defeat check is pending. Do not offer
            # an old position without health or a target ring in that gap.
            foes = [k for k in ORDER[6:11] if slots[k]['unit'] and slots[k]['alive']
                    and not slots[k].get('merged') and not slots[k].get('unavailable')]
            uncertain = [k for k in foes if self.evidence[k] in (None, 'prior')]
            if len(foes) >= 3 and len(uncertain) == 1:
                key = uncertain[0]
                if self.evidence[key] == 'prior' and slots[key].get('hp') is None:
                    slots[key].update(visible=False, unavailable=True)
                    self.life[key] = 'pending'
                    self.evidence[key] = None
        self._missing_host(row, slots)
        self._shades(row, slots)
        return slots

    def _missing_host(self, row, slots):
        # The caster cannot merge with herself. Confirm a missing host on
        # separate manual turns, with other enemy bars and target rings in view.
        for key in ORDER[6:11]:
            host = slots[key]
            if (host['unit'] != '葛叶' or not host['alive'] or self.evidence[key]
                    or host.get('hp') or host.get('ring') or host.get('merged')):
                self.host_gaps.pop(key, None)
                continue
            if (self.life.get(key) != 'pending' or host.get('conflict')
                    or not row.get('panel') or not row.get('button_check') or not row.get('panel_owner')
                    or row.get('auto') or row.get('nonstandard') or row.get('detail')
                    or row.get('side') != 'ally' or row.get('turn') is None):
                continue
            peers = [slots[k] for k in ORDER[6:11] if k != key and slots[k]['visible']
                     and slots[k].get('registered') and slots[k].get('hp')]
            if len(peers) < 2 or not any(s.get('ring') for s in peers):
                continue
            stamp, turn = row['timestamp'], row['turn']
            first, previous, actor = self.host_gaps.setdefault(key, (stamp, turn, row.get('actor_slot')))
            if turn != previous and row.get('actor_slot') != actor and stamp-first >= 1.5:
                self.life[key] = 'dead'
                self.last_seen.pop(key, None)
                self.host_gaps.pop(key, None)
                host.update(alive=False, visible=False, hp=None, shield=None)

    @staticmethod
    def _progress(row):
        rail = {(p['side'], p['unit']): p['y'] for p in row.get('rail', ())
                if p.get('side') in CAMPS and p.get('unit') and isinstance(p.get('y'), (float, int))}
        ranks = sorted(set(rail.values()))
        return {k:.8 * (ranks.index(y)+1) / len(ranks) for k,y in rail.items()}

    def _shades(self, row, slots):
        """Remember the last visible values, never grant targeting through a transformation."""
        hosts = {k[:-2] for k,s in slots.items() if s['unit'] == '葛叶' and s['alive']}
        if not hosts and not self.before_shade:
            return
        progress = self._progress(row)
        ordered = tuple(slots.values())
        for index, (key, seat) in enumerate(slots.items()):
            name = seat['unit']
            if (not name or key.endswith('-4') or name == '葛叶' or not seat['alive']
                    or seat.get('foreign_bar') or key[:-2] not in hosts):
                self.before_shade.pop(key, None)
                continue
            if seat.get('conflict'):
                continue
            previous = self.before_shade.get(key, {})
            if seat.get('merged'):
                seat.update(hp=previous.get('hp'), shield=previous.get('shield'),
                            frozen_bar=previous.get('bar'), frozen_effects=previous.get('effects', ()),
                            visible=False)
                continue
            if seat.get('unavailable') or not seat.get('registered') or not (seat.get('hp') or 0) > 0:
                continue
            bar = progress.get((key[:-2], name))
            if key == row.get('actor_slot') and row.get('panel_owner'):
                bar = 1.
            effects = previous.get('effects', ())
            if 'icons_full' in seat or 'observed_states' in seat:
                effects = tuple(self.observed.read(ordered, index))
            self.before_shade[key] = dict(hp=seat['hp'], shield=seat.get('shield'),
                bar=bar if bar is not None else previous.get('bar'), effects=effects)

    def _screen(self, row, slots, actor, fire, lineup):
        seats, seen, dead = [], set(), set()
        ordered = tuple(slots.values())
        positions = self._progress(row)
        for i, (key, seat) in enumerate(slots.items()):
            ours = i < 6
            name = seat['unit'] or ''
            hp = seat.get('hp')
            alive = seat['alive']
            if alive and seat['visible'] and name:
                seen.add(i)
            if not alive and not seat.get('entombed'):
                dead.add(i)
            if seat.get('merged'):
                progress = seat.get('frozen_bar')
                effects = list(seat.get('frozen_effects', ()))
            else:
                progress = positions.get((key[:-2], name))
                effects = self.observed.read(ordered, i)
            if not ours and name == '言灵' and alive and not seat.get('merged') and row.get('false_fire'):
                effects = [effect('义火', int(row['false_fire']))] + [e for e in effects if e['name'] != '义火'][:11]
            s = dict(species=name, ours=ours, alive=alive, summoner=None, effects=effects,
                     hp=_scaled(hp, 1.) if alive else 0, shield=_scaled(seat.get('shield'), 0.),
                     bar=480 if i == actor else _scaled(progress, .5), selectable=False,
                     selectable_by=[], hp_known=hp is not None, bar_known=progress is not None or i == actor)
            kit = None
            if ours and i != 5:
                kit = lineup.get(key)
                if kit:
                    p = battle_panel(self.observed, ordered, i, kit['panel'], self.snapshot.get('rank', 8))
                    s.update(unit=kit['id'], copy=kit['copy'], panel=p, suits=kit['suits'],
                             equipment=kit['equipment'], shield_value=s['shield'] / 480 * p['hp'])
            if name == '平将门':
                single = ours and sum(o.get('unit') == name for o in ordered[:5]) == 1
                stance = self.observed.stance(seat, i, kit, single)
                if stance:
                    s['effects'] = [stance]+[e for e in effects if e['name'] not in ('攻击架势', '防守架势')][:11]
            seats.append(s)
        self.tombs = {}
        # On screen the prison sits in the victim's lane. In the policy
        # interface it belongs to its creator and has a separate health bar.
        for i, seat in enumerate(ordered):
            if not seat.get('entombed') or i in (5,11):
                continue
            keepers = [j for j,k in enumerate(ordered) if k['unit'] == '须佐之男'
                       and not k.get('conflict') and (j<6) != (i<6)]
            if len(keepers) != 1:
                continue
            keeper, ratio = keepers[0], seat.get('tomb_hp')
            self.tombs[len(seats)] = i
            seats.append(dict(species='', ours=keeper<6, alive=True, summoner=keeper,
                              effects=[effect('雷冢')], hp=_scaled(ratio,1.), hp_known=ratio is not None,
                              shield=0, bar=0, bar_known=False, selectable=False, selectable_by=[]))
        seen.add(actor)
        screen = dict(seats=seats, actor=actor, fire=fire, usable=fire + int(row.get('wish_orbs') or 0), buttons=[])
        return screen, seen, dead

    def _secondary(self, row, screen, slots, seen, info):
        window, ids = row['secondary']
        if window not in SELECTIONS or info['actor'] != EXTRA_ACTORS.get(window, info['actor']):
            return Hint('unclear', '这一步请自己选', '未核实当前弹窗的出手者。', '特殊选择', **info)
        seats, visible = screen['seats'], tuple(slots.values())
        actions = secondary_actions(window, ids, seats, seen, visible)
        if not actions:
            return Hint('unclear', '这一步请自己选', '特殊选项或目标尚未读全。', SELECTIONS[window], **info)
        screen['buttons'] = [dict(id=sid, name=SECONDARY[sid]['skill'], kind='active', allowed=True) for sid in ids]
        key = ('secondary', window, row.get('turn'), screen['actor'],
               tuple(s.get('unit') for s in seats[:5]),
               tuple((a['id'], a['option'], a['target']) for a in actions))
        if key != self.act_key:
            data = dict(window=window, screen=screen, recent=self.events.recent(row, screen, window), actions=actions)
            result = self.brain.ask('act', data)
            self.latest_data = data
            self.act_key, self.act_hint = key, actions[result['choice']]
        a = self.act_hint
        j = a['target']
        label = a['option'] or ''
        if j is not None:
            label = ('我方  ' if j < 6 else '对方  ') + seats[j]['species']
            if sum(i['species'] == seats[j]['species'] and i['ours'] == seats[j]['ours'] for i in seats) > 1:
                label += f' · 第 {j%6+1} 手'
        info['route'] = extra_route(window,a['skill'],a.get('option'),label)
        info['scope'] = 'secondary'
        return Hint('advice', a['skill'], '按名称选择画面中的选项。', SELECTIONS[window],
                    target=label, action_id=a['id'], seat=ORDER[j] if j is not None else '', **info)

    def _battle(self, row):
        self.observed.remember(row, ORDER)
        self.events.observe(row)
        slots = self._seats(row)
        board = tuple((k, s['unit'], s['alive'], s.get('hp')) for k, s in slots.items())
        conditions = tuple((k, '雷冢' if s.get('entombed') else '暂时离场' if s.get('merged')
                            else '待确认')
                           for k,s in slots.items() if s.get('entombed') or s.get('merged')
                           or s.get('unavailable') and s['alive'])
        for k in (*ORDER[:5], *ORDER[6:11]):
            s = slots[k]
            flash = s.get('equipment')
            if (not isinstance(flash, str) or not flash or not s.get('identity')
                    or s.get('conflict') or s.get('foreign_bar') or s.get('obscured')
                    or s.get('entombed') or s.get('merged') or not s['unit']):
                continue
            if k in ORDER[:5]:
                copies = self.by_name.get(s['unit'], ())
                if len(copies) < 2 or not any(flash in u['suits'] for u in copies):
                    continue
            self.revealed_gear[k] = flash
        names = [slots[k]['unit'] for k in ORDER[:5]]
        lineup = self._lineup(names, self.revealed_gear)
        # The same per-seat copy supplies the overlay, the switches and the policy panel.
        gear = {k:lineup[k]['soul'] if k in lineup else '待核对'
                for k in ORDER[:5] if slots[k]['unit']}
        gear.update((k,self.revealed_gear[k]) for k in ORDER[6:11] if k in self.revealed_gear)
        shields = tuple((k,s['shield']) for k,s in slots.items() if s['alive'] and s.get('shield'))
        info = dict(slots=board, conditions=conditions, shields=shields, gear=tuple(gear.items()),
                    exact_hp=tuple(k for k,s in slots.items() if s.get('hp_exact')),
                    exact_shields=tuple(k for k,s in slots.items() if s.get('shield_exact')),
                    buttons=disks(row,row.get('actor')), turn=row.get('turn', 0), timer=row.get('countdown'),
                    camera=row.get('camera') or '', holder=row.get('actor_slot') or '')
        if row.get('auto') or row.get('nonstandard') or row.get('detail'):
            # Hide the hint under a short overlay. Returning to the very same
            # manual menu should not reroll its target because a portrait moved.
            self.menu_covered = True
            if (row.get('auto') or row.get('side') == 'enemy' or self.menu_turn is None
                    or row.get('turn') != self.menu_turn or not self.last_countdown):
                self.act_key = None
            return Hint('empty', '暂不建议', '请返回手动战斗主界面。', '特殊画面', **info)
        if not row.get('panel') or row.get('side') != 'ally':
            if row.get('panel') is False or row.get('side') == 'enemy':
                self.act_key = None
            return Hint('scanning', '等待我方回合', '技能按钮亮起时，建议会显示在这里。', '战斗中', **info)
        key, owner = row.get('actor_slot'), row.get('actor')
        if key not in ORDER[:6] or owner not in NAMES or slots[key]['unit'] != owner or not slots[key]['alive'] or slots[key].get('merged'):
            return Hint('unclear', '正在确认出手式神', '请保持技能盘可见，或点「校正」核对我方位置。', '我方回合', **info)
        actor = ORDER.index(key)
        info['actor'] = owner
        _, missing, switches = self._issues(names, lineup=lineup)
        info.update(missing=missing, switches=switches)
        unread = row.get('unread_lit', ())
        if unread and not row.get('secondary'):
            numbers = '、'.join(map(str, unread))
            info['buttons'] = tuple(Disk(d.index, '待确认') if d.index in unread else d for d in info['buttons'])
            return Hint('unclear', f'{numbers} 号按钮未认出',
                        '按钮亮着，正在核对技能。请看游戏内的技能说明。', '我方回合', **info)
        fire = row.get('orbs', {}).get('ally')
        if not isinstance(fire, int) or fire not in range(9):
            if row.get('secondary'):
                return Hint('unclear', '这一步请自己选', '未能确认当前鬼火。', '特殊选择', **info)
            return Hint('unclear', '正在读取鬼火', '看清鬼火与可用技能后再提示。', '我方回合', **info)
        if row.get('fire_pending'):
            return Hint('scanning', '正在核对义火', '正在确认实际可用的金色鬼火。', '我方回合', **info)
        burnt = row.get('false_fire') or 0
        if type(burnt) is not int or not 0 <= burnt <= min(fire,5):
            return Hint('unclear','正在核对义火','资源读数不一致，请保持技能盘可见。','我方回合',**info)
        fire -= burnt
        info.update(fire=fire, burnt=burnt)
        screen, seen, dead = self._screen(row, slots, actor, fire, lineup)
        seats = screen['seats']
        if any(s.get('entombed') and i not in self.tombs.values() for i,s in enumerate(slots.values())):
            info['warning'] = '须佐之男位置未明，未列雷冢'
        elif any(not seats[j]['hp_known'] for j in self.tombs):
            info['warning'] = '雷冢血量为估算'
        if row.get('secondary'):
            return self._secondary(row, screen, slots, seen, info)
        marks = {e['name'] for e in seats[actor]['effects']}
        info['buttons'] = disks(row,owner,screen['usable'],marks,slots[key].get('hp'))
        if marks & (CONTROL | {'嘲讽', '强制普攻'}):
            return Hint('empty', '当前无法操作', '识别到控制状态，请观察技能盘。', '我方回合', **info)
        checking = {d.index for d in info['buttons'] if d.state == 'checking'}
        if checking and row.get('first_price_read'):
            self.act_key = None
            return Hint('scanning', '正在核对技能费用', '画面费用与估算不同，正在复读小牌。', '我方回合', **info)
        buttons = row.get('available', {})
        candidates, actions = [], []
        visible = tuple(slots.values())
        menu = [(lookup(owner, title), path) for title, path in buttons.items()]
        menu.extend(row.get('auxiliary', ()))
        for raw, path in menu:
            if not raw or raw['kind'] == 'passive':
                continue
            if raw['kind'] == 'active' and marks & {'沉默', '双封'} or raw['kind'] == 'basic' and '缴械' in marks:
                continue
            main = str(path).split('-')[0]
            if main not in ('1', '2', '3', '4'):
                continue
            slot = int(main)
            if (slot in checking or slot in row.get('disabled_buttons', ()) or slot in row.get('sealed_buttons', ())
                    or row.get('cooldowns', {}).get(slot)):
                continue
            price = row.get('prices', {}).get(slot)
            if type(price) is int and 0 <= price <= 8:
                raw = dict(raw, cost=price, measured=slot not in row.get('estimated_slots', ()))
            else:
                raw = dict(raw, cost=estimate(raw, marks, burnt, slots[key].get('hp')))
            if raw['cost'] > screen['usable']:
                continue
            options = ([dict(skill(sid), cost=raw['cost'], measured=raw.get('measured')) for sid in SEALS]
                       if raw['id'] == 1208 else [raw])
            for s in options:
                if s['scope'] == 'submenu' and s['id'] != 3382:
                    continue
                target_marks = marks
                if s['id'] == 6003:
                    # The blade shown on the button determines the target camp.
                    # It is not a status to add to the policy's input.
                    blade = slots[key].get('button_form')
                    if blade in ('垂悯之刃', '断罪之刃'):
                        target_marks = (marks - {'垂悯之刃', '断罪之刃'}) | {blade}
                legal = legal_targets(s, seats, actor, seen, dead, visible=visible, marks=target_marks)
                if s['id'] == 6003 and legal:
                    # Keep one action per selectable ally, but present the heal as a group.
                    camps = {seats[j]['ours'] for j in legal}
                    if len(camps) != 1:
                        continue
                    s = dict(s, scope='all_allies' if True in camps else 'enemy')
                if (s.get('use') == 'foe' or s['id'] == 6003 and '断罪之刃' in target_marks) and not s.get('shikigami_only'):
                    legal += tuple(j for j in self.tombs if not seats[j]['ours'])
                if not legal:
                    continue
                screen['buttons'].append(dict(id=s['id'], name=s['name'], kind=s['kind'], cost=s['cost'], cd=0, allowed=True))
                for target in legal:
                    if target is not None:
                        seats[target]['selectable_by'].append(s['id'])
                        seats[target]['selectable'] = True
                    candidates.append((s, str(path), target))
                    actions.append(dict(id=s['id'], skill=s['name'], target=target, option=None,
                                        place=100 if s['id'] == 2823 else None))
        if not actions:
            return Hint('unclear' if not buttons else 'empty', '没有可确认的招式',
                        '按钮、鬼火或可选目标不足。请自行判断这一手。', '我方回合', **info)
        # Only one choice for an unchanged open command menu. Particle
        # effects, shield flicker and tiny hp fluctuations must not make a
        # player chase different targets while the menu is still waiting.
        stamp, timer = row['timestamp'], row.get('countdown')
        if self.menu_covered:
            self.menu_covered = False
            if not (row.get('button_check') and self.menu_turn == row.get('turn')
                    and timer and self.last_countdown and 0 <= self.last_countdown-timer <= 2
                    and self.last_menu_stamp is not None and 0 < stamp-self.last_menu_stamp <= 1.6):
                self.act_key = None
        if (self.act_key is None or not row.get('button_check') or self.last_menu_stamp is None
                or not 0 <= stamp-self.last_menu_stamp <= 1.6
                or timer and self.last_countdown and timer > self.last_countdown+2):
            self.menu_turn = row.get('turn')
        self.last_menu_stamp, self.last_countdown = stamp, timer
        token = (self.menu_turn, key, owner, fire, screen['usable'], burnt,
                 frozenset((s['id'], s['cost'], path, t) for s, path, t in candidates),
                 tuple((v['species'], v['alive'], v.get('unit'), v.get('summoner')) for v in seats),
                 frozenset(marks & {'攻击架势','防守架势','断罪之刃','垂悯之刃'}))
        if self.act_key != token:
            data = dict(window='cmd', screen=screen, recent=self.events.recent(row, screen, 'cmd'), actions=actions)
            selection = self.brain.ask('act', data)['choice']
            self.latest_data = data
            self.turns = self.events.count
            self.act_key, self.act_hint = token, candidates[selection]
        else:
            # Refresh evidence and the estimate label even when the amount
            # has not changed. The chosen ID, button and target stay exact.
            chosen, path, target = self.act_hint
            self.act_hint = next(c for c in candidates if c[0]['id']==chosen['id'] and c[1:]==(path,target))
        s, path, target = self.act_hint
        label = TARGET_NAMES.get(s['scope'])
        if s['id'] == 3382:
            label = '展开招式与奥义'
        target_key = ''
        if not label and target in self.tombs:
            host = self.tombs[target]
            label = '雷冢 · ' + (seats[host]['species'] or f'第 {host%6+1} 手')
            target_key = ORDER[host]
        elif not label and target is not None:
            target_key = ORDER[target]
            side = '我方' if target < 6 else '对方'
            name = seats[target]['species']
            suffix = f' · 第 {target%6+1} 手' if sum(x['species'] == name and x['ours'] == (target < 6) for x in seats) > 1 else ''
            label = side + '  ' + name + suffix
        detail = '普攻' if s['kind'] == 'basic' else f"消耗 {s['cost']} 火" if s.get('measured') else f"估算 {s['cost']} 火"
        note = f"第 {path} 个按钮  ·  " + detail
        if s['name'] == '诳默':
            label = '只烧义火，原招不生效'
            note = f"第 {path} 个按钮  ·  " + ('估算  ·  ' if not s.get('measured') else '') + '目标为自己'
        elif int(path.split('-')[0]) in row.get('by_position', ()):
            note = f'第 {path} 键 · {detail} · 按位置认定'
            if self.evidence.get(target_key) == 'prior':
                note += ' · 沿用已见位置'
        elif self.evidence.get(target_key) == 'prior':
            note += '  ·  沿用已见位置'
        elif row.get('ambiguous_aux'):
            note += '  ·  另有按钮未核实'
        if s['id']==5976:
            note = '这一手不打，换保护'
        elif s['id']==3894:
            note = '放完还能再选一招，那一招没有伤害'
        if int(path.split('-')[0]) in row.get('partial_fire', ()):
            info['warning'] = '会用掉义火，效果打折'
        elif (target is not None and seats[target]['species'] == '百羽凤凰火'
              and '治疗' in s.get('tags', ())):
            info['warning'] = '百羽凤凰火不能恢复生命'
        info['scope'] = s['scope']
        if s['id'] in SEALS:
            info['route'] = ('占卜之印', SEALS[s['id']])
        elif s['id'] == 3382:
            info['route'] = ('月之奥义','展开后再选')
        title = '占卜 · '+SEALS[s['id']] if s['id'] in SEALS else s['name']
        return Hint('advice', title, note, '我方回合', target=label or '无需选目标', path=path,
                    seat=target_key, action_id=s['id'], **info)

    def step(self, row):
        mid = row.get('match_id', 1)
        if mid != self.mid:
            self.change_match(mid)
        if row.get('settled_result') in ('win', 'loss', 'draw'):
            self.outcome = row['settled_result']
        if row.get('scene') not in ('draft', 'battle') and not row.get('ban_phase'):
            self.act_key = None
            return Hint('scanning', '等待斗技画面', '请在禁选或翻牌前保持游戏窗口可见。', '识别中')
        if not self.begun:
            self.start()
        self._observe(row)
        if row.get('scene') == 'battle':
            return self._battle(row)
        return self._draft(row)

