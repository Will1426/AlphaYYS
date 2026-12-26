"""Disambiguate observed icons via the public state model and confirmed casts."""
from functools import lru_cache
import json
from pathlib import Path
from duel_book import effect

MODEL = Path(__file__).with_name('duel-state-model.json')


@lru_cache(maxsize=1)
def rules():
    return json.loads(MODEL.read_bytes()) if MODEL.is_file() else {}


@lru_cache(maxsize=1)
def names():
    from coach_icons_full import meanings, counts
    count = counts()
    return {key: [n for n in options if count.get(n)] for key, options in meanings().items()}


def prob(tree, clues):
    while len(tree) > 1:
        key = tuple(tree[1]) if isinstance(tree[1], list) else tree[1]
        tree = tree[3] if clues.get(key, 99) <= tree[2] else tree[4]
    return tree[0]


class Observed:
    """No state is invented to fill an empty position. An unreadable badge is unknown."""
    def __init__(self):
        self.casts = {}
        self.turn = -1
        self.swaps = set()
        self.confirmed = {}

    def remember(self, row, order):
        n = int(row.get('turn') or 0)
        if n < self.turn:
            self.casts.clear()
            self.swaps.clear()
            self.confirmed.clear()
        self.turn = n
        for e in row.get('actions', ()):
            when = e.get('turn')
            if (not e.get('confirmed') or not isinstance(when, int) or when >= n
                    or e.get('side') not in ('ally', 'enemy')):
                continue
            target = e.get('command_target') or e.get('target')
            key = target.get('slot_id') if isinstance(target, dict) else None
            if e['side'] == 'ally' and e.get('actor') == '平将门' and e.get('skill') == '时隙轮转':
                self.swaps.add(when)
            self.casts[when] = (e['side'] == 'ally', e.get('actor'), e.get('skill'),
                                order.index(key) if key in order else None)
        # Keep the entire match. Only the model input age is capped below.

    def clues(self, slots, index):
        mine = index < 6
        s = slots[index]
        out = {'ours': 0 if mine else 99, 'turn': min(self.turn, 98),
               'hp': min(98, round(s['hp']*100)) if s.get('hp') is not None else 100,
               'shield': min(98, round(100*(s.get('shield') or 0)))}
        for t in sorted(self.casts):
            side, actor, skill, aim = self.casts[t]
            age = max(1, min(98, self.turn-t))
            out[side == mine, skill, None] = age
            if actor:
                out[side == mine, '@'+actor, None] = age
            if aim == index:
                out[side == mine, skill, True] = age
        for i, slot in enumerate(slots):
            if slot.get('alive') and slot.get('unit'):
                out['T' if (i < 6) == mine else 'F', slot['unit']] = 0
        return out

    def stance(self, seat, index, kit, unique):
        keys = {i.get('key') for i in seat.get('icons_full', ())} & {'buf492', 'buf493'}
        observed = seat.get('button_form')
        if index < 5 and observed in ('攻击架势', '防守架势') and not seat.get('conflict'):
            # The action button changes with the stance. A delayed status icon
            # cannot overrule the current actor's visible button.
            self.confirmed[index] = (observed == '攻击架势', len(self.swaps))
        elif len(keys) == 1 and not seat.get('conflict'):
            self.confirmed[index] = ('buf492' in keys, len(self.swaps))
        if index in self.confirmed:
            attack, then = self.confirmed[index]
            if index >= 6 and not keys:
                return None
        elif kit is not None and unique:
            p = kit['panel']
            attack, then = p['attack'] > 7 * p['defense'], 0
        else:
            return None
        if unique and (len(self.swaps)-then) % 2:
            attack = not attack
        return effect('攻击架势' if attack else '防守架势')

    def read(self, slots, index, limit=12):
        seat = slots[index]
        direct = {e['name']: e for e in map(effect, seat.get('observed_states', ())) if e['name']!='余烬'}
        if not seat.get('icons_full') or not seat.get('alive') or seat.get('conflict'):
            return list(direct.values())
        votes = {}
        if (seat.get('unit')=='百羽凤凰火' and not seat.get('merged') and not seat.get('obscured')
                and not seat.get('foreign_bar') and not seat.get('entombed')):
            charges = {icon['stacks'] for icon in seat['icons_full'] if icon.get('key')=='buf567'
                       and type(icon.get('stacks')) is int and 1<=icon['stacks']<=3}
            if len(charges)==1:
                # Count revivals even in bird form. Never infer a countdown
                # from a body change or from a missing corner reading.
                direct = {'余烬': effect('余烬', charges.pop()), **direct}
        for icon in seat['icons_full']:
            if icon.get('key') == 'buf567':
                continue
            if icon.get('key') and names().get(icon['key']):
                votes.setdefault(icon['key'], []).append(icon)
        model = rules().get(seat.get('unit'), {})
        x = self.clues(slots, index)
        for key, icons in votes.items():
            def likelihood(n):
                return prob(model[n]['tree'], x) if n in model else 0.
            possible = sorted(names()[key], key=likelihood, reverse=True)
            for item, n in zip(icons, possible):
                entry = effect(n, item.get('stacks') or 1)
                entry['turns'] = item.get('turns')
                direct[entry['name']] = entry
        return list(direct.values())[:limit]



@lru_cache(maxsize=1)
def panel_models():
    return json.loads(Path(__file__).with_name('duel-panel-model.json').read_bytes())


RANK_HP = (2.07, 2.12, 2.17, 2.22, 2.27, 2.32, 2.37, 2.42)


def battle_panel(observed, slots, index, prepared, rank):
    """Estimate at time of action, without altering the gear/draft panel or an opponent."""
    import math
    panel = dict(prepared)
    panel['hp'] *= RANK_HP[rank-1]
    model = panel_models().get(slots[index]['unit'])
    if model:
        clues = observed.clues(slots, index)
        for name, (kind, start, trees) in model.items():
            if name not in panel:
                continue
            delta = start + sum(prob(tree, clues) for tree in trees)
            panel[name] = panel[name]*math.exp(delta) if kind == 'log' else max(0., panel[name]+delta)
    return panel
