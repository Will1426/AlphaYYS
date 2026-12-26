"""A popup is actionable only after seeing its actual labels. No time-based predictions."""
import re
from duel_book import TARGETS, clean

SECONDARY = {int(i): row for i, row in TARGETS.items() if row.get('window')}
EXTRA = {row['skill']: i for i, row in SECONDARY.items()}
SELECTIONS = {'extra': '迅风', 'extra_curse': '夜之楔', 'extra_moon': '月之奥义'}
MOON = ('侵掠', '飞流', '风疾', '不动')
EXTRA_ACTORS = {'extra': '初翎山风', 'extra_moon': '泷夜叉姬'}
WORDS = {re.sub('[ ·・•]', '', n): n for n in (*EXTRA, *MOON, '回合前', '回合后')}


def text_label(word):
    return WORDS.get(re.sub('[ ·・•]', '', clean(word)))


def identify(words, owner):
    """Exact high-confidence label groups from a single frame. Never retain unrecognised OCR."""
    tags = list(dict.fromkeys(v for word in words if (v := text_label(word))))
    by = {key: [] for key in SELECTIONS}
    for name in tags:
        sid = EXTRA.get(name)
        if sid:
            by[SECONDARY[sid]['window']].append(sid)
    if by['extra_curse'] and (len(by['extra_curse']) == 2 or '回合前' in tags or '回合后' in tags):
        ids = by['extra_curse']
        return 'extra_curse', tuple(ids) if len(ids) == 2 else ()
    if owner == '泷夜叉姬' and (len(by['extra_moon']) == 2 or len(set(tags) & set(MOON)) >= 2):
        # The two forms and four modifiers are fixed by this window.
        return 'extra_moon', (3383, 3384)
    if owner == '初翎山风' and by['extra']:
        ids = by['extra']
        return 'extra', tuple(ids) if {35724, 35725}.issubset(ids) else ()
    return None


def secondary_actions(window, ids, seats, seen, visible):
    actions = []
    for sid in ids:
        rule = SECONDARY.get(sid)
        if not rule or rule['window'] != window:
            return []
        if rule['use'] == 'none':
            for option in rule['options']:
                actions.append(dict(id=sid, skill=rule['skill'], option=option, place=None, target=None))
        else:
            for j, seat in enumerate(seats):
                r = visible[j]
                if not seat['alive'] or j not in seen or not seat['species'] or seat['ours'] != (rule['use'] == 'ally'):
                    continue
                if r.get('selectable') is False or r.get('merged') or r.get('entombed'):
                    continue
                if r.get('selectable_by') is not None and sid not in r['selectable_by']:
                    continue
                if any(e['name'] in ('放逐', '隐匿', '无法选中') for e in seat['effects']):
                    continue
                actions.append(dict(id=sid, skill=rule['skill'], option=None, place=None, target=j))
                seat['selectable'] = True
                seat['selectable_by'].append(sid)
    if window == 'extra_curse' and len(actions) != 4 or window == 'extra_moon' and len(actions) != 8:
        return []
    return actions


class Popups:
    def __init__(self):
        self.last = -10.
        self.prev = None
        self.holder = None
        self.last_fire = None

    def check(self, vision, frame, row):
        # Restrict full text detection to matches and moments in which a secondary dialog is possible.
        stamp = row['timestamp']
        owner, key = row.get('actor'), row.get('actor_slot')
        if owner and key and key.startswith('ally-') and row.get('side') == 'ally':
            self.holder = stamp, owner, key
        if row.get('auto') or row.get('detail') or row.get('nonstandard') or not self.holder:
            return
        when, owner, key = self.holder
        if stamp-when > 1.5 or row.get('side') == 'enemy':
            return
        if owner not in EXTRA_ACTORS.values() and not any(
                seat.get('unit') == '夜刀神' for seat in row.get('slots', ())):
            return
        # One batch at most every 0.55 s. A short-lived answer never spans a changed normal menu.
        if 0 < stamp-self.last < .55:
            if self.prev and self.prev[0] == (row.get('turn'), owner) and not row.get('panel_owner'):
                row['secondary'] = self.prev[1]
            return
        self.last = stamp
        self.prev = None
        rows, _ = vision.ocr(frame[75:475, 90:850])
        labels = [word for _, word, score in rows or () if score >= .90 and text_label(word)]
        result = identify(labels, owner)
        if result:
            self.prev = (row.get('turn'), owner), result
            row.update(secondary=result, actor=owner, actor_slot=key, side='ally', panel=True)



EXTRAS = {(row['skill'], row.get('order', 1)): int(i) for i, row in TARGETS.items()
          if row.get('stand_in') or row.get('extra_button')}
SWAPS = {name for name, n in EXTRAS if n > 1}
COSTS = {'诳默': 0, '邪光': 3, '合守': 0, '天威': 0, '花烬': 1}


def auxiliary(labels, lit, prices=()):
    """Count all readable stand-ins, including dim ones. Never renumber an unreadable sibling."""
    rows = []
    counts = {}
    for index, name in enumerate(labels, 1):
        if index == 1 and name in SWAPS:
            continue
        if name not in COSTS:
            continue
        n = counts[name] = counts.get(name, 0)+1
        sid = EXTRAS.get((name, n))
        if (not sid or index not in lit or
                name in SWAPS and any(v is None for v in labels[1:index-1])):
            continue
        raw = TARGETS[str(sid)]
        price = prices[index-1] if len(prices) >= index else None
        cost = price if type(price) is int and 0 <= price <= COSTS[name] else COSTS[name]
        rows.append((dict(id=sid, name=name, kind='active', cost=cost, use=raw['use'],
                          scope={'ally': 'ally', 'foe': 'enemy', 'self': 'self'}[raw['use']],
                          description=''), str(index)))
    return rows

