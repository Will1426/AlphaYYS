"""Observed public events between real decision windows. Never feed back a recommendation."""
from duel_book import lookup, skill


def _front(row):
    now = row.get('rail_front')
    if isinstance(now, dict):
        now = now.get('side'), now.get('unit')
    if isinstance(now, (tuple, list)) and len(now) == 2 and all(now):
        return tuple(now)
    return None


class Ledger:
    def __init__(self, order):
        self.order = order
        self.log = {}
        self.previous = set()
        self.batch = []
        self.active = None
        self.closed = self.changed = self.cast = False
        self.front = None
        self.turn = None
        self.count = 0

    def observe(self, row):
        # A rail transition, a closed manual menu and a confirmed skill
        # caption are independent. A transient lost panel alone isn't a cast.
        if row.get('auto') or row.get('nonstandard') or row.get('detail'):
            return
        if self.active and row.get('panel') is False and not row.get('countdown'):
            self.closed = True
        for event in row.get('actions', ()):
            actor, side, number = event.get('actor'), event.get('side'), event.get('turn')
            if (not event.get('confirmed') or type(number) is not int or side not in ('ally', 'enemy')
                    or not actor or not (s := lookup(actor, event.get('skill')))):
                continue
            dest = event.get('command_target') or event.get('target')
            key = dest.get('slot_id') if isinstance(dest, dict) else None
            token = (number, side, actor, s['id'])
            if token not in self.log and self.active and side == 'ally' and actor == self.active[2]:
                if self.turn is None or number >= self.turn:
                    self.cast = True
            self.log[token] = self.order.index(key) if key in self.order else None
        front = _front(row)
        if front:
            if self.front and front != self.front:
                self.changed = True
            if not self.active:
                self.front = front
        if self.active and self.closed and row.get('turn') and self.turn is not None and row['turn'] > self.turn:
            self.changed = True

    def pending(self, seats):
        out = []
        for token in sorted(self.log.keys() - self.previous):
            number, side, owner, sid = token
            matches = [i for i,s in enumerate(seats)
                       if s['species'] == owner and s['ours'] == (side == 'ally')]
            if len(matches) != 1:
                continue
            out.append(dict(kind='cast', actor=matches[0], id=sid, skill=skill(sid)['name'],
                            target=self.log[token]))
        return out

    def recent(self, row, screen, window):
        seats, i = screen['seats'], screen['actor']
        actor = (window, i, seats[i]['species'])
        if self.active != actor or sum((self.closed, self.changed, self.cast)) >= 2:
            self.count += int(window == 'cmd')
            self.batch = self.pending(seats)
            self.previous.update(self.log)
            self.turn = row.get('turn')
            self.active = actor
            self.closed = self.changed = self.cast = False
            self.front = _front(row)
        return [dict(x) for x in self.batch]

