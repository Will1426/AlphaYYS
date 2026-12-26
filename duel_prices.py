"""Count only verified resources. Red false fire is part of the HUD total, not spendable gold."""
from duel_book import lookup
from duel_flames import false_fires
from duel_options import COSTS


def estimate(skill, marks, false=0, hp=None):
    """Use only modifiers supported by the current evidence. Never apply them to the badge twice."""
    cost = skill['cost']
    if cost and skill['kind'] == 'active' and '虚妄迷障' in marks:
        cost += 3
    if '心净明' in marks and isinstance(hp, (int, float)) and 0 < hp <= 1:
        cost = max(0, cost - int((1-hp+1e-10)/.3))
    return max(0, cost-false)


def resolve(labels, badges, owner, burnt, lit):
    """Return visible labels and gold charges. Treat contradictory or unreadable replacements separately."""
    names, prices, blocked, estimated, uncertain = list(labels), [], set(), set(), set()
    for i, (name, badge) in enumerate(zip(labels, badges), 1):
        price, colour, claw = badge
        prices.append(None)
        if price == '被动':
            names[i-1] = '被动'
            blocked.add(i)
            continue
        s = lookup(owner, name)
        if s and s['kind'] == 'passive':
            blocked.add(i)
            continue
        if i not in lit:
            continue
        known_price = type(price) is int and price in range(9)
        if s and s['kind'] == 'basic':
            prices[-1] = 0
            continue
        if claw or colour == 'red':
            # A red tag shows the original price. Its value must never
            # be sent as the gold cost of the replacement.
            if (i == 1 or claw and colour == 'gold' or
                    burnt is not None and (burnt <= 0 or known_price and not 0 < price <= burnt) or
                    not claw and not (burnt and known_price and 0 < price <= burnt)):
                names[i-1] = None
                uncertain.add(i)
                blocked.add(i)
                continue
            names[i-1] = '诳默'
            prices[-1] = 0
            if not (claw and colour == 'red' and known_price and burnt):
                estimated.add(i)
            continue
        if not name:
            uncertain.add(i)
            continue
        if known_price:
            # A normal golden badge is already net of the false-fire deduction.
            prices[-1] = price
        elif name in COSTS:
            estimated.add(i)
    return names, prices, blocked, estimated, uncertain


class Meter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = self.fire = None
        self.first_read = True

    def count(self, image, row):
        total = row.get('orbs', {}).get('ally')
        if type(total) is not int or not 0 <= total <= 8:
            self.fire = None
            return
        names = [s.get('unit') for s in row['slots'] if s['slot'].startswith('enemy-') and s['slot'] != 'enemy-4']
        if total == 0 or len(names) == 5 and all(names) and '言灵' not in names:
            self.fire = None
            row['false_fire'] = 0
            return
        seen = false_fires(image, total)
        now = row['timestamp']
        token = (total, seen)
        if self.fire and self.fire[1] == token and 0 < now-self.fire[0] <= 1.45:
            row['false_fire'] = seen
        elif seen or (self.fire and 0 < now-self.fire[0] <= 1.45 and self.fire[1][1]):
            row['fire_pending'] = True
        self.fire = now, token

    def confirm(self, stamp, menu, badges, prior=None, more=()):
        """Two independently read frames of the same skill row, never a vote from a previous turn."""
        old = self.prev
        self.prev = stamp, menu, badges
        self.first_read = not old or old[1] != menu or not 0 < stamp-old[0] <= 1.45
        if self.first_read:
            old = (None, None, [(None,None,False)]*len(badges))
        if prior is None or len(prior) != len(badges):
            prior = [(None,None,False)]*len(badges)
        result = []
        for j, (price, colour, claw) in enumerate(badges):
            # Only still-visible disks appear in prior/more. An unreadable
            # digit can be recovered from two nearby, matching gold tags.
            past = [prior[j], *(votes[j] for votes in more if len(votes)==len(badges))]
            last = old[2][j]
            if colour == 'gold' and price is None and not claw:
                amounts = [n for n,c,t in past if c=='gold' and type(n) is int and not t]
                if len(amounts) >= 2 and len(set(amounts)) == 1:
                    price = amounts[0]
            votes = [last, *past]
            verified = any(p==price and (colour is None or c in (colour,None))
                           for p,c,_ in votes)
            result.append((price if verified else None,
                           colour if any(c==colour for _,c,_ in votes) else None,
                           claw and any(t for _,_,t in votes)))
        return result

