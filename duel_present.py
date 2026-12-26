"""What to draw for an open command menu. Never infer a legal action from a label."""
from dataclasses import dataclass
from duel_book import HEROES, lookup, skills_of
from duel_prices import estimate
from duel_options import COSTS


@dataclass(frozen=True)
class Disk:
    index: int
    title: str
    price: int | None = None
    state: str = 'unknown'
    cooldown: int | None = None
    estimated: bool = False


def disks(row, owner, usable=None, marks=(), hp=None):
    if not row.get('panel') or row.get('side') != 'ally' or row.get('auto') or row.get('detail'):
        return ()
    if row.get('secondary'):
        return ()
    active = {int(str(p)):name for name,p in row.get('available',{}).items() if str(p).isdigit()}
    extras = {int(p):s for s,p in row.get('auxiliary',()) if str(p).isdigit()}
    for j,s in extras.items():
        active[j] = s['name']
    labels = row.get('button_titles',())
    count = row.get('command_count') or max(len(labels),max(active,default=0),3 if owner in HEROES and active else 0)
    if not count or count>8:
        return ()
    normal = {s['slot']:s for s in skills_of(owner)} if owner in HEROES and count==3 else {}
    result = []
    for i in range(1,count+1):
        name = active.get(i) or (labels[i-1] if i<=len(labels) else None)
        if not name and i in row.get('passive_slots',()):
            name='被动'
        if (not name or name=='被动') and i in normal and (i in row.get('disabled_buttons',()) or
                i in row.get('cooldowns',{}) or normal[i]['kind']=='passive'):
            name = normal[i]['name']
        s = extras.get(i) or lookup(owner,name)
        price = row.get('prices',{}).get(i)
        guessed = i in row.get('estimated_slots',())
        if type(price) is not int:
            if s and s.get('kind') not in ('passive',):
                price = estimate(s,marks,row.get('false_fire') or 0,hp)
                guessed = s['kind'] != 'basic' and (s.get('cost') or name in COSTS) != 0
            else:
                price = None
        cd = row.get('cooldowns',{}).get(i)
        if name=='被动' or s and s.get('kind')=='passive':
            state,price='passive',None
        elif cd:
            state='cooldown'
        elif (i in row.get('sealed_buttons',()) or
              s and ((s['kind']=='active' and set(marks)&{'沉默','双封'}) or
                     (s['kind']=='basic' and '缴械' in marks))):
            state='sealed'
        elif price is not None and usable is not None and price>usable:
            state='short'
        elif i in row.get('disabled_buttons',()):
            state='disabled'
        elif i in active:
            state='ready'
        else:
            state='unknown'
        pending = row.get('pending_prices',{}).get(i)
        if (i in active and state in ('ready','short') and s and s['kind']=='active'
                and type(pending) is int and pending != price and i not in row.get('prices',{})):
            price, state, guessed = None, 'checking', False
        result.append(Disk(i,name or '待确认',price,state,cd,bool(guessed)))
    return tuple(result)


def extra_route(window,name,option,recipient):
    if window=='extra_curse':
        return name,option
    if window=='extra_moon':
        return name,option
    return name,recipient or '确认目标'

