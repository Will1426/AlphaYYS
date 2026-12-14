"""Scenario-bound recall of equipped instances; the online budget limits work per reveal."""
from collections import Counter
from ladder_profiles import PROFILES


def eligible_instances(audit):
    best = {}
    for row in audit.values():
        name = row['species']
        lv = row['levels']
        core = sum((v or 0) for v in lv[1:])
        best[name] = max(best.get(name, 0), core)
    eligible, excluded = set(), {}
    for key, row in audit.items():
        name, lv = row['species'], row['levels']
        if name not in PROFILES or '练习' in PROFILES[name].counters:
            excluded[key] = '练习或增收用途'
        elif lv and all(v == 1 for v in lv) and (not row.get('caps') or max(row['caps'][1:], default=1) > 1):
            excluded[key] = '待培养 · 全部技能一级，核心技能尚未升满'
        elif sum(v or 0 for v in lv[1:]) < best[name]:
            excluded[key] = '同名实例的核心技能更完整'
        else:
            eligible.add(key)
    return eligible, excluded


def orb_provider(species, soul):
    return species in ("因幡辉夜姬","流光追月神","千姬","辉夜姬","福悦座敷童子") or soul=="火灵"


def supply_replacement(draft,base,position):
    return position<min(3,len(base)) and base[position]=="神无月" and "神无月" in draft.excluded


def matches(draft, names):
    visible = Counter(filter(None, draft.enemy))
    return sum((visible & Counter(names)).values())


def recall_scores(draft, index):
    """Do not pool a banned template with legal continuations of a partial reveal."""
    denied = draft.excluded
    scored = []
    for group in index.get('scenarios', ()):
        ban = group.get('ban')
        if (ban and ban not in denied) or set(group['enemy']) & denied:
            continue
        overlap = matches(draft, group['enemy'])
        if overlap or ban:
            scored.append(((overlap, int(bool(ban))), group))
    if not scored:
        return {}
    peak = max(k for k, _ in scored)
    groups = [g for k, g in scored if k == peak]
    values = {}
    for g in groups:
        for key, value in g['scores'].items():
            values.setdefault(key, []).append(value)
    return {key: sum(v) / len(groups) for key, v in values.items()}


def recall_pool(roster, draft, index, base, used, limit=16, opening=lambda w:False):
    from draft_roster import priority
    scores = recall_scores(draft, index)
    available = [w for w in roster if w.key not in used and w.species not in draft.excluded and w.soul != '待配御魂']
    fixed = {n for i,n in enumerate(base) if not draft.ally[i]}
    position=next((i for i,v in enumerate(draft.ally) if not v),5)
    supply=supply_replacement(draft,base,position)
    available.sort(key=lambda w:(supply and not orb_provider(w.species,w.soul),w.species not in fixed,-scores.get(w.key,0),not opening(w),priority(w,base)))
    return tuple(available[:limit])
