"""Public duel vocabulary. Recognition metadata only, independent of any policy."""
import json
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
GUIDE = json.loads((ROOT / 'duel-guide.json').read_bytes())
RULES = json.loads((ROOT / 'duel-rules.json').read_bytes())
TARGETS = json.loads((ROOT / 'skill-targets.json').read_bytes())
ROSTER = json.loads((ROOT / 'offline-roster.json').read_bytes())
PANELS = ('hp', 'attack', 'defense', 'speed', 'crit', 'crit_damage', 'effect_hit', 'effect_resist')
HEROES = {v['name']: v for v in GUIDE['heroes'].values()}
LEADERS = {v['name']: v for v in GUIDE['leaders'].values()}
NAMES = tuple(HEROES) + tuple(LEADERS)
if (GUIDE['version'] != RULES['version'] or GUIDE['skills'].keys() != RULES['skills'].keys()
        or HEROES.keys() != RULES['rarity'].keys()):
    raise ValueError('技能说明与识别表版本不一致，请重新解压完整目录（D01）')


def clean(name):
    return name.replace('\u200b', '').strip()


def ids(owner):
    if owner in HEROES:
        return tuple(HEROES[owner]['skills'])
    if owner in LEADERS:
        entry = LEADERS[owner]
        # The three seals share a label but have distinct skill IDs.
        seals = (1205,) if 1208 in entry['actives'] else ()
        return (entry['basic'], *entry['actives'], *seals, *entry['passives'])
    return ()


@lru_cache(maxsize=1024)
def skill(sid):
    raw = GUIDE['skills'][str(sid)]
    rule = RULES['skills'][str(sid)]
    actual = TARGETS.get(str(sid), {})
    if actual.get('window'):
        actual = {}
    return {**raw, **rule, 'id': sid, 'name': clean(raw['name']),
            'use': actual.get('use', rule.get('use')), 'seen': actual.get('seen', 0)}


@lru_cache(maxsize=320)
def skills_of(owner):
    return tuple(skill(i) for i in ids(owner))


@lru_cache(maxsize=320)
def by_title(owner):
    result = {}
    for s in skills_of(owner):
        result.setdefault(s['name'], s)
    return result


def lookup(owner, title):
    return by_title(owner).get(clean(title)) if title else None


def tags(row):
    return set(row.get('tags', ()))


def effect(name, stacks=1):
    name = RULES['alias'].get(name, name)
    return dict(name=name, stacks=stacks, kind=RULES['kind'].get(name, 0), turns=None, shared=None)

