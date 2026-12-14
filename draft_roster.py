"""Live shortlist preferences and role-preserving substitutes for draft simulations."""
from collections import defaultdict
from contextlib import closing
from math import log
from pathlib import Path
import sqlite3

from inventory_plans import audit_instances
from match_loadouts import snapshot_account
from shikigami_registry import registry

PRACTICE_ONLY = {"三尾狐", "铁鼠"}

# Cohorts reflect the public effect texts, not assumed equivalence of unique mechanics.
ROLE_PEERS = {
    # SSR 面灵气 has team gauge advance and indirect damage. Keep the
    # fallback inside that family until her individual masks are modeled.
    "面灵气": ("空相面灵气",),
    # SP 笼梦祸津神 (2026-11-11): ally protection and counterattacks from the public kit.
    # https://yys.huijiwiki.com/wiki/笼梦祸津神
    "苍风一目连": ("白藏主", "不见岳"),
}
ROLE_TERMS = (("护盾","吸收"), ("治疗","恢复生命"), ("眩晕","冰冻","沉默","变形","混乱"),
              ("行动条","新回合"), ("敌方全体","其他敌方"), ("友方目标","友方全体"),
              ("造成攻击","攻击力"), ("生命上限","当前生命"), ("鬼火","愿力"))


def read_roles(catalog):
    """Read the public skill text and naked panel once, never in the frame loop."""
    if not Path(catalog).is_file():
        return {}
    with closing(sqlite3.connect(Path(catalog).resolve().as_uri()+"?mode=ro",uri=True)) as db:
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master")}
        if not {"decision_unit","skill"} <= tables:
            return {}
        unit_columns={r[1] for r in db.execute("PRAGMA table_info(decision_unit)")}
        skill_columns={r[1] for r in db.execute("PRAGMA table_info(skill)")}
        if not {"id","name","role","hp","atk","def","spd"}<=unit_columns or not {"character_id","ordinal","effect"}<=skill_columns:
            return {}
        text_by_name=defaultdict(list)
        for name,effect in db.execute("SELECT u.name,s.effect FROM decision_unit u JOIN skill s "
                                     "ON u.id=s.character_id WHERE u.role='shikigami' AND s.ordinal>1"):
            text_by_name[name].append(effect or "")
        roles={}
        for name,*panel in db.execute('SELECT name,hp,atk,def,spd FROM decision_unit WHERE role=\'shikigami\''):
            words=" ".join(text_by_name[name])
            roles[name]=(tuple(any(term in words for term in group) for group in ROLE_TERMS),
                         tuple(float(v or 0) for v in panel))
        return roles


def closest_role(name, profiles):
    if name in registry.names:
        return name
    profile=profiles.get(name)
    cohort=ROLE_PEERS.get(name)
    if profile is None and not cohort:
        return None
    candidates=cohort or tuple(n for n in profiles if n in registry.names
                               and registry.kind_of(n)=="shikigami" and n not in PRACTICE_ONLY)
    def distance(n):
        if not profile or n not in profiles:
            return float("inf")
        terms,panel=profiles[n]
        different=sum(a!=b for a,b in zip(profile[0],terms))
        gap=sum(abs(log(a/b)) for a,b in zip(profile[1],panel) if a>0 and b>0)
        return different+gap
    return min((n for n in candidates if n in registry.names),key=distance,default=None)


def core_gaps(private,catalog):
    if not Path(private).is_file() or not Path(catalog).is_file():
        return {}
    with closing(sqlite3.connect(Path(private).resolve().as_uri()+"?mode=ro",uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='hero_skill'").fetchone():
            return {}
        account=snapshot_account(db)
    audited,_=audit_instances(private,catalog,account)
    return {key:sum(max(0,cap-level) for cap,level in zip(row["caps"][1:],row["levels"][1:]))
            for key,row in audited.items() if row["caps"] and None not in row["levels"][1:]}


def priority(item,base):
    planned=item.planned_seat if item.planned_seat is not None else 99
    tier=base.index(item.species) if item.species in base else len(base)
    return planned,tier,-item.panel.speed


def developed_instances(pool,base,gaps):
    eligible=[w for w in pool if w.species not in PRACTICE_ONLY]
    minimum={}
    for w in eligible:
        if w.key in gaps:
            minimum[w.species]=min(minimum.get(w.species,999),gaps[w.key])
    return sorted((w for w in eligible if w.key not in gaps or gaps[w.key]==minimum[w.species]),
                  key=lambda w:priority(w,base))


def live_roster(pool,base,gaps,limit=16):
    ordered=developed_instances(pool,base,gaps)
    # Give distinct flex roles a place before additional copies. Available developed
    # instances can still be chosen together; locked copies never consume a second slot.
    first={}
    for item in ordered:
        first.setdefault(item.species,item)
    rest=[item for item in ordered if item!=first[item.species]]
    return tuple((*first.values(),*rest))[:limit]
