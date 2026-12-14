"""Local equipped commander presets. Keep the generic training roster independent."""
from dataclasses import asdict
from functools import lru_cache

from combat_declarations import compile_skill
from combat_sim import Unit
from shikigami_registry import registry
from soul_inference import Panel


PRESETS = {
    "晴明": ("基础术式", "言灵·星", "言灵·守"),
    "神乐": ("伞击", "召唤·炼狱", "通灵·疾风"),
    "源博雅": ("破魔矢", "秘术·豹眼", "秘术·影分身"),
    "八百比丘尼": ("星之光", "占卜之印", "星之咒"),
    "源赖光": ("天剑", "鬼神之策", "天下布武"),
    "藤原道长": ("训诫之音", "破阵奏曲", "神鸟惊弦"),
}

PASSIVES = {"晴明": ("雷帝召来",), "神乐": ("召唤·伞","天狐神火"),
            "源赖光": ("剑之垒","鬼胄","无畏")}
SOURCES = {
    "藤原道长": "https://yys.huijiwiki.com/wiki/技能检索",
    "八百比丘尼": "https://news.17173.com/content/02112026/111353526.shtml",
    "源博雅": "https://news.17173.com/z/yys/content/05232025/103655228.shtml",
}


def equipped_panel(name):
    fast=name in ("藤原道长","源赖光")
    return Panel(20826 if name=="源赖光" else 27140,6382,806 if fast else 1051,
                 142 if fast else 128,.20 if name in ("源博雅","源赖光") else 0.,1.5)


def notes(amount):
    return dict(type="counter",name="律音",amount=amount,minimum=0,maximum=6)


@lru_cache(maxsize=6)
def kit(owner):
    if owner in registry.names:
        return tuple(compile_skill(s) for s in registry.skills_of(owner,skill_level="max"))

    def skill(slot,scope,*effects,**kw):
        return compile_skill(dict(name=PRESETS[owner][slot-1],slot=slot,kind="basic" if slot==1 else "active",
                                  scope=scope,cost=0,effects=effects,triggers=(),source=SOURCES[owner],
                                  max_level=True,**kw))

    basic=skill(1,"enemy",dict(type="basic",multipliers=[1.4 if owner=="源博雅" else 1.25]))
    if owner=="藤原道长":
        pre=dict(phase="pre_turn",who="self",effects=[notes(1)])
        rhythm=compile_skill(dict(name="诸律精通",slot=4,kind="passive",scope="self",cost=0,
                                  effects=(),triggers=[pre],source=SOURCES[owner]))
        return (basic,skill(2,"enemy",notes(1),
                            dict(type="damage",multipliers=[.8,.8,2.4]),dict(type="push",fraction=.30)),
                skill(3,"enemy",notes(-3),dict(type="push",fraction=.50),
                      dict(type="status",status=dict(name="缴械",kind="control",turns=1,seals_soul=True)),
                      dict(type="status",status=dict(name="神鸟惊弦",kind="debuff",turns=2,
                                                     attack_factor=.5,defense_factor=.5))),
                rhythm)
    if owner=="八百比丘尼":
        # Only the resurrection branch is unlocked in this preset. Revival timing is approximated.
        return (basic,skill(2,"ally",dict(type="status",status=dict(name="占卜之印·复活",kind="buff",turns=1)),
                            cooldown=1,exclude_selected_kinds=["summon"]),
                skill(3,"all_enemies",dict(type="seal",name="星之咒",turns=2,passives=True,base_chance=.45),
                      selection_scope="enemy",cooldown=1))
    if owner=="源博雅":
        return (basic,skill(2,"all_allies",dict(type="status",status=dict(name="秘术·豹眼",kind="buff",turns=2)),
                            dict(type="pull",fraction=.15)),
                skill(3,"self",dict(type="status",status=dict(name="秘术·影分身",kind="buff",turns=2,speed_delta=30)),
                      dict(type="pull",fraction=.70)))
    raise ValueError("未配置的阴阳师")


def commander_unit(owner, side, key, equipped=None):
    active=PRESETS[owner] if equipped is None else equipped
    passive=PASSIVES.get(owner,("诸律精通",))
    selected=tuple(s for s in kit(owner) if (s.name in passive if s.kind=="passive" else s.name in active))
    return Unit(key,side,**asdict(equipped_panel(owner)),species=owner,
                unit_kind="hero" if owner in ("藤原道长","源赖光") else "onmyoji",skills=selected)


def live_paths(owner, row, manual):
    """A verified menu can renumber buttons. Do not fill in any missing or disabled button."""
    if row.get("command_count"):
        return row["skill_paths"],row["command_count"]
    names={n:str(i) for i,n in enumerate(PRESETS[owner],1)}
    for name,path in {**row.get("skill_paths",{}),**manual}.items():
        path=str(path)
        if path not in ("1","2","3","4") or not any(s.name==name and s.castable for s in kit(owner)):
            continue
        names={n:v for n,v in names.items() if v!=path}
        names[name]=path
    return names,max(map(int,names.values()))
