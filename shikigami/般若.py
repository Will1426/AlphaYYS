"""般若的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "般若"
SOURCE = "https://yys.huijiwiki.com/wiki/般若"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "鬼之假面", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
        forbidden_stance="狂暴",
    ),
    skill(
        "嫉恨之心", 2, "passive", "self", 0,
        triggers=[
            dict(
                phase="after_hit",
                who="self",
                effects=[dict(type="seal", name="鬼面", turns=2, base_chance=0.4, passives=True, dispellable=True)],
            ),
        ],
        note="待核验: 专属免封印与伤害后反应的先后。",
    ),
    skill(
        "鬼袭", 3, "active", "all_enemies", 3,
        [dict(type="damage", multipliers=[1.1]), dict(type="stance", name="狂暴", turns=2)],
        cooldown=2,
    ),
    skill(
        "鬼之爪", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[0.9, 0.9])],
        requires_stance="狂暴",
    ),
]

MAX_LEVEL = {
    "鬼之假面":dict(ref="灰机鬼之假面 Lv.5",effects={0:dict(multipliers=[1.2])}),
    "鬼之爪":dict(ref="灰机鬼之假面 Lv.5 鬼之爪每段108%",effects={0:dict(multipliers=[1.08,1.08])}),
    "鬼袭":dict(ref="灰机鬼袭 Lv.5",effects={0:dict(multipliers=[1.3])}),
    "嫉恨之心":dict(ref="灰机技能正文，无法升级"),
}

