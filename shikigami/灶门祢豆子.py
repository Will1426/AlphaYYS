"""灶门祢豆子的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "灶门祢豆子"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/360.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "腿踢", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[0.8])],
        forbidden_stance="鬼化",
        note="对护盾额外伤害及拳打腿踢变体。",
    ),
    skill(
        "血鬼术·爆血", 2, "active", "ally", 1,
        [dict(type="lose_hp", fraction=0.2, recipient="self"), dict(type="pull", fraction=0.5)],
        note="对灶门炭治郎的额外回合。",
    ),
    skill(
        "鬼化", 3, "active", "self", 3,
        [dict(type="stance", name="鬼化", turns=2)],
        forbidden_stance="鬼化",
        note="结束沉睡和敌方回合末追击。",
    ),
]


MAX_LEVEL = {
    "腿踢": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1])}),
    "血鬼术·爆血": dict(ref="Lv.2 献血、Lv.5 减耗",cost=SKILLS[1]["cost"]-1,effects={0:dict(fraction=.1)}),
}

