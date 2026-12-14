"""寻香行的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "寻香行"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"缚梦明香":"缚梦明香"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/391.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "御香引", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "缚梦明香", 2, "active", "field", 3,
        [dict(type="field", name="明香境", turns=3)],
        note="心香、缚魂香、双方防御差增伤。",
    ),
    skill(
        "菩提愿", 3, "active", "all_enemies", 3,
        [dict(type="damage", multipliers=[.80], indirect=True, mode="duel")],
        note="待核验: 明香境中香印、怪物附香与替身同帧。仅开放斗技。",
    ),
]


MAX_LEVEL = {
    "菩提愿": dict(ref="菩提愿 Lv.5 · 模拟假设，待实战核验", effects={0:dict(multipliers=[1.])}),
    "缚梦明香": dict(ref="缚梦明香 Lv.5 · 模拟假设，待实战核验", cost=2,
                   triggers=[dict(phase="battle_start", who="self",
                                  effects=[dict(type="field", name="明香境", turns=3)])]),
    "御香引": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
}

