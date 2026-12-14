"""因幡辉夜姬的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "因幡辉夜姬"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"愿满夜":"愿满夜"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/372.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "琉璃光", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "愿满夜", 2, "active", "field", 2,
        [dict(type="field", name="愿满夜", turns=1), dict(type="reserve", name="愿力", amount=3, maximum=8)],
        note="待核验: 愿佑效果抵抗的换算。",
    ),
    skill(
        "寂光映月", 3, "active", "all_enemies", 3,
        [dict(type="damage", multipliers=[1.38])],
        note="待核验: 邀战与其他协战来源同时发生的优先级。",
    ),
]


MAX_LEVEL = {
    "琉璃光": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "愿满夜": dict(ref="Lv.4 幻境持续两回合及 Lv.5 先机",effects={0:dict(turns=2)},
                    triggers=[dict(phase="battle_start",who="self",effects=[dict(type="field",name="愿满夜",turns=2),
                                   dict(type="reserve",name="愿力",amount=3,maximum=8)])],
                    note="待核验: 愿佑效果抵抗的换算。"),
    "寂光映月": dict(ref="正文固定伤害；Lv.2–5强化愿力奖励"),
}

