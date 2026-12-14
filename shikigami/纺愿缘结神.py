"""纺愿缘结神的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "纺愿缘结神"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"与世结缘":"与世结缘","守缘刃":"守缘刃"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/554.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "纺缘", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "守缘刃", 2, "active", "ally", 1,
        [dict(type="classic_action")], other_only=True,
        note="待核验: 跨心界解缘与无视行动条免疫的例外。",
    ),
    skill(
        "与世结缘", 3, "active", "ally", 2,
        [dict(type="classic_action")],
        note="待核验: 多来源尘缘与特殊额外回合的插队优先级。",
    ),
]


MAX_LEVEL = {
    "守缘刃": dict(ref="守缘刃 最高等级 · 模拟假设，待实战核验"),
    "与世结缘": dict(ref="与世结缘 最高等级 · 模拟假设，待实战核验"),
    "纺缘": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
}

