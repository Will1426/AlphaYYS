"""食灵的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "食灵"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"热浪":"热浪"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/369.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "开锅", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "热浪", 2, "passive", "all_allies", 0,
        note="待核验: 多名同暴伤友方的助战目标同值裁决。",
    ),
    skill(
        "梦想料理", 3, "active", "ally", 3,
        [dict(type="status", status=dict(name="用餐", kind="buff", turns=1, taken_factor=0.6))],
        other_only=True,
        note="待核验: 代受伤、免死和伤害转移重叠时的飨食记录。",
    ),
]


MAX_LEVEL = {
    "开锅": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "热浪": dict(ref="Lv.4 回合外伤害增加50%；Lv.5 指向单体时助战"),
    "梦想料理": dict(ref="Lv.2 减少一点鬼火；用餐减伤取正文",cost=2),
}

