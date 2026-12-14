"""稻荷神御馔津的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "稻荷神御馔津"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"狐狩·日曜界":"狐狩·日曜界"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/326.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "狐铃", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[0.8])],
        note="随机一种减益与其基础概率。",
    ),
    skill(
        "狐狩·日曜界", 2, "active", "field", 3,
        [dict(type="field", name="日曜界", turns=1)],
        note="日曜增速、抵抗、另一友方拉条及双结界互斥。",
    ),
    skill(
        "狐狩·月影界", 3, "active", "field", 3,
        [dict(type="field", name="月影界", turns=1)],
        note="月影攻防增益、敌方回合末反击及双结界互斥。",
    ),
]


MAX_LEVEL = {
    "狐铃": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[0.95])}),
}

