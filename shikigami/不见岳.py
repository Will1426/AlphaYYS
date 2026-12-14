"""不见岳的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "不见岳"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"古山之神":"古山之神","水宿山行":"水宿山行"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/379.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "重峦", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "古山之神", 2, "passive", "field", 0,
        mechanic="classic_passive",
        note="待核验: 多重驱散与回合外追加普攻的触发顺序。",
    ),
    skill(
        "水宿山行", 3, "active", "field", 3,
        [dict(type="field", name="山行", turns=3)],
        note="待核验: 山行针对特殊暴击伤害加成的处理与结界覆盖。",
    ),
]


MAX_LEVEL = {
    "古山之神": dict(ref="古山之神 最高等级 · 模拟假设，待实战核验"),
    "水宿山行": dict(ref="水宿山行 最高等级 · 模拟假设，待实战核验"),
    "重峦": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
}

