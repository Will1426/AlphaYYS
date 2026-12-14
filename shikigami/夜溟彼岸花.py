"""夜溟彼岸花的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "夜溟彼岸花"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"赤色凋零":"赤色凋零"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/358.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "落溟", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "赤色凋零", 2, "active", "self", 0,
        [dict(type="classic_action")],
        note="待核验: 多来源溟种与跨心界收种。",
    ),
    skill(
        "殛尽黄泉", 3, "active", "all_enemies", 3,
        [
            dict(type="damage", multipliers=[1]),
            dict(type="status", status=dict(name="殛尽黄泉", kind="debuff", turns=1, attack_factor=0.85)),
        ],
    ),
]


MAX_LEVEL = {
    "赤色凋零": dict(ref="赤色凋零 最高等级 · 模拟假设，待实战核验"),
    "落溟": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "殛尽黄泉": dict(ref="殛尽黄泉 Lv.5 · 模拟假设，待实战核验", effects={
        0:dict(multipliers=[1.4]),
        1:dict(status=dict(name="殛尽黄泉", kind="debuff", turns=1, attack_factor=.70))},
        append=[dict(type="status", recipient="self",
                     status=dict(name="殛尽黄泉·加速", kind="buff", turns=1,
                                 dispellable=False, speed_delta=50))]),
}

