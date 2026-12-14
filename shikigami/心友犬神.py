"""心友犬神的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "心友犬神"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"残心·雀守":"残心·雀守","浪客归刀":"浪客归刀"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/574.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "天心斩", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "残心·雀守", 2, "passive", "enemy", 0,
        mechanic="classic_passive",
        note="待核验: 协战击杀与雀之印满层同时发生时的排队顺序。",
    ),
    skill(
        "浪客归刀", 3, "active", "all_allies", 3,
        [
            dict(type="shield", basis="caster_attack", ratio=1.2, recipient="self_and_lowest_shikigami"),
            dict(type="stance", name="会心守势", turns=2),
        ],
        note="会心守势下的反击、阴阳师防御继承与高级联动。",
    ),
]


MAX_LEVEL = {
    "残心·雀守": dict(ref="残心·雀守 最高等级 · 模拟假设，待实战核验"),
    "天心斩": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
}

