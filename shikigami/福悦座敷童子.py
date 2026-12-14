"""福悦座敷童子。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "福悦座敷童子"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/565.json"
PUBLIC_PANEL = (12531, 2224, 472, 126, 0.08, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("达摩出击", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("福运积存", 2, "passive", "self", 0, [
    ], mechanic="classic_passive"),
    skill("魂火除厄", 3, "active", "all_allies", 0, [
        {"type": "classic_action"},
    ], note="待核验: 不同达摩扭蛋的稀有结果分布"),
]

MAX_LEVEL = {
    "达摩出击": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "福运积存": dict(ref="2026-11-03 正文及强化条目"),
    "魂火除厄": dict(ref="2026-11-03 正文及强化条目"),
}
