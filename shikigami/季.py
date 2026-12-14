"""季。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "季"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/392.json"
PUBLIC_PANEL = (11164, 3564, 437, 118, 0, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("四色堇", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("华落四时生", 2, "active", "field", 2, [
        {"type": "classic_action"},
    ]),
    skill("弥天叶唳", 3, "active", "all_enemies", 3, [
        {"type": "damage", "multipliers": [0.3, 0.3, 0.3]},
        {"type": "classic_action"},
    ], note="待核验: 四季大葬、季灵转移与各季分支"),
]

MAX_LEVEL = {
    "四色堇": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "华落四时生": dict(ref="2026-11-03 正文及强化条目"),
    "弥天叶唳": dict(ref="2026-11-03 正文及强化条目"),
}
