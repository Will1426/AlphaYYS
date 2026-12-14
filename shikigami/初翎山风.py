"""初翎山风。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "初翎山风"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/357.json"
PUBLIC_PANEL = (11392, 3296, 388, 116, 0.12, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("疾", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [0.4, 0.4]},
    ]),
    skill("令", 2, "passive", "self", 0, [
    ], mechanic="classic_passive"),
    skill("岚", 3, "active", "enemy", 3, [
        {"type": "damage", "multipliers": [0.63, 0.63, 0.63, 0.63]},
    ], note="待核验: 迅风指令和额外行动值来源"),
]

MAX_LEVEL = {
    "疾": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [0.5, 0.5]}}),
    "令": dict(ref="2026-11-03 正文及强化条目"),
    "岚": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [0.75, 0.75, 0.75, 0.75]}}),
}
