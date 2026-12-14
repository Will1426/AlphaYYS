"""瑶音紧那罗。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "瑶音紧那罗"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/579.json"
PUBLIC_PANEL = (11164, 3296, 415, 115, 0.15, 1.6)
skill = kit(SOURCE)

SKILLS = [
    skill("浴音而生", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("与世同奏", 2, "passive", "self", 0, [
    ], mechanic="classic_passive"),
    skill("世间之曲", 3, "active", "enemy", 3, [
        {"type": "damage", "multipliers": [0.7, 0.7, 0.7, 0.7, 0.7, 0.7]},
    ], note="待核验: 玄象谱面随机选择、跨回合连击叠层"),
]

MAX_LEVEL = {
    "浴音而生": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "与世同奏": dict(ref="2026-11-03 正文及强化条目"),
    "世间之曲": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1, 1, 1, 1, 1, 1]}}),
}
