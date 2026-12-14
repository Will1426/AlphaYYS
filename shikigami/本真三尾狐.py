"""本真三尾狐。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "本真三尾狐"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/559.json"
PUBLIC_PANEL = (9683, 3350, 397, 115, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("摄心", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("灵合", 2, "passive", "self", 0, [
    ], mechanic="classic_passive"),
    skill("狐惑魅影", 3, "active", "all_enemies", 3, [
        {"type": "damage", "multipliers": [1.05], "splash": True, "splash_multiplier": 1.05},
        {"type": "classic_action"},
    ], selection_scope="enemy", note="待核验: 心焰汲魄与灵狐守护余盾回复的同时结算"),
]

MAX_LEVEL = {
    "摄心": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "灵合": dict(ref="2026-11-03 正文及强化条目"),
    "狐惑魅影": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.45], "splash_multiplier": 1.45}}),
}
