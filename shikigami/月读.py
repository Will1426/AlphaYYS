"""月读。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "月读"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/394.json"
PUBLIC_PANEL = (15391, 3401, 388, 118, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("空亡", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("虚诞月落", 2, "active", "field", 2, [
        {"type": "classic_action"},
    ]),
    skill("月烬天极", 3, "active", "all_enemies", 3, [
        {"type": "damage", "multipliers": [0.44, 0.44, 0.44, 0.44]},
        {"type": "classic_action"},
    ], selection_scope="enemy", note="待核验: 虚假之月独立跑条、非伤害控制的转移"),
]

MAX_LEVEL = {
    "空亡": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "虚诞月落": dict(ref="2026-11-03 正文及强化条目"),
    "月烬天极": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [0.56, 0.56, 0.56, 0.56]}}),
}
