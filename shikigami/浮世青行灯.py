"""浮世青行灯。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "浮世青行灯"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/348.json"
PUBLIC_PANEL = (11506, 2734, 428, 119, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("浮光", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("茕灯焕夜", 2, "passive", "self", 0, [
    ], mechanic="classic_passive"),
    skill("告死暝灯", 3, "active", "all_enemies", 3, [
        {"type": "damage", "multipliers": [2.11], "splash": True, "splash_multiplier": 1.05},
        {"type": "classic_action"},
    ], selection_scope="enemy", note="待核验: 百火终话与溢出愿力回收"),
]

MAX_LEVEL = {
    "浮光": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.2]}}),
    "茕灯焕夜": dict(ref="2026-11-03 正文及强化条目"),
    "告死暝灯": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [2.31], "splash_multiplier": 1.25}}),
}
