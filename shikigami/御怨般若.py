"""御怨般若。国服技能依据 2026-12-09，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "御怨般若"
SOURCE = "https://www.gaoshouyou.com/zhuanqu/1006207.html"
PUBLIC_PANEL = (13785, 1876, 481, 115, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("恨返", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("积重难返", 2, "active", "field", 3, [
        {"type": "classic_action"},
    ]),
    skill("予愿必还", 3, "active", "all_enemies", 3, [
        {"type": "damage", "multipliers": [0.05, 0.05, 0.05], "basis": "caster_max_hp", "cap_attack": 2, "recipient": "selected"},
        {"type": "damage", "multipliers": [0.05], "basis": "caster_max_hp", "cap_attack": 2},
        {"type": "classic_action"},
    ], selection_scope="enemy", note="待核验: 全体同时开局触发和手动祛除鬼面的特殊次序"),
]

MAX_LEVEL = {
    "恨返": dict(ref="2026-12-09 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "积重难返": dict(ref="2026-12-09 正文及强化条目", cost=0),
    "予愿必还": dict(ref="2026-12-09 正文及强化条目", effects={0: {"multipliers": [0.07, 0.07, 0.07]}, 1: {"multipliers": [0.07]}}),
}
