"""龙吟铃鹿御前。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "龙吟铃鹿御前"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/568.json"
PUBLIC_PANEL = (13556, 3270, 481, 117, 0.1, 1.8)
skill = kit(SOURCE)

SKILLS = [
    skill("麓魂·破刃", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("麓魂·共赴", 2, "passive", "self", 0, [
    ], mechanic="classic_passive"),
    skill("麓魂·远征", 3, "active", "all_enemies", 3, [
        {"type": "damage", "multipliers": [0.6, 0.6, 0.6]},
    ], note="待核验: 麓魂跨式神额外协同与多个护盾时的顺序"),
]

MAX_LEVEL = {
    "麓魂·破刃": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.2]}}),
    "麓魂·共赴": dict(ref="2026-11-03 正文及强化条目"),
    "麓魂·远征": dict(ref="2026-11-03 正文及强化条目", cost=2, effects={0: {"multipliers": [0.8, 0.8, 0.8]}}),
}
