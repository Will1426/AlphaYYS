"""毗沙门天。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "毗沙门天"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/603.json"
PUBLIC_PANEL = (11392, 3591, 423, 115, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("震拳", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("戒·定·慧", 2, "active", "field", 1, [
        {"type": "classic_action"},
    ]),
    skill("撼天伏魔棍", 3, "active", "enemy", 3, [
        {"type": "classic_action"},
    ], note="待核验: 心鼓与多重分担同时触发的顺序"),
]

MAX_LEVEL = {
    "震拳": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.2]}}),
    "戒·定·慧": dict(ref="2026-11-03 正文及强化条目"),
    "撼天伏魔棍": dict(ref="2026-11-03 正文及强化条目"),
}
