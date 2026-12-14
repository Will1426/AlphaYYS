"""歌留多。国服技能依据 2026-11-25，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "歌留多"
SOURCE = "https://www.gaoshouyou.com/zhuanqu/1002359.html"
PUBLIC_PANEL = (9683, 3296, 406, 118, 0.11, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("青短", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1], "indirect": True},
    ]),
    skill("猪鹿蝶", 2, "passive", "self", 0, [
    ], mechanic="classic_passive"),
    skill("五光斩", 3, "active", "all_enemies", 3, [
        {"type": "classic_action"},
        {"type": "damage", "multipliers": [2.9], "indirect": True, "splash": True, "splash_multiplier": 1.95},
    ], selection_scope="enemy", note="待核验: 花忆与雨四光的跨回合连锁"),
]

MAX_LEVEL = {
    "青短": dict(ref="2026-11-25 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "猪鹿蝶": dict(ref="2026-11-25 正文及强化条目"),
    "五光斩": dict(ref="2026-11-25 正文及强化条目", effects={1: {"multipliers": [3.5]}}),
}
