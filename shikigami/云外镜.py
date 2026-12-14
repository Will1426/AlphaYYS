"""云外镜。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "云外镜"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/344.json"
PUBLIC_PANEL = (8316, 3028, 498, 109, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("落影", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("斗转", 2, "active", "self", 0, [
        {"type": "classic_action"},
    ], note="待核验: 斗转翻面时玄血的扣除与抵扣顺序。"),
    skill("云岸净空", 3, "active", "all_enemies", 3, [
        {"type": "damage", "multipliers": [1.31]},
        {"type": "damage", "multipliers": [1.31], "recipient": "selected"},
    ], selection_scope="enemy", note="待核验: 阴阳互补、分级镜佑和摄护的完整顺序"),
    skill("苦海浮生", 3, "active", "ally", 3, [
        {"type": "pull", "fraction": 0.2, "recipient": "all_allies"},
        {"type": "classic_action"},
    ]),
]

MAX_LEVEL = {
    "落影": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "斗转": dict(ref="2026-11-03 正文及强化条目"),
    "云岸净空": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.45]}, 1: {"multipliers": [1.45]}}),
    "苦海浮生": dict(ref="2026-11-03 正文及强化条目"),
}
