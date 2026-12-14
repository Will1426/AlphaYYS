"""缚骨清姬。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "缚骨清姬"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/352.json"
PUBLIC_PANEL = (12041, 3028, 398, 118, 0.03, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("缠心", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [0.7]},
    ]),
    skill("蚀骨", 2, "active", "enemy", 0, [
        {"type": "classic_action"},
    ], exclude_selected_kinds=["summon"]),
    skill("降蛊之瞳", 3, "active", "enemy", 3, [
        {"type": "damage", "multipliers": [0.7, 0.7, 0.7]},
        {"type": "classic_action"},
    ], note="待核验: 蛇灵击破归还后的属性继承与瞳蛊逐层拦截"),
]

MAX_LEVEL = {
    "缠心": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1]}}),
    "蚀骨": dict(ref="2026-11-03 正文及强化条目"),
    "降蛊之瞳": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1, 1, 1]}}),
}
