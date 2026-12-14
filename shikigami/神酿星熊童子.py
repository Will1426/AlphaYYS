"""神酿星熊童子。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "神酿星熊童子"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/578.json"
PUBLIC_PANEL = (13556, 2224, 432, 108, 0.03, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("小醉怡情", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("宾主尽欢", 2, "active", "enemy", 2, [
        {"type": "classic_action"},
    ]),
    skill("饮过三巡", 3, "active", "field", 3, [
        {"type": "field", "name": "神饮之宴", "turns": 2},
    ], note="待核验: 豪胆转移和混乱消失后的二次拉条"),
]

MAX_LEVEL = {
    "小醉怡情": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.2]}}),
    "宾主尽欢": dict(ref="2026-11-03 正文及强化条目"),
    "饮过三巡": dict(ref="2026-11-03 正文及强化条目"),
}
