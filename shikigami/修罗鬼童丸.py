"""修罗鬼童丸。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "修罗鬼童丸"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/396.json"
PUBLIC_PANEL = (11506, 3028, 401, 114, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("蚀骸", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [0.5, 0.5]},
    ]),
    skill("骨锁拥魂", 2, "active", "enemy", 2, [
        {"type": "classic_action"},
    ], cooldown=1),
    skill("迷迹鬼城", 3, "active", "enemy", 3, [
        {"type": "classic_action"},
    ], note="待核验: 失魂目标回合外选人、追猎绝击的跨行动计数"),
]

MAX_LEVEL = {
    "蚀骸": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [0.62, 0.62]}}),
    "骨锁拥魂": dict(ref="2026-11-03 正文及强化条目"),
    "迷迹鬼城": dict(ref="2026-11-03 正文及强化条目"),
}
