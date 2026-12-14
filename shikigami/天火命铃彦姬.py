"""天火命铃彦姬。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "天火命铃彦姬"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/602.json"
PUBLIC_PANEL = (11506, 3511, 432, 114, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("铃刀", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("焚心照夜", 2, "active", "ally", 0, [
        {"type": "classic_action"},
    ]),
    skill("与我燎原", 3, "active", "all_enemies", 2, [
        {"type": "classic_action"},
        {"type": "pull", "fraction": 0.2, "recipient": "selected"},
        {"type": "damage", "multipliers": [0.35, 0.35, 0.35]},
    ], selection_scope="ally", note="待核验: 替换时庇护与驱散不可解状态的优先次序"),
    skill("天火破妄", 3, "active", "all_enemies", 3, [
        {"type": "damage", "multipliers": [0.4, 0.4, 0.4, 1.8]},
    ]),
]

MAX_LEVEL = {
    "铃刀": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "焚心照夜": dict(ref="2026-11-03 正文及强化条目"),
    "与我燎原": dict(ref="2026-11-03 正文及强化条目", effects={2: {"multipliers": [0.5, 0.5, 0.5], "ignore_target_souls": True}}),
    "天火破妄": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [0.5, 0.5, 0.5, 2.4], "ignore_target_souls": True}}),
}
