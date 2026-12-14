"""百羽凤凰火。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "百羽凤凰火"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/607.json"
PUBLIC_PANEL = (10253, 2680, 353, 112, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("唤羽", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("未熄羽", 2, "active", "self", 0, [
        {"type": "classic_action"},
    ]),
    skill("百羽衔火", 3, "active", "all_enemies", 2, [
        {"type": "damage", "multipliers": [1.6], "recipient": "selected"},
        {"type": "damage", "multipliers": [0.5, 0.5]},
        {"type": "classic_action"},
    ], selection_scope="enemy", note="待核验: 余烬复苏的精确生命值（当前保留存活下限）、羽茧与淬火连锁上限"),
]

MAX_LEVEL = {
    "唤羽": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "未熄羽": dict(ref="2026-11-03 正文及强化条目"),
    "百羽衔火": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.6], "ignore_target_souls": True}, 1: {"multipliers": [0.8, 0.8], "ignore_target_souls": True}}),
}
