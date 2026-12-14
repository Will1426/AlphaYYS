"""鬼金羊。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "鬼金羊"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/577.json"
PUBLIC_PANEL = (12645, 2010, 507, 118, 0.03, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("金羊奇袭", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("宿影暗渡", 2, "active", "self", 0, [
        {"type": "classic_action"},
    ]),
    skill("鬼宿奇惊·长星", 3, "active", "enemy", 3, [
        {"type": "classic_action"},
    ], note="待核验: 泛鬼火的各类个人储备优先级、谜夜替换"),
]

MAX_LEVEL = {
    "金羊奇袭": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "宿影暗渡": dict(ref="2026-11-03 正文及强化条目"),
    "鬼宿奇惊·长星": dict(ref="2026-11-03 正文及强化条目"),
}
