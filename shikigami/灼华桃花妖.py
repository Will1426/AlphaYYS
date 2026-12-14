"""灼华桃花妖。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "灼华桃花妖"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/598.json"
PUBLIC_PANEL = (12531, 2144, 485, 110, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("回春舞", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("携芳意", 2, "active", "ally", 2, [
        {"type": "heal", "basis": "caster_max_hp", "ratio": 0.15},
        {"type": "classic_action"},
    ]),
    # 国服 2026-02-11 平衡调整 https://www.gaoshouyou.com/zhuanqu/938617.html
    skill("醒时花", 3, "active", "ally", 3, [
        {"type": "classic_action"},
    ], cooldown=1, note="待核验: 盛放与自动复活多个同时阵亡单位时的选择，自动复活是否与主动共用冷却。"),
]

MAX_LEVEL = {
    "回春舞": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "携芳意": dict(ref="2026-11-03 正文及强化条目"),
    "醒时花": dict(ref="2026-11-03 正文及强化条目"),
}
