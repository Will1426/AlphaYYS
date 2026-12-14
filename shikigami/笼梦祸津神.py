"""笼梦祸津神。国服技能依据 2026-11-11，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "笼梦祸津神"
SOURCE = "https://yys.huijiwiki.com/wiki/笼梦祸津神"
PUBLIC_PANEL = (14811, 2760, 472, 114, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("祸兆", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("祸茧结成", 2, "active", "ally", 3, [
        {"type": "classic_action"},
    ], selection_scope="ally", other_only=True),
    skill("祸身示现", 3, "active", "all_enemies", 1, [
        {"type": "classic_action"},
    ], note="待核验: 茧化到期后化身继承、妖术反击施法选择与多重救命顺序"),
]

MAX_LEVEL = {
    "祸兆": dict(ref="2026-11-11 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "祸茧结成": dict(ref="2026-11-11 正文及强化条目"),
    "祸身示现": dict(ref="2026-11-11 正文及强化条目"),
}
