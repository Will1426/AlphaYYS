"""入内雀。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "入内雀"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/365.json"
UNIQUE_EFFECTS = {"附身": "附身"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (9114, 2787, 507, 114, 0.09, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill(
        "雀啄",
        1,
        "basic",
        "enemy",
        0,
        [
            dict(type="basic", multipliers=[0.5]),
            dict(type="damage", multipliers=[0.5], basis="caster_defense", true_damage=True),
        ],
    ),
    skill("附身", 2, "basic", "ally", 0, [dict(type="classic_action")], other_only=True),
    skill(
        "腐化",
        3,
        "active",
        "ally",
        3,
        [dict(type="classic_action")],
        note="待核验: 腐血与其他致命替代、协战的结算优先级。",
    ),
]

MAX_LEVEL = {
    "雀啄": dict(ref="2026-11-03 技能正文及最高强化条目", effects={1: dict(multipliers=[0.9])}),
    "附身": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "腐化": dict(ref="2026-11-03 技能正文及最高强化条目"),
}
