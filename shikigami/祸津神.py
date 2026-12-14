"""祸津神。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "祸津神"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/570.json"
UNIQUE_EFFECTS = {"祷言": "祷言"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (14126, 2626, 454, 116, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("低语", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("祷言", 2, "active", "ally", 2, [dict(type="classic_action")]),
    skill(
        "祸咒",
        3,
        "active",
        "all_enemies",
        3,
        [
            dict(type="damage", multipliers=[0.14], basis="caster_max_hp", cap_attack=9),
            dict(type="classic_action"),
        ],
        selection_scope="enemy",
        note="待核验: 咒蚀与其他失血支付和多重替死同时发生的先后。",
    ),
]

MAX_LEVEL = {
    "低语": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "祷言": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "祸咒": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[0.20])}),
}
