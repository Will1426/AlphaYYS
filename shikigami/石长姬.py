"""石长姬。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "石长姬"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/608.json"
UNIQUE_EFFECTS = {"磐长纪": "磐长纪"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (12839, 3899, 551, 120, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("叩岩", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[0.33] * 3)]),
    skill("磐长纪", 2, "basic", "enemy", 0, [dict(type="classic_action")], selection_scope="any"),
    skill(
        "永恒回响",
        3,
        "active",
        "all_enemies",
        3,
        [
            dict(type="damage", multipliers=[5.28], splash=True, splash_multiplier=2.18),
            dict(type="classic_action"),
        ],
        selection_scope="enemy",
        note="待核验: 还原与其他角色复杂场外形态、跨单位结界、借出的御魂及同时触发的先机次序。",
    ),
]

MAX_LEVEL = {
    "叩岩": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[0.41] * 3)}),
    "磐长纪": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "永恒回响": dict(
        ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[5.98], splash_multiplier=2.68)}
    ),
}
