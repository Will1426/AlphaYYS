"""梦山白藏主。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "梦山白藏主"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/595.json"
UNIQUE_EFFECTS = {"白狐咒": "白狐咒", "斩梦刀": "斩梦刀"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (15151, 1340, 516, 111, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("驭我之名", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("白狐咒", 2, "active", "ally", 1, [dict(type="classic_action")], other_only=True),
    skill(
        "斩梦刀",
        3,
        "active",
        "all_enemies",
        3,
        [
            dict(type="damage", multipliers=[0.2], basis="caster_max_hp", indirect=True, cap_attack=16),
            dict(type="classic_action"),
        ],
    ),
    skill(
        "梦山誓",
        3,
        "active",
        "all_enemies",
        3,
        [
            dict(type="damage", multipliers=[0.14], basis="caster_max_hp", indirect=True, cap_attack=16),
            dict(type="classic_action"),
        ],
        note="待核验: 晴明连续被拉的逐回合次数及符咒与其他同名效果的覆盖顺序。",
    ),
]

MAX_LEVEL = {
    "驭我之名": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "白狐咒": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "斩梦刀": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[0.3])}),
    "梦山誓": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[0.2])}),
}
