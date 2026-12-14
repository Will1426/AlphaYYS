"""蝉冰雪女。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "蝉冰雪女"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/362.json"
UNIQUE_EFFECTS = {"息吹": "息吹"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (10025, 2680, 494, 109, 0.08, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("玉响", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("息吹", 2, "basic", "ally", 0, [dict(type="classic_action")]),
    skill("春告", 2, "passive", "self", 0, [], mechanic="classic_passive"),
    skill(
        "永冬",
        3,
        "active",
        "enemy",
        3,
        [dict(type="damage", multipliers=[4.5], basis="caster_defense"), dict(type="classic_action")],
        note="待核验: 特殊不可占位尸体与复活、冰花群伤遇到多个替死效果的先后。",
    ),
]

MAX_LEVEL = {
    "玉响": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "息吹": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "春告": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "永冬": dict(ref="2026-11-03 技能正文及最高强化条目"),
}
