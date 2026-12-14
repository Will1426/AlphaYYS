"""天照。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "天照"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/556.json"
UNIQUE_EFFECTS = {"无灭": "无灭"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (11962, 3886, 595, 119, 0.12, 1.6)
skill = kit(SOURCE)

SKILLS = [
    skill("神光", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("无灭", 2, "passive", "self", 0, [], mechanic="classic_passive"),
    skill(
        "神圣裁决",
        3,
        "active",
        "all_enemies",
        3,
        [
            dict(type="damage", multipliers=[0.72] * 3),
            dict(type="damage", multipliers=[0.72] * 3, recipient="selected"),
        ],
        selection_scope="enemy",
        note="待核验: 无灭复制间伤、固定伤害及特殊变倍率招式的精确类型。",
    ),
]

MAX_LEVEL = {
    "神光": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "无灭": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "神圣裁决": dict(
        ref="2026-11-03 技能正文及最高强化条目",
        effects={0: dict(multipliers=[1.0] * 3), 1: dict(multipliers=[1.0] * 3)},
    ),
}
