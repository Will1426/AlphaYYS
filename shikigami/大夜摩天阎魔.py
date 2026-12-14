"""大夜摩天阎魔。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "大夜摩天阎魔"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/385.json"
UNIQUE_EFFECTS = {"轮回之簿": "轮回之簿"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (12805, 2144, 476, 123, 0.03, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("亡者裁决", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("轮回之簿", 2, "passive", "self", 0, [], mechanic="classic_passive"),
    skill(
        "安魂鬼域",
        3,
        "active",
        "enemy",
        3,
        [
            dict(type="damage", multipliers=[2.32]),
            dict(
                type="status",
                status=dict(name="变形", kind="control", turns=1, blocks_action=True, dispellable=False),
                base_chance=0.70,
            ),
            dict(type="classic_action"),
        ],
        note="待核验: 同帧阵亡与簿耗尽合并、冷却与特殊无冷却技的互动。",
    ),
]

MAX_LEVEL = {
    "亡者裁决": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "轮回之簿": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "安魂鬼域": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[2.56])}),
}
