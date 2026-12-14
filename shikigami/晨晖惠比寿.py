"""晨晖惠比寿。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "晨晖惠比寿"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/566.json"
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (12987, 2278, 445, 115, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("礼教", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("洪福降临", 2, "passive", "self", 0, [], mechanic="classic_passive"),
    skill(
        "委以重任",
        3,
        "active",
        "ally",
        2,
        [dict(type="classic_action")],
        exclude_selected_kinds=["summon"],
        note="待核验: 两种同类四件套的先后和复数惠比寿交叉转移。国服 2025-09-03 版本只向友方转移四件套。",
    ),
]

MAX_LEVEL = {
    "礼教": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "洪福降临": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "委以重任": dict(ref="2026-11-03 技能正文及最高强化条目"),
}
