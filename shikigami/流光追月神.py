"""流光追月神。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "流光追月神"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/395.json"
UNIQUE_EFFECTS = {"绮罗舞": "绮罗舞"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (12873, 2224, 459, 111, 0.05, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("流明", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("绮罗舞", 2, "passive", "self", 0, [], mechanic="classic_passive"),
    skill(
        "飞彩凝辉",
        3,
        "active",
        "all_allies",
        3,
        [dict(type="classic_action")],
        note="待核验: 外部扣火、溢火与集落光同帧触发次序。",
    ),
]

MAX_LEVEL = {
    "流明": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "绮罗舞": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "飞彩凝辉": dict(ref="2026-11-03 技能正文及最高强化条目", cost=2),
}
