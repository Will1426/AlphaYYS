"""思金神。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "思金神"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/601.json"
UNIQUE_EFFECTS = {"警醒": "警醒"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (14696, 2144, 534, 110, 0.08, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("焰途", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("警醒", 2, "passive", "self", 0, [], mechanic="classic_passive"),
    skill(
        "智火长明",
        3,
        "basic",
        "ally",
        0,
        [dict(type="classic_action")],
        note="待核验: 回合外多次妖术与固定伤害同帧记账。2026-12-09 国服修复警醒叠层。",
    ),
]

MAX_LEVEL = {
    "焰途": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.2])}),
    "警醒": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "智火长明": dict(ref="2026-11-03 技能正文及最高强化条目"),
}
