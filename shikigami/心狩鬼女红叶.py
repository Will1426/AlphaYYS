"""心狩鬼女红叶。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "心狩鬼女红叶"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/388.json"
UNIQUE_EFFECTS = {"经霜": "经霜", "枫起之舞": "枫起之舞"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (11278, 3136, 370, 114, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("乌翎", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("叶刃", 1, "basic", "enemy", 0, [dict(type="classic_action")]),
    skill("经霜", 2, "passive", "self", 0, [], mechanic="classic_passive"),
    skill(
        "枫起之舞",
        3,
        "active",
        "self",
        3,
        [dict(type="classic_action")],
        note="待核验: 多来源叶烬、红蚀与间接伤害的结算顺序。",
    ),
]

MAX_LEVEL = {
    "乌翎": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "叶刃": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "经霜": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "枫起之舞": dict(ref="2026-11-03 技能正文及最高强化条目"),
}
