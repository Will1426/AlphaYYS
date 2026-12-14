"""空相面灵气。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "空相面灵气"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/366.json"
UNIQUE_EFFECTS = {"表里之相": "表里之相"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (10481, 3162, 397, 119, 0.05, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("存湮", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0], indirect=True)]),
    skill("表里之相", 2, "basic", "enemy", 0, [dict(type="classic_action")]),
    skill(
        "梦虚空境",
        3,
        "active",
        "all_allies",
        3,
        [dict(type="pull", fraction=0.25), dict(type="classic_action")],
        selection_scope="enemy",
    ),
    skill(
        "轮回一息",
        3,
        "active",
        "enemy",
        3,
        [dict(type="classic_action")],
        note="待核验: 一线目分担、黑光与其他免死同时触发的优先级。",
    ),
]

MAX_LEVEL = {
    "存湮": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "表里之相": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "梦虚空境": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "轮回一息": dict(ref="2026-11-03 技能正文及最高强化条目"),
}
