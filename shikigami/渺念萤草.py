"""渺念萤草。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "渺念萤草"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/555.json"
UNIQUE_EFFECTS = {"渺渺一旅": "渺渺一旅"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (10708, 3136, 397, 114, 0.1, 1.6)
skill = kit(SOURCE)

SKILLS = [
    skill("流光之箭", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("渺渺一旅", 2, "passive", "self", 0, [], mechanic="classic_passive"),
    skill(
        "萤光落世",
        3,
        "active",
        "all_enemies",
        2,
        [
            dict(type="damage", multipliers=[1.62]),
            dict(type="classic_action"),
            dict(type="heal", basis="caster_attack", ratio=0.35, recipient="all_allies"),
        ],
        note="待核验: 同一多段攻击中的种子与间伤记账先后。",
    ),
]

MAX_LEVEL = {
    "流光之箭": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.2])}),
    "渺渺一旅": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "萤光落世": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.83])}),
}
