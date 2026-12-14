"""镰鼬。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "镰鼬"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/261.json"
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (11620, 2680, 432, 117, 0.05, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("胖揍", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("人多势众", 2, "passive", "self", 0, [], mechanic="classic_passive"),
    skill(
        "兄弟之绊",
        3,
        "active",
        "all_allies",
        3,
        [
            dict(type="status", status=dict(name="二哥呼哨", kind="buff", turns=2, attack_factor=1.15)),
            dict(type="status", status=dict(name="三弟呼哨", kind="buff", turns=2, resist_delta=0.10)),
        ],
        note="待核验: 胖揍三种异常的随机选取权重。",
    ),
]

MAX_LEVEL = {
    "胖揍": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.2])}),
    "人多势众": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "兄弟之绊": dict(
        ref="2026-11-03 技能正文及最高强化条目",
        effects={
            0: dict(status=dict(name="二哥呼哨", kind="buff", turns=2, attack_factor=1.25)),
            1: dict(status=dict(name="三弟呼哨", kind="buff", turns=2, resist_delta=0.20)),
        },
        append=[dict(type="pull", fraction=0.30)],
    ),
}
