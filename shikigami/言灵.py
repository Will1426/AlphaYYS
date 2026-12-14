"""言灵。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "言灵"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/399.json"
UNIQUE_EFFECTS = {"语罪": "语罪"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (11734, 3123, 472, 109, 0.08, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("言动", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("语罪", 2, "passive", "self", 0, [], mechanic="classic_passive"),
    skill(
        "真言奥秘",
        3,
        "active",
        "all_enemies",
        3,
        [dict(type="damage", multipliers=[2.1]), dict(type="classic_action")],
        note="待核验: 义火与愿力、灵元同手代付顺序。",
    ),
]

MAX_LEVEL = {
    "言动": dict(
        ref="2026-11-03 技能正文及最高强化条目",
        effects={
            0: dict(
                multipliers=[1.25],
                on_hit_status=dict(name="沉默", kind="control", turns=1, silences=True),
                on_hit_chance=0.20,
            )
        },
    ),
    "语罪": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "真言奥秘": dict(ref="2026-11-03 技能正文及最高强化条目"),
}
