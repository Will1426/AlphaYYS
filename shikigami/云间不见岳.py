"""云间不见岳。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "云间不见岳"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/586.json"
UNIQUE_EFFECTS = {"炎崖": "炎崖"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (10253, 2412, 595, 109, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("巍峨", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[3.0], basis="caster_defense")]),
    skill(
        "炎崖",
        2,
        "active",
        "field",
        3,
        [dict(type="field", name="御神火界", turns=3), dict(type="classic_action")],
    ),
    skill(
        "归山之路",
        3,
        "active",
        "all_allies",
        2,
        [dict(type="heal", basis="caster_initial_defense", ratio=2.0), dict(type="classic_action")],
        note="待核验: 双方同时开启御神火界及火系追击的叠层次序。",
    ),
]

MAX_LEVEL = {
    "巍峨": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[4.8])}),
    "炎崖": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "归山之路": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(ratio=2.4)}),
}
