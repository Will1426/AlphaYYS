"""骁浪荒川之主。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "骁浪荒川之主"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/334.json"
UNIQUE_EFFECTS = {"川怒": "川怒"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (11278, 3404, 384, 110, 0.2, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("川息", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("川怒", 2, "basic", "self", 0, [dict(type="classic_action")]),
    skill(
        "骁浪海作斩",
        3,
        "active",
        "enemy",
        3,
        [dict(type="damage", multipliers=[2.87])],
        note="待核验: 孤立与其他分担、同名屹立不倒的死亡顺序。",
    ),
]

MAX_LEVEL = {
    "川息": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "川怒": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "骁浪海作斩": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[3.35])}),
}
