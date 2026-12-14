"""泷。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "泷"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/561.json"
UNIQUE_EFFECTS = {"涛泷之佑": "涛泷之佑"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (11506, 2171, 520, 118, 0.08, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("湍刃", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill("涛泷之佑", 2, "active", "self", 2, [dict(type="classic_action")]),
    skill(
        "泷之决荡",
        3,
        "active",
        "ally",
        2,
        [dict(type="classic_action")],
        other_only=True,
        exclude_selected_kinds=["onmyoji", "hero", "summon", "monster"],
        note="待核验: 护航遇到代付、协战及多个回合外行动的触发次序。",
    ),
]

MAX_LEVEL = {
    "湍刃": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "涛泷之佑": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "泷之决荡": dict(ref="2026-11-03 技能正文及最高强化条目"),
}
