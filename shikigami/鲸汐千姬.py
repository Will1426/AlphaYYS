"""鲸汐千姬。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "鲸汐千姬"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/562.json"
UNIQUE_EFFECTS = {"鲛人歌": "鲛人歌", "鲸息洄梦": "鲸息洄梦"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (12417, 3109, 388, 114, 0.1, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("汐念", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.0])]),
    skill(
        "鲛人歌",
        2,
        "active",
        "ally",
        2,
        [dict(type="classic_action")],
        other_only=True,
        exclude_selected_kinds=["summon"],
    ),
    skill(
        "鲸息洄梦",
        3,
        "active",
        "field",
        2,
        [dict(type="classic_action")],
        note="待核验: 双鲸独立跑条的速度面板与极昼鲸部分伤害储存次序。",
    ),
]

MAX_LEVEL = {
    "汐念": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "鲛人歌": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "鲸息洄梦": dict(ref="2026-11-03 技能正文及最高强化条目"),
}
