"""白藏主。国服资料与强化等级取自 2026-11-03 灰机角色快照。"""

from shikigami._kit import kit

UNIT_NAME = "白藏主"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/316.json"
UNIQUE_EFFECTS = {"守护誓约": "守护誓约"}
# 觉醒满级的生命、攻击、防御、速度、暴击、暴击伤害，见 SOURCE 的式神面板。
PUBLIC_PANEL = (14240, 1822, 472, 111, 0.05, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill(
        "炎影",
        1,
        "basic",
        "enemy",
        0,
        [
            dict(
                type="basic",
                multipliers=[1.0],
                on_hit_status=dict(name="残炎", kind="debuff", turns=1, attack_factor=0.90),
                on_hit_chance=1.0,
            )
        ],
    ),
    skill("守护誓约", 2, "passive", "self", 0, [], mechanic="classic_passive"),
    skill(
        "梦山狐影",
        3,
        "active",
        "field",
        3,
        [dict(type="field", name="狐影结界", turns=1)],
        note="待核验: 分担与薙魂、多个残影同段破裂的优先级。",
    ),
]

MAX_LEVEL = {
    "炎影": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(multipliers=[1.25])}),
    "守护誓约": dict(ref="2026-11-03 技能正文及最高强化条目"),
    "梦山狐影": dict(ref="2026-11-03 技能正文及最高强化条目", effects={0: dict(turns=2)}),
}
