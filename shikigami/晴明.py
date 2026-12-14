"""晴明的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "晴明"
UNIT_KIND = "onmyoji"
SOURCE = "https://yys.huijiwiki.com/wiki/技能检索"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "基础术式", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "言灵·星", 2, "active", "all_allies", 0,
        [dict(type="status", status=dict(name="言灵·星", kind="buff", turns=2, damage_factor=1.15))],
    ),
    skill(
        "言灵·守", 3, "active", "field", 0,
        [dict(type="field", name="言灵·守", turns=2, shield_ratio=0.1)],
        cooldown=3,
        note="共用屏障的控制拦截、群攻溢出及特殊穿透。",
    ),
    skill(
        "言灵·缚", 4, "active", "enemy", 0,
        [dict(type="classic_action")], cooldown=2,
        note="待核验: 额外术印与特殊普攻破缚。",
    ),
    skill(
        "言灵·一式", 5, "active", "all_enemies", 0,
        [dict(type="classic_action")],
        note="待核验: 额外术印保留符咒及行动条变化。默认无额外术印。",
    ),
    skill(
        "符咒·生", 6, "active", "all_allies", 0,
        [dict(type="status", exclude_kinds=["onmyoji"],
              status=dict(name="符咒·生", kind="buff", turns=2, taken_factor=.85))],
        note="待核验: 额外术印及跨来源同类减伤覆盖。",
    ),
    skill(
        "符咒·灭", 7, "active", "all_enemies", 0,
        [dict(type="status", base_chance=1.,
              status=dict(name="符咒·灭", kind="debuff", turns=2, taken_factor=1.15))],
        note="待核验: 与缚共享替换组10003时的优先级及额外术印。",
    ),
    skill(
        "雷帝召来", 8, "passive", "self", 0,
        mechanic="dragon",
        note="待核验: 护盾全额吸收时的受击判定，以及未指定的可选术印。",
    ),
]


MAX_LEVEL = {
    "言灵·缚": dict(ref="言灵·缚 最高等级 · 模拟假设，待实战核验"),
    "言灵·守": dict(ref="言灵·守 Lv.5 · 模拟假设，待实战核验", effects={0:dict(shield_ratio=.14)}),
    "雷帝召来": dict(ref="网易晴明等级表、2016-11-11 概率调整及 2023-04-19 眩晕修正",
                    source="https://en.onmyojigame.com/onmyoji/index.html"),
    "基础术式": dict(ref="基础术式 Lv.5 · 模拟假设，待实战核验", effects={0: dict(multipliers=[1.2])},
                     append=[dict(type="status", base_chance=1.,
                                  status=dict(name="符咒·乱",kind="debuff",turns=2,damage_factor=.6))]),
    "言灵·星": dict(ref="言灵·星 Lv.5 · 模拟假设，待实战核验", effects={0:dict(
        status=dict(name="言灵·星",kind="buff",turns=3,damage_factor=1.30))}),
    "符咒·生": dict(ref="符咒·生 Lv.5 · 模拟假设，待实战核验", effects={0:dict(exclude_kinds=[],
        status=dict(name="符咒·生",kind="buff",turns=3,taken_factor=.70))}),
    "符咒·灭": dict(ref="符咒·灭 Lv.5 · 模拟假设，待实战核验", effects={0:dict(
        status=dict(name="符咒·灭",kind="debuff",turns=3,taken_factor=1.30))}),
    "言灵·一式": dict(ref="言灵·一式 最高等级 · 模拟假设，待实战核验"),
}

