"""刻世命的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "刻世命"
UNIQUE_EFFECTS = {"心界": "心锁"}
SOURCE = "https://yys.huijiwiki.com/wiki/刻世命"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "刻界牌", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "心界", 2, "active", "enemy", 3,
        [dict(type="seal", name="心锁", turns=1, dispellable=False, unique_side=True,
              release_if_last=True, except_species="刻世命", mode="duel")],
        triggers=[
            dict(
                phase="after_magic",
                who="self",
                effects=[
                    dict(
                        type="shield",
                        name="心界",
                        basis="caster_max_hp",
                        ratio=0.12,
                        turns=2,
                        recipient="self",
                    ),
                ],
            ),
        ],
        exclude_selected_kinds=["summon", "monster"],
        note="待核验: 对怪物施加时的致命伤害替换，不计入斗技席位。",
    ),
    skill(
        "无界拓印", 3, "active", "all_enemies", 3,
        [dict(type="damage", basis="caster_max_hp", multipliers=[.06]*3, cap_attack=8, mode="duel")],
        note="待核验: 怪物分支不进入斗技模拟。",
    ),
]

MAX_LEVEL = {
    "刻界牌": dict(ref="灰机 Lv.5 普攻", effects={0:dict(multipliers=[1.25])}),
    "心界": dict(ref="灰机 Lv.3 持续两回合，护盾取正文",effects={0:dict(turns=2)},
               note="2026-12-04 修正、12-09 上线。待核验: 多个首次致命保护同帧的次序。"),
    "无界拓印": dict(ref="无界拓印 Lv.5 · 模拟假设，待实战核验", effects={0:dict(multipliers=[.08]*3)},
                       append=[dict(type="heal", basis="caster_max_hp", ratio=.12, recipient="self", mode="duel")]),
}

