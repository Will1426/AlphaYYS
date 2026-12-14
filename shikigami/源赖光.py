"""源赖光的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "源赖光"
UNIT_KIND = "hero"
SOURCE = "https://yys.huijiwiki.com/wiki/技能检索"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "天剑", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "天诛·八华斩", 2, "active", "all_enemies", 0,
        [
            dict(type="damage", multipliers=[0.68, 0.68, 0.68], recipient="selected"),
            dict(type="random_hits", count=5, ratio=1.2, repeat_factor=0.5),
        ],
        selection_scope="enemy",
        note="鬼兵部协战、奥义冷却及重复命中衰减边界。",
    ),
    skill(
        "天下布武", 3, "active", "enemy", 0,
        [
            dict(type="damage", multipliers=[1, 1, 1]),
            dict(type="damage", multipliers=[0.21], basis="target_lost_hp", cap_attack=3.5, true_damage=True),
        ],
        note="低血追击、与其他奥义的装配互斥和冷却。",
    ),
    skill(
        "血之契", 4, "active", "ally", 0,
        [dict(type="armor_bond")], other_only=True, cooldown=3,
    ),
    skill(
        "鬼神之策", 5, "active", "all_enemies", 0,
        [dict(type="status", status=dict(name="鬼神之策·破防", kind="debuff", turns=1, defense_delta=-150)),
         dict(type="sword_mark")], cooldown=1,
    ),
    skill(
        "剑之垒", 6, "passive", "self", 0,
        note="待核验: 反击与其他来源同时完全吸收的一击如何排序。",
    ),
    skill("鬼胄", 8, "passive", "self", 0, note="待核验: 附身重定向叠加屏障时的吸收次序。"),
    skill(
        "无畏", 7, "passive", "self", 0,
        note="待核验: 重复刷新同一减益对剑意层数与持续时间的处理。",
    ),
]


MAX_LEVEL = {
    "无畏": dict(ref="2024-09-04 国服，剑意上限24、速度、暴击和死亡拉条",source="https://m.ali213.net/news/gl2408/1482071.html"),
    "天剑": dict(ref="满级普攻条目", source="https://www.sohu.com/a/805427747_121699124", effects={0: dict(multipliers=[1.25])}),
    "天诛·八华斩": dict(ref="满级追加剑气132%",source="https://www.sohu.com/a/805427747_121699124",effects={0:dict(multipliers=[.76]*3),1:dict(ratio=1.32)}),
    "鬼神之策": dict(ref="2024-09-04 满级降低170防，两回合，两层90%剑伤",
                     effects={0: dict(status=dict(name="鬼神之策·破防",kind="debuff",turns=2,defense_delta=-170))}),
    "血之契": dict(ref="Lv.5 吸收提升至50%初始攻击"),
    "剑之垒": dict(ref="Lv.5 首击150%，每级20%，第三击全体"),
    "鬼胄": dict(ref="无升级，单次30%，自身回合之间上限600%"),
    "天下布武": dict(ref="满级前三刀112%",source="https://www.sohu.com/a/805427747_121699124",
                    effects={0:dict(multipliers=[1.12]*3),1:dict(multipliers=[.25])},note="待核验: 追击与同帧数个回合外反击的精确优先级。"),
}

