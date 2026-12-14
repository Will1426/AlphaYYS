"""封阳君的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "封阳君"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"龙韬豹略":"龙韬豹略"}
SOURCE = "https://yys.huijiwiki.com/wiki/封阳君"
skill = kit(SOURCE)
DEEP_FREEZE = dict(name="深度冰冻", kind="control", turns=1, dispellable=False,
                   blocks_action=True, speed_delta=-20)

SKILLS = [
    skill(
        "封阳刀法", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1]), dict(type="stance", name="霁雪", taken_factor=0.5)],
        requires_stance="neutral",
    ),
    skill(
        "龙韬豹略", 2, "active", "self", 0,
        [dict(type="stance", name="neutral"), dict(type="pull", fraction=0.5)],
        triggers=[dict(phase="after_attack", who="self", primary_only=True,
                       effects=[dict(type="status", status=dict(name="通缉", kind="debuff", turns=2,
                                                                mark=True, dispellable=False, taken_factor=1.5))])],
        note="群攻时通缉对未点选席位的覆盖范围需校准。",
    ),
    skill(
        "望月星河", 3, "active", "all_enemies", 1,
        [
            dict(type="damage", multipliers=[0.25, 0.25, 0.25], splash=True, splash_multiplier=0.25),
            dict(type="stance", name="晴空", taken_factor=0.5),
        ],
        selection_scope="enemy",
        requires_stance="neutral",
    ),
    skill(
        "封阳刀法·晴空", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[0.25, 0.35, 1.65])],
        requires_stance="晴空",
    ),
    skill(
        "望月星河·艳阳", 3, "active", "all_enemies", 3,
        [
            dict(
                type="damage",
                multipliers=[0.25, 0.35, 1.25],
                splash=True,
                splash_multiplier=[0.25, 0.35, 1.25],
            ),
        ],
        requires_stance="晴空",
        selection_scope="enemy",
    ),
    skill(
        "封阳刀法·寒雪", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[0.5, 0.5], on_hit_status=DEEP_FREEZE, on_hit_chance=.30)],
        requires_stance="霁雪",
    ),
    skill(
        "望月星河·雪影", 3, "active", "all_enemies", 3,
        [dict(type="damage", multipliers=[0.4, 0.4, 0.4], splash=True, splash_multiplier=0.4,
              on_hit_status=dict(name="冰冻", kind="control", turns=1, blocks_action=True), on_hit_chance=.12)],
        requires_stance="霁雪",
        selection_scope="enemy",
    ),
]


MAX_LEVEL = {
    "封阳刀法": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "龙韬豹略": dict(ref="Lv.4 重置流派", effects={1: dict(fraction=.75)}, note="待核验: 多个单位被同时击退时的反击顺序。"),
    "望月星河": dict(ref="正文三段及 Lv.5 减少一点鬼火", cost=0),
    "望月星河·艳阳": dict(ref="变体说明及 Lv.3、Lv.5", cost=2,
                       effects={0: dict(multipliers=[.25,.35,1.8], splash_multiplier=[.25,.35,1.8])}),
    "封阳刀法·寒雪": dict(ref="2024-10-09 正式服；灰机寒雪变体与深度冰冻词条"),
    "封阳刀法·晴空": dict(ref="灰机晴空变体独立三段倍率"),
    "望月星河·雪影": dict(ref="变体正文及 Lv.2、Lv.5", cost=2,
                        effects={0: dict(on_hit_status=DEEP_FREEZE)},
                        note="待核验: 多来源冰冻同帧移除的计次顺序。"),
}

