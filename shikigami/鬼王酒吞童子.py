"""鬼王酒吞童子的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "鬼王酒吞童子"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"红莲":"大妖之力"}
SOURCE = "https://yys.huijiwiki.com/wiki/鬼王酒吞童子"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "焚天", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
        forbidden_stance="鬼王姿态",
    ),
    skill(
        "红莲", 2, "passive", "self", 0,
        note="待核验: 与其他来源减伤同帧的加算顺序及放逐豁免。",
        triggers=[
            dict(
                phase="battle_start",
                who="self",
                effects=[
                    dict(type="aura", stat="control_immunity", who="self", value=0),
                    dict(type="aura", stat="healing", who="self", value=0.5),
                    dict(type="aura", stat="damage", who="all_allies", value=1, per_missing_hp=1),
                ],
            ),
        ],
    ),
    skill(
        "天火怒焱", 3, "active", "all_enemies", 3,
        [
            dict(type="push", fraction=0.3),
            dict(type="dispel_buff", count=1),
            dict(type="stance", name="鬼王姿态", turns=2),
        ],
        selection_scope="self",
        forbidden_stance="鬼王姿态",
        note="待核验: 姿态结束时多个回合后伤害源的顺序。",
    ),
    skill(
        "烈焰焚天", 1, "basic", "all_enemies", 0,
        [dict(type="basic", multipliers=[1.96], recipient="selected"), dict(type="damage_share", fraction=0.2)],
        selection_scope="enemy",
        requires_stance="鬼王姿态",
        note="待核验: 多种替代承伤同时出现时溅射基数。",
    ),
]


MAX_LEVEL = {
    "烈焰焚天": dict(ref="2019-11-08 国服实测及现行满级词条，主击245%，实际损血溅射40%",
                  source="https://yys.huijiwiki.com/wiki/鬼王酒吞童子",
                  effects={0:dict(multipliers=[2.45]),1:dict(fraction=.40)}),
    "焚天": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "天火怒焱": dict(ref="Lv.2 驱散数量及 Lv.4 推条", effects={0:dict(fraction=.4),1:dict(count=2)}),
    "红莲": dict(ref="Lv.4 自身受治疗降低至30%", triggers=[dict(phase="battle_start",who="self",
                 effects=[SKILLS[1]["triggers"][0]["effects"][0],dict(type="aura",stat="healing",who="self",value=.7),
                          SKILLS[1]["triggers"][0]["effects"][2]])]),
}

