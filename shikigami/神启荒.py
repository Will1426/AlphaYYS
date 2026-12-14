"""神启荒的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "神启荒"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"星罗云布":"星罗云布"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/390.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "陨星", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "星罗云布", 2, "active", "field", 2,
        [dict(type="field", name="命运星河")],
        note="预言、普攻减伤、六次星爆后关闭幻境。",
    ),
    skill(
        "星流霆击", 3, "active", "all_enemies", 3,
        [dict(type="damage", multipliers=[1.27])],
        note="按星辰之力增加段数并消耗层数。",
    ),
]


STAR_FIELD = dict(type="field",name="命运星河",uses=6,expiry_pull=.3)
MAX_LEVEL = {
    "陨星": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.15])}),
    "星罗云布": dict(ref="正文星爆72%及自疗8%；Lv.2 增伤25%至75%，Lv.4先机、Lv.5不触发被动",
                    effects={0:dict(uses=6,expiry_pull=.3)},
                    triggers=[dict(phase="battle_start",who="self",effects=[STAR_FIELD]),
                              dict(phase="after_free_action",who="enemy",unique=True,use_field="命运星河",
                                   exclude_actor_kinds=["onmyoji","hero","summon","monster"],growth=.25,growth_cap=.75,
                                   effects=[dict(type="damage",multipliers=[.72],indirect=True,recipient="all_enemies"),
                                            dict(type="heal",ratio=.08,basis="caster_max_hp",recipient="self"),
                                            dict(type="counter",name="星辰之力",minimum=0,maximum=6,amount=1)])],
                    note="待核验: 愿力代付与减耗同时存在时的预言判定。"),
    "星流霆击": dict(ref="Lv.2 首段139%、Lv.3每层追加68%、Lv.5追加无视御魂",
                    effects={0:dict(multipliers=[1.39])},
                    append=[dict(type="damage",multipliers=[.68],repeat_counter="星辰之力",ignore_souls=True)],
                    note=""),
}

