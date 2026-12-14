"""彼岸花的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "彼岸花"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"赤团华":"赤团华"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/288.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "死亡之花", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "赤团华", 2, "passive", "field", 0,
        triggers=[
            dict(
                phase="battle_start",
                who="self",
                effects=[
                    dict(
                        type="counter",
                        name="花海",
                        amount=3,
                        minimum=1,
                        maximum=6,
                        hp_caps=[[1, 3], [0.75, 4], [0.5, 5], [0.25, 6]],
                        set=True,
                    ),
                ],
            ),
            dict(
                phase="pre_turn",
                who="enemy",
                effects=[dict(type="damage", multipliers=[0.39], recipient="turn_actor", scale_counter="花海")],
                unique=True,
            ),
            dict(
                phase="pre_turn",
                who="self",
                effects=[
                    dict(
                        type="counter",
                        name="花海",
                        amount=-1,
                        minimum=1,
                        maximum=6,
                        hp_caps=[[1, 3], [0.75, 4], [0.5, 5], [0.25, 6]],
                    ),
                ],
            ),
        ],
        note="",
    ),
    skill(
        "血之花海", 3, "active", "self", 3,
        [
            dict(
                type="counter",
                name="花海",
                amount=2,
                minimum=1,
                maximum=6,
                hp_caps=[[1, 3], [0.75, 4], [0.5, 5], [0.25, 6]],
            ),
            dict(
                type="counter",
                name="花海",
                amount=1,
                minimum=1,
                maximum=6,
                hp_caps=[[1, 3], [0.75, 4], [0.5, 5], [0.25, 6]],
                below_hp=0.5,
            ),
            dict(type="shield", basis="caster_lost_hp", ratio=0.2, below_hp=0.75, turns=2, dispellable=False),
        ],
    ),
]


MAX_LEVEL = {
    "死亡之花": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "赤团华": dict(ref="Lv.5 48%每层",triggers=[SKILLS[1]["triggers"][0],dict(phase="pre_turn",who="enemy",
                    unique=True,effects=[dict(type="damage",multipliers=[.48],recipient="turn_actor",scale_counter="花海")]),
                    SKILLS[1]["triggers"][2]]),
    "血之花海": dict(ref="Lv.5 护盾吸收比例",effects={2:dict(ratio=.28)}),
}

