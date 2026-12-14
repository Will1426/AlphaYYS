"""阎魔的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "阎魔"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/255.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "鬼面", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "夺魂", 2, "passive", "self", 0,
        note="待核验: 白色小鬼独立速度、防御及入条位置。模拟暂沿用阎魔速度与防御，接续阵亡席位的进度。待核验: 可行动时自爆与沉默、混乱的精确交互。",
    ),
    skill(
        "怨魂重压", 3, "active", "enemy", 3,
        [
            dict(type="damage", multipliers=[2.11]),
            dict(type="status", status=dict(name="沉默", kind="control", turns=2, silences=True), base_chance=1),
            dict(
                type="status",
                status=dict(name="变形", kind="control", turns=1, blocks_action=True, dispellable=False),
                base_chance=0.5,
                passive_link=True,
            ),
        ],
        note="控制免疫与式神专属替身交互。",
    ),
]


MAX_LEVEL = {
    "鬼面": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "怨魂重压": dict(ref="三技能 Lv.5 伤害及夺魂 Lv.5 变形",effects={0:dict(multipliers=[2.55]),2:dict(base_chance=.7)}),
}

