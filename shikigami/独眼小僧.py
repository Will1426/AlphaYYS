"""独眼小僧的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "独眼小僧"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/230.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "投石", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "金刚经", 2, "passive", "all_allies", 0,
        mechanic="classic_passive", note="待核验: 反伤与分摊、间伤、额外生命和同帧死亡的先后。已计普通直伤的盾前反伤。",
    ),
    skill(
        "石像冲击", 3, "active", "enemy", 2,
        [
            dict(type="damage", multipliers=[1.63]),
            dict(
                type="status",
                status=dict(name="眩晕", kind="control", turns=1, blocks_action=True, dispellable=False),
                base_chance=0.25,
            ),
        ],
    ),
]


MAX_LEVEL = {
    "投石": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "石像冲击": dict(ref="Lv.5 单体伤害",effects={0:dict(multipliers=[1.95])}),
}

