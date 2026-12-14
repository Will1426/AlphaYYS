"""麓铭大岳丸的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "麓铭大岳丸"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"铭海之主":"铭海之主"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/355.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "麓影·蚀", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
        
    ),
    skill(
        "铭海之主", 2, "active", "self", 0,
        [dict(type="stance", name="驭魂", turns=2)],
        note="待核验: 同帧阵亡、立即复活与归骸转化的优先级。",
    ),
    skill(
        "断末无铭", 3, "active", "all_enemies", 4,
        [dict(type="damage", multipliers=[1.8])],
        
    ),
    skill("逆魂尽断",3,"active","all_enemies",0,[dict(type="random_hits",count=5,ratio=2.4,repeat_factor=1,independent=True)],requires_stance="归骸"),
]


MAX_LEVEL = {
    "麓影·蚀": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "逆魂尽断": dict(ref="灰机归骸形态五段，各240%"),
    "铭海之主": dict(ref="Lv.4 持续三回合、Lv.5 先机",effects={0:dict(turns=3)},
                      triggers=[dict(phase="battle_start",who="self",effects=[dict(type="stance",name="驭魂",turns=3)])]),
    "断末无铭": dict(ref="Lv.4 全体伤害",effects={0:dict(multipliers=[2.4])},note="待核验: 驱散多个同类增益的优先级。"),
}

