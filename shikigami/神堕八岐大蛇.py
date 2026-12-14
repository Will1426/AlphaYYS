"""神堕八岐大蛇的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "神堕八岐大蛇"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"神堕之力":"神堕之力"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/383.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "灵魂惩戒", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "神堕之力", 2, "active", "self", 0,
        [dict(type="serpent_form")],
        note="待核验: 多只蛇神同时封存同一队友攻击的归属，蛇神姿态暂与本体分开保存玄血。",
    ),
    skill(
        "审判仪式", 3, "active", "all_enemies", 3,
        [dict(type="damage", multipliers=[1.88])],
        selection_scope="ally",
        other_only=True, exclude_selected_kinds=["summon","onmyoji","hero","monster"],
        requires_stance="蛇神姿态",
        note="待核验: 仅剩蛇神无其他友方式神时的可选目标。",
    ),
    skill("蛇神之噬",2,"active","self",0,[dict(type="usurp")]),
    skill("终焉裁决",3,"active","all_enemies",3,[dict(type="damage",multipliers=[3.13]),
          dict(type="random_hits",count=4,ratio=1.28,repeat_factor=1,independent=True)]),
]


MAX_LEVEL = {
    "神堕之力": dict(ref="2022-05-18 正式服 Lv.2–5，先机、蛇神承伤与血量"),
    "审判仪式": dict(ref="2022-05-18 正式服 Lv.2–5，按完整20%蛇神生命分档"),
    "蛇神之噬": dict(ref="2022-05-23 正式服堕落之剑与阴阳师位实测",source="https://news.17173.com/z/yys/content/05232022/183225903.shtml"),
    "终焉裁决": dict(ref="2022-05-23 正式服终焉审判技能正文",source="https://news.17173.com/z/yys/content/05232022/183225903.shtml"),
    "灵魂惩戒": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
}

