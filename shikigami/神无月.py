"""神无月的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "神无月"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"织梦曲":"织梦曲","美梦赐予":"美梦赐予"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/596.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "捕梦", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "织梦曲", 2, "passive", "self", 0,
        note="",
        triggers=[
            dict(
                phase="battle_start",
                who="self",
                effects=[dict(type="aura", stat="taken", who="all_allies", value=0.8, marked="入梦", marked_value=0.6)],
            ),
        ],
    ),
    skill(
        "美梦赐予", 3, "active", "ally", 2,
        [
            dict(type="field", name="美梦赐予", turns=1),
            dict(
                type="status",
                status=dict(name="入梦", kind="buff", turns=2, dispellable=False, mark=True, orb_discount=3, charges=2),
                unique_side=True, source_timed=True,
            ),
        ],
        exclude_selected_kinds=["summon"],
        note="",
    ),
]


MAX_LEVEL = {
    "捕梦": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "织梦曲": dict(ref="正文固定减伤；Lv.2–5提升梦神"),
    "美梦赐予": dict(ref="Lv.3 幻境两回合、Lv.4 减耗两点",cost=0,effects={0:dict(turns=2)},
                    note=""),
}

