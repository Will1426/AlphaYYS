"""伊邪那美的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "伊邪那美"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"神赐之吻":"神赐之吻"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/557.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "湮灭", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1]),dict(type="wither")],
    ),
    skill(
        "神赐之吻", 2, "active", "ally", 2,
        [dict(type="destroy_mark")], other_only=True,
    ),
    skill(
        "灭世之舞", 3, "active", "all_enemies", 3,
        [dict(type="damage", multipliers=[1.2]), dict(type="wither"), dict(type="damage", multipliers=[1.2], recipient="selected")],
        selection_scope="enemy",
        note="待核验: 沉沦与其它易伤并存时的叠加顺序。",
    ),
]


MAX_LEVEL = {
    "神赐之吻": dict(ref="2023-10-18 正式服 Lv.2–5 先机、防御无视与1生命保命"),
    "灭世之舞": dict(ref="2023-10-18 正式服 Lv.2–5 凋零持续时间、沉沦与恍惚"),
    "湮灭": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
}

