"""梦引蝴蝶精的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "梦引蝴蝶精"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/594.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "摇铃", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "灵梦", 2, "active", "self", 1,
        [dict(type="shield", name="梦茧", basis="caster_max_hp", ratio=0.15, turns=2, dispellable=False)],
        note="受睡眠替换、上限两层与破茧收益。",
    ),
    skill(
        "梦引之声", 3, "active", "all_allies", 2,
        [dict(type="heal", basis="target_max_hp", ratio=0.15, selected_ratio=0.2)],
        selection_scope="ally",
    ),
]


MAX_LEVEL = {
    "摇铃": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "灵梦": dict(ref="Lv.2 盾量",effects={0:dict(ratio=.2)}),
    "梦引之声": dict(ref="Lv.2 主目标治疗比例",effects={0:dict(selected_ratio=.3)}),
}

