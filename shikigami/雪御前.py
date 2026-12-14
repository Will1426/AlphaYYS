"""雪御前 · 灰机公开数据中的斗技技能。"""
from shikigami._kit import kit

UNIT_NAME = "雪御前"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/591.json"
skill = kit(SOURCE)

SKILLS = [
    skill("雪立·裁", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1])]),
    skill("龙胆·绽", 2, "active", "self", 0, [dict(type="summon", name="龙胆蓝璃")], mechanic="flower"),
    skill("千雪·斩", 3, "active", "enemy", 3, [dict(type="damage", multipliers=[.18]*9)],
          mechanic="snow_slash"),
]


MAX_LEVEL = {
    "雪立·裁": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "龙胆·绽": dict(ref="2025-09-10 正式服；灰机 Lv.4–5 及龙胆蓝璃词条",
                  triggers=[dict(phase="battle_start", who="self", effects=[dict(type="summon", name="龙胆蓝璃")])]),
    "千雪·斩": dict(ref="灰机 Lv.2–5，九段刀光、雪爆及击败后的转火",effects={0:dict(multipliers=[.27]*9)}),
}
