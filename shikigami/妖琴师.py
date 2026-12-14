"""妖琴师 · 灰机公开数据中的斗技技能。"""
from shikigami._kit import kit

UNIT_NAME = "妖琴师"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/256.json"
skill = kit(SOURCE)

SKILLS = [
    skill("惊弦", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1])]),
    skill("余音", 2, "active", "ally", 2, [dict(type="grant_turn"),dict(type="status",recipient="all_allies",status=dict(name="余音",kind="buff",turns=1,speed_delta=8))], other_only=True),
    skill("疯魔琴心", 3, "active", "all_enemies", 3, [dict(type="damage", multipliers=[.85]),
          dict(type="push",fraction=1,proc_chance=.2),dict(type="status",base_chance=.2,status=dict(name="混乱",kind="control",turns=1,confuses=True))]),
]


MAX_LEVEL = {
    "惊弦": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "余音": dict(ref="灰机余音 Lv.5 提速20点持续1回合",effects={1:dict(status=dict(name="余音",kind="buff",turns=1,speed_delta=20))}),
    "疯魔琴心": dict(ref="Lv.5 全体伤害",effects={0:dict(multipliers=[1.01])}),
}
