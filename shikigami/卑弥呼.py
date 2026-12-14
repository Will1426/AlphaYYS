"""国服 2025-12-17 调整，灰机 2026-11-03 快照。"""
from shikigami._kit import kit
UNIT_NAME = "卑弥呼"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/583.json"
skill = kit(SOURCE)
UNIQUE_EFFECTS = {"溯回时隙": "溯回时隙"}
SKILLS = [
    skill("时汐之晷", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.])]),
    skill("溯回时隙", 2, "active", "enemy", 2, [dict(type="time_rift")], selection_scope="any",
          note="待核验: 时之缝与多个来源的印记同帧移除次序。"),
    skill("日耀时辉", 3, "active", "all_enemies", 2, [dict(type="damage", multipliers=[.8,.8])]),
]
MAX_LEVEL = {
    "时汐之晷": dict(ref="Lv.5", effects={0:dict(multipliers=[1.25])}),
    "溯回时隙": dict(ref="Lv.3 两回合；Lv.4 隙中增伤40%；Lv.5 先机"),
    "日耀时辉": dict(ref="Lv.4 每段120%；Lv.5 无视御魂",effects={0:dict(multipliers=[1.2,1.2],ignore_souls=True)}),
}
