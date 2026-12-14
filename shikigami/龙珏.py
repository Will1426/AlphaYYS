"""2024-09-11 国服调整，2026-07-15 交互修复。"""
from shikigami._kit import kit

UNIT_NAME = "龙珏"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/573.json"
skill = kit(SOURCE)

UNIQUE_EFFECTS = {"龙息之力": "龙息之力"}
SKILLS = [
    skill("龙叱", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[.8]*3)]),
    skill("龙息之力", 2, "active", "self", 0, [dict(type="cleanse_black_hp")],
          cooldown=2, note="待核验: 主动与自动共用5732冷却，插队与其他追击同帧及间伤与破盾的先后仍需实战校验。"),
    skill("飞龙行道", 3, "active", "all_enemies", 3, [
        dict(type="damage", multipliers=[5.20]),
        dict(type="damage", multipliers=[1.72]*3, recipient="selected")], selection_scope="enemy"),
]
MAX_LEVEL = {
    "龙叱": dict(ref="Lv.5 三段各100%", effects={0:dict(multipliers=[1.]*3)}),
    "龙息之力": dict(ref="Lv.2–4 拉50%、恢复50%、全玄血自动净化"),
    "飞龙行道": dict(ref="Lv.4/5 群588%、点选三段各198%", effects={
        0:dict(multipliers=[5.88]), 1:dict(multipliers=[1.98]*3)}),
}
