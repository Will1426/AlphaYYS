"""2026-11-25 正式服重做，仅用于式神本体。"""
from shikigami._kit import kit

UNIT_NAME = "山风"
SOURCE = "https://community-cn.honor.com/cngm/game/topicdetail/topicid-3765497768607744"
skill = kit(SOURCE)

SKILLS = [
    skill("风", 1, "basic", "enemy", 0, [dict(type="basic",multipliers=[.56,.56])]),
    skill("烈", 2, "passive", "self", 0, mechanic="mountain_wind"),
    skill("斩", 3, "active", "enemy", 3, [dict(type="damage",multipliers=[1.6])],
          note="待核验: 重做后撕裂与不同来源的间伤加成优先级。"),
]
MAX_LEVEL = {
    "风": dict(ref="2026-11-25 Lv.5 两段76%",effects={0:dict(multipliers=[.76,.76])}),
    "烈": dict(ref="2026-11-25 Lv.4 困兽减伤40%，Lv.5 其他友方受控额外拉25%"),
    "斩": dict(ref="2026-11-25 Lv.4 185%，Lv.5 残敌触发解控",effects={0:dict(multipliers=[1.85])}),
}
