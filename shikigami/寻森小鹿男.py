"""2023-06-28 正式调整，对照 2026-11-03 灰机快照。"""
from shikigami._kit import kit

UNIT_NAME = "寻森小鹿男"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/551.json"
skill = kit(SOURCE)

UNIQUE_EFFECTS = {"寻鹿迹":"寻鹿迹"}
SKILLS = [
    skill("林间息", 1, "basic", "enemy", 0, [dict(type="basic",multipliers=[1.])]),
    skill("寻鹿迹", 2, "passive", "self", 0, mechanic="forest_hearts"),
    skill("森之契", 3, "active", "enemy", 3, [dict(type="damage",multipliers=[2.28])],
          note="待核验: 多个偷取印记触发时同帧顺序。"),
]
MAX_LEVEL = {
    "林间息": dict(ref="Lv.5 125%",effects={0:dict(multipliers=[1.25])}),
    "寻鹿迹": dict(ref="Lv.2–5 免疫30%、每心恢复13%、提速60、无印记拉条10%"),
    "森之契": dict(ref="Lv.2 每心增加25%系数；Lv.3/4 追加目标；Lv.5 三心牵缠必定命中"),
}
