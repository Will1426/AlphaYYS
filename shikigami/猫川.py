"""猫川。2024-06-19 正式服实装，2026-02-27 自动施法优化。"""
from shikigami._kit import kit

UNIT_NAME = "猫川"
SOURCE = "https://yys.huijiwiki.com/wiki/猫川"
skill = kit(SOURCE)
DEPLOY = dict(type="summon", name="别馆私汤")
SKILLS = [
    skill("探温", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[.42, .42])]),
    skill("泉涌", 2, "passive", "self", 0, mechanic="spring",
          note="待核验: 多个可驱散同类状态之间的优先顺序。"),
    skill("洗筋伐髓", 3, "active", "field", 2, [DEPLOY], mechanic="bath"),
]
MAX_LEVEL = {
    "探温": dict(ref="灰机 Lv.5 及正式服技能说明", effects={0: dict(multipliers=[.62, .62])}),
    "泉涌": dict(ref="灰机 2026-11-03 快照，Lv.2 至 Lv.5 和别馆私汤词条"),
    "洗筋伐髓": dict(ref="灰机 Lv.3 至 Lv.5；2024-06-19 正式服召唤词条",
                  triggers=[dict(phase="battle_start", who="self", effects=[DEPLOY])]),
}
