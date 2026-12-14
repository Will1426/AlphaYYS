"""2017-05-20 正式调整，对照 2026-11-03 灰机快照。"""
from shikigami._kit import kit

UNIT_NAME = "小鹿男"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/259.json"
skill = kit(SOURCE)

SKILLS = [
    skill("森之力", 1, "basic", "enemy", 0, [dict(type="basic",multipliers=[1.],on_hit_chance=.50,
                on_hit_status=dict(name="森之力",kind="debuff",turns=2,resist_delta=-.20))]),
    skill("生生不息", 2, "passive", "self", 0, mechanic="forest_cycle"),
    skill("鹿角冲撞", 3, "active", "enemy", 3, [dict(type="damage",multipliers=[1.58])]),
]
MAX_LEVEL = {
    "森之力": dict(ref="Lv.5 120%",effects={0:dict(multipliers=[1.2],on_hit_chance=1.)}),
    "生生不息": dict(ref="Lv.5 控制反弹20%"),
    "鹿角冲撞": dict(ref="Lv.5 191%，层数决定额外攻击次数",effects={0:dict(multipliers=[1.91])}),
}
