"""葛叶。灰机 2026-11-11 词条修订于 11-25 实装国服。"""
from shikigami._kit import kit

UNIT_NAME = "葛叶"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"渡灵":"渡灵"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/597.json"
# 2026-11-25 正式服：渡灵、庇佑吸收上限和大妖姿态。
# https://www.gaoshouyou.com/zhuanqu/1002359.html
skill = kit(SOURCE)

SKILLS = [
    skill(
        "狐言", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "渡灵", 2, "active", "ally", 0,
        [dict(type="pull", fraction=0.30)],
        note="待核验: 狐族庇佑与其他抵挡同帧触发顺序。",
    ),
    skill(
        "狐影阵", 3, "active", "all_enemies", 3,
        [dict(type="damage", multipliers=[1.8])],
        note="待核验: 幻化退出时本体生命记账与多保命先后。模拟保存变身前本体血量，以单独血池承伤。",
    ),
]


SKILLS.extend([
    skill("归源术", 3, "active", "ally", 0, [dict(type="merge_fox")], other_only=True,
          exclude_selected_kinds=["onmyoji","hero","summon","monster"],
          note="待核验: 大妖姿态与本体暂分开保存玄血，强制回归10%生命时的玄血扣除顺序。"),
    skill("终式·破空", 3, "active", "all_enemies", 3, [dict(type="damage",multipliers=[3.]*3)]),
])
MAX_LEVEL = {
    "归源术": dict(ref="2026-11-11 归源术与幻化词条"),
    "终式·破空": dict(ref="2026-11-11 三段300%均分，末击依幻化人数增加"),
    "狐言": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "渡灵": dict(ref="正文拉条；Lv.2–5强化狐族庇佑"),
    "狐影阵": dict(ref="Lv.5 群体伤害",effects={0:dict(multipliers=[2.4])}),
}

