"""禅心云外镜的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "禅心云外镜"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"万法皆空":"万法皆空","心净明":"心净明"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/393.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "水无垠", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "心净明", 2, "active", "ally", 3,
        [dict(type="shorten_debuff", turns=1)],
        note="待核验: 存留印记的逐项缩短资格。",
    ),
    skill(
        "万法皆空", 3, "active", "all_allies", 3,
        [
            dict(type="lose_hp", fraction=0.5, exclude_kinds=["summon"]),
            dict(type="shield", name="神镜庇佑", basis="target_max_hp", ratio=0.5,
                 dispellable=False, turns=2, source_timed=True, exclude_kinds=["summon"]),
        ],
        cooldown=2, note="待核验: 玄血跨分血、翻转与多重临死救援同帧的先后顺序。",
    ),
]


MAX_LEVEL = {
    "水无垠": dict(ref="水无垠 Lv.5 · 模拟假设，待实战核验", effects={0: dict(multipliers=[1.25])},
                   append=[dict(type="shorten_debuff", turns=1, recipient="self")]),
    "心净明": dict(ref="Lv.3 保底拉条30%，Lv.5 无减益时替换为100%", effects={0: dict(pull_if_shortened=.3, pull_if_none=1.)},
                    note="待核验: 不可缩短的个别专属印记。"),
    "万法皆空": dict(ref="正文固定50%护盾；Lv.2–5强化盾到期结算"),
}

