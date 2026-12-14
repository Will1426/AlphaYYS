"""千姬的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "千姬"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/356.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "千汐", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "汐梦", 2, "active", "enemy", 2,
        [dict(type="damage", multipliers=[1.72]), dict(type="tide_mark")], mechanic="tide_dream",
        triggers=[dict(phase="post_turn", who="enemy", exclude_actor_kinds=["summon"],
                       effects=[dict(type="pull", fraction=0.1, recipient="self")])],
    ),
    skill(
        "海潮入梦", 3, "active", "field", 0,
        effects=[dict(type="summon", name="海原贝戟")], mechanic="lance",
    ),
    skill("永生之汐", 3, "active", "all_enemies", 2,
          [dict(type="damage", multipliers=[1.2]), dict(type="recall", name="海原贝戟")], mechanic="tide_recall"),
]


MAX_LEVEL = {
    "海潮入梦": dict(ref="灰机 Lv.2–5 及海原贝戟、潮声、恢复词条；2020-10-28 国服实装"),
    "永生之汐": dict(ref="灰机独立变体，悲歌层数 0–5"),
    "千汐": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "汐梦": dict(ref="Lv.4 伤害",effects={0:dict(multipliers=[2.11])}),
}

