"""铁鼠的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "铁鼠"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/232.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "钱响叮当", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1]),
         dict(type="status", base_chance=.50, status=dict(name="钱响叮当·降暴",kind="debuff",turns=2))],
    ),
    skill(
        "横财护身", 2, "passive", "self", 0,
        mechanic="classic_passive", note="待核验: 御魂附伤是否单独触发收买。战后金币不影响斗技。",
    ),
    skill(
        "钱即正义", 3, "active", "all_enemies", 2,
        [dict(type="damage", multipliers=[0.44, 0.44], on_hit_chance=1.,
              on_hit_status=dict(name="破绽",kind="debuff",turns=2,taken_factor=1.4))],
    ),
]


MAX_LEVEL = {
    "钱响叮当": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "钱即正义": dict(ref="Lv.5 每段伤害",effects={0:dict(multipliers=[.52,.52])}),
}

