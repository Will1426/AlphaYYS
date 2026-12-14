"""不知火 · 灰机公开数据中的斗技技能。"""
from shikigami._kit import kit

UNIT_NAME = "不知火"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"星火满天":"星火满天","离影":"离影"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/330.json"
skill = kit(SOURCE)
STARFIRE = [dict(type="field", name="星火", turns=2),
            dict(type="status", status=dict(name="星火", kind="buff", turns=2, damage_factor=1.1,
                                            taken_factor=.9, speed_delta=25, dispellable=False), recipient="all_allies", source_timed=True)]

SKILLS = [
    skill("初舞", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[.50,.50])], forbidden_stance="离殇"),
    skill("离影", 2, "active", "self", 0, [dict(type="transform")], forbidden_stance="离殇",
          note="待核验: 与其他致死保护同时出现时的优先级。"),
    skill("星火满天", 3, "active", "field", 2, STARFIRE, forbidden_stance="离殇",
          note="待核验: 额外普攻和其他协战的先后顺序。"),
    skill("终舞", 1, "basic", "enemy", 0, [dict(type="basic",multipliers=[.62,.62])], requires_stance="离殇"),
    skill("烬染不夜", 3, "active", "all_enemies", 4, [dict(type="damage",multipliers=[1.25])], requires_stance="离殇"),
]


MAX_LEVEL = {
    "终舞": dict(ref="离殇 Lv.5 每段72%", effects={0:dict(multipliers=[.72,.72])}),
    "烬染不夜": dict(ref="离殇 Lv.5 全体144%，余火追加46%",effects={0:dict(multipliers=[1.44])}),
    "离影": dict(ref="离殇形态恢复生命并解除减益"),
    "初舞": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[0.6, 0.6])}),
    "星火满天": dict(ref="正文固定增减伤；Lv.5 先机",triggers=[dict(phase="battle_start",who="self",effects=STARFIRE)]),
}
