"""帝释天 · 灰机公开数据中的斗技技能。"""
from shikigami._kit import kit

UNIT_NAME = "帝释天"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"无垢莲华":"无垢莲华"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/363.json"
skill = kit(SOURCE)

SKILLS = [
    skill("天诛", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1])]),
    skill("无垢莲华", 2, "active", "enemy", 2, [
        dict(type="status", status=dict(name="金莲", kind="debuff", turns=1, mark=True, dispellable=False),
             base_chance=1, unique_side=True)], note="金莲由对手代下指令、致死抵挡和解除后的追击。"),
    skill("刹那莲华绽放", 3, "active", "all_enemies", 3, [dict(type="damage", multipliers=[1.38]),
          dict(type="heal", basis="caster_attack", ratio=1, recipient="self_and_lowest_shikigami")],
          note="待核验: 最低血量治疗候选含阴阳师的边界。"),
]


MAX_LEVEL = {
    "天诛": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "无垢莲华": dict(ref="Lv.2 回合攻击降低80%；Lv.5 金莲持续两回合",effects={0:dict(
                      status=dict(name="金莲",kind="debuff",turns=2,mark=True,dispellable=False))},
                      note="待核验: 金莲、强制指令与不可控动作同时存在的优先级。"),
    "刹那莲华绽放": dict(ref="Lv.4 全体伤害；治疗取正文",effects={0:dict(multipliers=[1.59])}),
}
