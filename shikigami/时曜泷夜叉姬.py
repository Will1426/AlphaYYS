"""时曜泷夜叉姬 · 灰机公开数据中的斗技技能。"""
from shikigami._kit import kit

UNIT_NAME = "时曜泷夜叉姬"
# 灰机技能正文的唯一标记，或印记说明明确同名来源不叠加。
UNIQUE_EFFECTS = {"曜时之旅":"曜时之旅"}
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/584.json"
skill = kit(SOURCE)
CHARGES = dict(type="counter", name="回溯", amount=3, minimum=0, maximum=3, set=True)

SKILLS = [
    skill("岁痕之断", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1])]),
    skill("曜时之旅", 2, "active", "self", 0, [CHARGES],
          note="待核验: 曜时之旅有无固定冷却及回合数，回溯耗层与多次濒死同帧的先后。"),
    skill("烬时之斩", 3, "active", "all_enemies", 3, [
        dict(type="damage", multipliers=[.82]*3, recipient="selected"),
        dict(type="damage", multipliers=[.12,.24,1.36], spend_counter="回溯")],
        selection_scope="enemy", note="待核验: 时寂与独立来源的回合外反应同时出现时的次序。"),
]


MAX_LEVEL = {
    "岁痕之断": dict(ref="灰机 levels_json 最高伤害条目", effects={0: dict(multipliers=[1.25])}),
    "曜时之旅": dict(ref="Lv.5 先机三层回溯",triggers=[dict(phase="battle_start",who="self",effects=[CHARGES])]),
    "烬时之斩": dict(ref="Lv.4 有回溯时全体末段186%；主目标前三段取正文",effects={1:dict(multipliers=[.12,.24,1.86])}),
}
