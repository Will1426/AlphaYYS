"""职责为敌方召唤位与逐墨。以灰机 2026-11-03 快照及 2021-08-25 国服实装为据。"""
from shikigami._kit import kit

UNIT_NAME = "绘世花鸟卷"
SOURCE = "https://yys.huijiwiki.com/wiki/绘世花鸟卷"
UNIQUE_EFFECTS = {"墨气常萦": "墨气常萦"}
skill = kit(SOURCE)
SKILLS = [
    skill("寒梅裁雪", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.])],
          note="待核验: 满级庇护与同一次多段控制的拦截顺序。"),
    skill("墨气常萦", 2, "passive", "all_allies", 0, triggers=[
        dict(phase="battle_start", who="self", effects=[dict(type="aura", stat="healing", who="all_allies", value=1.2)])],
        note="待核验: 多个同名携带者在生命上限、抵抗及画影提前消失时的交接。"),
    skill("绘梦浮生", 3, "active", "enemy", 2, [dict(type="summon", name="浮生画影")],
          exclude_selected_kinds=["summon"], mechanic="painting",
          note="待核验: 战斗中能否点选画影本身；当前模拟按免伤、免负面、无法行动的占位物处理。"),
    skill("繁花坠露", 3, "active", "ally", 0, [dict(type="paint_heal", ratio=.08, count=2)],
          exclude_selected_kinds=["summon"], other_only=True, mechanic="paint_heal",
          note="待核验: 满血溢出治疗向逐墨传导的基数。"),
]
MAX_LEVEL = {
    "寒梅裁雪": dict(ref="Lv.5", effects={0: dict(multipliers=[1.25])}),
    "墨气常萦": dict(ref="灰机 Lv.2", triggers=[dict(phase="battle_start", who="self", effects=[
        dict(type="aura", stat="healing", who="all_allies", value=1.30)])]),
    "绘梦浮生": dict(ref="灰机维持词条及 Lv.4–5"),
    "繁花坠露": dict(ref="变体 Lv.4–5", effects={0: dict(ratio=.12, count=4)}),
}
