"""2022-12-21 正式调整，2025-06-25 与荒骷髅交互修复。"""
from shikigami._kit import kit

UNIT_NAME = "天剑韧心鬼切"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/343.json"
skill = kit(SOURCE)

UNIQUE_EFFECTS = {"真剑·韧心": "真剑·韧心"}
SKILLS = [
    skill("无剑", 1, "basic", "enemy", 0, [dict(type="basic",multipliers=[1.])]),
    skill("真剑·韧心", 2, "active", "enemy", 0, [dict(type="shadow_lock")],
          note="待核验: 多个来源的影切、危和保命同时触发时的顺序。"),
    skill("天剑·断恶斩", 3, "active", "enemy", 3, [dict(type="damage",multipliers=[2.76])]),
]
MAX_LEVEL = {
    "无剑": dict(ref="Lv.5 125%",effects={0:dict(multipliers=[1.25])}),
    "真剑·韧心": dict(ref="Lv.2–5 减伤30%、格挡80%、最多五层增伤、一次致死替换"),
    "天剑·断恶斩": dict(ref="Lv.3 302%，Lv.4 分身70%，Lv.5 心剑减费与拉条",
                      effects={0:dict(multipliers=[3.02])}),
}
