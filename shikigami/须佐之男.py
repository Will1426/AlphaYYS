"""神之领域、雷冢与天雷万象。国服 2022-09-21，2025-06-18 修复雷冢交互。"""
from shikigami._kit import kit
UNIT_NAME = "须佐之男"
SOURCE = "https://yys.huijiwiki.com/wiki/须佐之男"
skill = kit(SOURCE)
UNIQUE_EFFECTS = {"神之领域": "神之领域"}
SKILLS = [
    skill("雷霆式", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.])]),
    skill("神之领域", 2, "passive", "self", 0, note="待核验: 天威与多种致死替代同帧的顺序及雷盾叠层刷新优先级。"),
    skill("天雷万象", 3, "active", "enemy", 3, [dict(type="damage", multipliers=[.60]*6)]),
]
MAX_LEVEL = {
    "雷霆式": dict(ref="Lv.5 125%", effects={0:dict(multipliers=[1.25])}),
    "神之领域": dict(ref="国服神之领域 Lv.2–5，天威231%、雷盾49%、上限两层；雷冢固定为初始攻击150%"),
    "天雷万象": dict(ref="Lv.4 增幅上限80%；Lv.5 每段80%", effects={0:dict(multipliers=[.80]*6)}),
}
