"""市加美。国服技能依据 2026-11-25，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "市加美"
SOURCE = "https://www.gaoshouyou.com/zhuanqu/1002359.html"
PUBLIC_PANEL = (11506, 3216, 392, 118, 0.08, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("是身如幻", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("爱见舍离", 2, "active", "enemy", 0, [
        {"type": "classic_action"},
    ]),
    skill("寂灭现前", 3, "active", "enemy", 3, [
        {"type": "classic_action"},
    ], note="待核验: 幻花解锁断罪与虚妄隔离多个场地时的优先级"),
]

MAX_LEVEL = {
    "是身如幻": dict(ref="2026-11-25 正文及强化条目", effects={0: {"multipliers": [1.2]}}),
    "爱见舍离": dict(ref="2026-11-25 正文及强化条目"),
    "寂灭现前": dict(ref="寂灭现前 Lv.2 · 模拟假设，待实战核验", cost=2),
}
