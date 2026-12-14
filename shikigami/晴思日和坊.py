"""晴思日和坊。国服技能依据 2026-11-03，面板顺序为生命、攻击、防御、速度、暴击、暴伤。"""
from shikigami._kit import kit

UNIT_NAME = "晴思日和坊"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/580.json"
PUBLIC_PANEL = (11392, 2948, 397, 114, 0.08, 1.5)
skill = kit(SOURCE)

SKILLS = [
    skill("轰隆隆", 1, "basic", "enemy", 0, [
        {"type": "basic", "multipliers": [1]},
    ]),
    skill("澄空彩虹", 2, "passive", "self", 0, [
    ], mechanic="classic_passive"),
    skill("晴日华光", 3, "active", "ally", 2, [
        {"type": "classic_action"},
    ], selection_scope="ally", other_only=True, note="待核验: 多只娃娃和放逐/致命伤害的先后"),
]

MAX_LEVEL = {
    "轰隆隆": dict(ref="2026-11-03 正文及强化条目", effects={0: {"multipliers": [1.25]}}),
    "澄空彩虹": dict(ref="2026-11-03 正文及强化条目"),
    "晴日华光": dict(ref="2026-11-03 正文及强化条目"),
}
