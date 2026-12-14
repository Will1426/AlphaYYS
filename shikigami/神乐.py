"""神乐技能表。国服 2025-09-03 平衡公告优先于旧版官网角色页。"""
from shikigami._kit import kit

UNIT_NAME, UNIT_KIND = "神乐", "onmyoji"
SOURCE = "https://www.onmyojigame.com/zh/onmyoji/kagura.html"
PATCH = "https://bbs.4399.cn/thread-view-tid-50455310"
skill = kit(SOURCE)

SKILLS = [
    skill("伞击", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.])]),
    skill("通灵·疾风", 2, "active", "ally", 0, [
        dict(type="status", status=dict(name="疾风", kind="buff", turns=1, attack_factor=1.10)),
        dict(type="swap_gauge", mode="duel"), dict(type="grant_turn", mode="pve")],
        other_only=True, cooldown=1, cooldown_mode="duel", source_url=PATCH),
    skill("召唤·续命", 3, "active", "ally", 0, [
        dict(type="status", status=dict(name="续命", kind="buff", turns=2, dispellable=False))],
        other_only=True, cooldown=2, mechanic="ghost",
        note="待核验: 致死时仅剩一回合的旧实测与官网的两回合灵体时长有分歧，按官网两回合。"),
    skill("召唤·鱼", 4, "active", "self", 0, [dict(type="summon", name="胖金")],
          cooldown=3, mechanic="fish", note="待核验: 三回合的计时主体暂按胖金自身，特殊术印和动态面板继承时点。"),
    skill("召唤·伞", 5, "passive", "all_allies", 0, mechanic="umbrella", cooldown=2,
          source_url=PATCH, note="待核验: 低血线持续不变时能否在冷却结束瞬间再次触发。"),
    skill("通灵·冥蝶", 6, "active", "all_enemies", 0, [
        dict(type="status", status=dict(name="冥蝶·减疗", kind="debuff", turns=2, healing_received=.70)),
        dict(type="status", status=dict(name="沉睡", kind="control", turns=1, blocks_action=True,
                                       wake_on_hit=True), base_chance=.10)], cooldown=1),
    skill("召唤·炼狱", 7, "active", "all_enemies", 0, [dict(type="damage", multipliers=[.36]*3)],
          cooldown=1, source_url=PATCH,
          note="待核验: 满级30%随机减益的池、权重和逐段判定顺序。"),
    skill("天狐神火", 8, "passive", "self", 0, mechanic="fox", source_url=PATCH,
          note="待核验: 2026-10-14 交互修复未披露具体对象；可选术印需另行指定。"),
]

MAX_LEVEL = {s["name"]: dict(ref="官网角色等级表；国服 2025-09-03 正式维护", source=s["source"]) for s in SKILLS}
MAX_LEVEL["伞击"]["effects"] = {0: dict(multipliers=[1.40])}
MAX_LEVEL["通灵·疾风"]["effects"] = {0: dict(status=dict(name="疾风", kind="buff", turns=1, attack_factor=1.30))}
MAX_LEVEL["通灵·冥蝶"]["effects"] = {
    0: dict(status=dict(name="冥蝶·减疗", kind="debuff", turns=3, healing_received=.50)),
    1: dict(base_chance=.15),
}
MAX_LEVEL["召唤·炼狱"]["effects"] = {
    0: dict(multipliers=[.468]*3, double_shields=True, ignore_target_souls=True)}
