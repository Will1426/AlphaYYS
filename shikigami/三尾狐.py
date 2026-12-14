"""三尾狐的基础等级技能投影。"""
from shikigami._kit import kit

UNIT_NAME = "三尾狐"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/202.json"
skill = kit(SOURCE)

SKILLS = [
    skill(
        "尾袭", 1, "basic", "enemy", 0,
        [dict(type="basic", multipliers=[1])],
    ),
    skill(
        "诱惑", 2, "passive", "self", 0,
        mechanic="classic_passive", note="待核验: 过量伤害、御魂附伤的吸血基数。",
    ),
    skill(
        "红颜怒发", 3, "active", "enemy", 3,
        [dict(type="damage", multipliers=[0.88, 0.88, 0.88])],
        note="升级后的间接伤害与印记。",
    ),
]

MAX_LEVEL = {
    "尾袭": dict(ref="尾袭 Lv.6 · 模拟假设，待实战核验", effects={0: dict(multipliers=[1.20])},
               append=[dict(type="status", recipient="self", proc_chance=.30,
                            status=dict(name="尾袭·加速", kind="buff", turns=2, speed_delta=20))]),
    "诱惑": dict(ref="诱惑 Lv.5 · 模拟假设，待实战核验"),
    "红颜怒发": dict(ref="红颜怒发 Lv.6 · 模拟假设，待实战核验", effects={0: dict(multipliers=[1.06]*3)}),
}

