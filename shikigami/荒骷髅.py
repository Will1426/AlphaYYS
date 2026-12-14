"""2025-06-18 正式调整，2025-12-17 修复铁壁与血花。"""
from shikigami._kit import kit

UNIT_NAME = "荒骷髅"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/585.json"
skill = kit(SOURCE)

UNIQUE_EFFECTS = {"花吻烈魂": "花吻烈魂"}
SKILLS = [
    skill("骸袭", 1, "basic", "enemy", 0, [dict(type="basic", multipliers=[1.])]),
    skill("花吻烈魂", 2, "active", "ally", 2, [dict(type="blood_flower")], exclude_selected_kinds=["summon"],
          note="待核验: 多保命同时结算的优先级。"),
    skill("黄泉战旗", 3, "active", "enemy", 2, [dict(type="blood_price",fraction=.30,recipient="self"),
         dict(type="damage",multipliers=[.08,.20],basis="caster_lost_hp",cap_attack=12.,true_damage=True)]),
]
MAX_LEVEL = {
    "骸袭": dict(ref="Lv.5 125%",effects={0:dict(multipliers=[1.25])}),
    "花吻烈魂": dict(ref="Lv.3 铁壁；Lv.4 分担50%；Lv.5 花主回合后进入时之隙"),
    "黄泉战旗": dict(ref="Lv.3 时隙少2火；Lv.4 第二段30%；Lv.5 最大生命成长",
                   effects={1:dict(multipliers=[.08,.30])}),
}
