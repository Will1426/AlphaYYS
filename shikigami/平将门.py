"""国服 2025-10-10 实装，11-12 固定伤害修复；灰机快照 2026-11-03。"""
from shikigami._kit import kit

UNIT_NAME = "平将门"
SOURCE = "https://yys.huijiwiki.com/wiki/Data:Character/592.json"
RELEASE = "https://news.17173.com/content/10102025/170916108.shtml"
FIX = "https://news.17173.com/content/11122025/104318571.shtml"
UNIQUE_EFFECTS = {"时隙轮转":"布都御魂"}
skill = kit(SOURCE)

SKILLS = [
    skill("凌空一击", 1, "basic", "enemy", 0, [dict(type="basic",multipliers=[1.])]),
    skill("时隙轮转", 2, "active", "self", 1, [dict(type="switch_masakado"),dict(type="pull",fraction=.5)],
          note="待核验: 多位持有者同帧接替布都御魂的精确先后。"),
    skill("骄阳长明", 3, "active", "all_enemies", 3, [dict(type="damage",multipliers=[.64]*3)],
          selection_scope="enemy", note="待核验: 当次强化与首段的结算先后暂按先强化；多个替死、分担与过量伤害同时触发的记账顺序。"),
]

MAX_LEVEL = {
    "凌空一击":dict(ref="2026-11-03 灰机 Lv.5", effects={0:dict(multipliers=[1.25])}),
    "时隙轮转":dict(ref="2025-10-10 国服架势/同伴恢复；灰机 Lv.2–5", source=RELEASE),
    "骄阳长明":dict(ref="2025-10-10 国服 Lv.5 三段80%；11-12 固定伤害可触发控制御魂",
                  source=FIX,effects={0:dict(multipliers=[.8]*3)}),
}
