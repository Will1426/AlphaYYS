"""Critical-rate requirements for each build's damage role. Values are fractions."""
from dataclasses import dataclass

from ladder_profiles import PROFILES

POLICY_VERSION = 3
DAMAGE = ("须佐之男", "天剑韧心鬼切", "神启荒", "神堕八岐大蛇", "时曜泷夜叉姬", "寻香行",
          "雪御前", "麓铭大岳丸", "铁鼠", "心友犬神", "夜溟彼岸花", "山风", "三尾狐",
          "天照", "心狩鬼女红叶", "骁浪荒川之主", "渺念萤草", "石长姬")
# Control or support builds which also contribute personal damage.
HYBRID = {"龙珏", "葛叶", "猫川", "刻世命", "蝉冰雪女", "云间不见岳"}


@dataclass(frozen=True)
class CritRule:
    purpose: str
    minimum: float
    bonus: float = 0.
    guaranteed: bool = False

    def meets(self, panel_crit):
        return panel_crit + 1e-12 >= self.minimum

    def effective(self, panel_crit):
        if self.purpose.startswith('季 ·'):
            return 0.
        return 1. if self.guaranteed else min(1., panel_crit + self.bonus)


def crit_rule(species, objective=None):
    # 2026-11-25 国服维护公告「风」：自身造成的所有技能伤害必定暴击。
    # https://www.gaoshouyou.com/zhuanqu/1002359.html
    if species == '季':
        return CritRule('季 · 无法暴击，额外暴击伤害转为非暴击增伤', 0.)
    if species == "山风":
        return CritRule("SSR 山风 · 自身技能必暴", 0., guaranteed=True)
    # https://yys.huijiwiki.com/wiki/不知火 「离殇」+30%暴击。首形态承担结界支援。
    if species == "不知火" and objective not in ("attack", "damage"):
        return CritRule("离殇输出 · 此形态加30%暴击", .70, bonus=.30)
    if objective in ("attack", "damage"):
        return CritRule("常规输出", 1.)
    if objective in ("control", "fast", "support"):
        return CritRule("辅助或专职控制", 0.)
    if species in DAMAGE or (species in PROFILES and PROFILES[species].role == 'damage'):
        return CritRule("常规输出", 1.)
    if species in HYBRID:
        return CritRule("兼任输出", 1.)
    return CritRule("辅助或专职控制", 0.)
