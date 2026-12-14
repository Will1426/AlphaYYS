"""Per-battle dispatch for stateful catalogue mechanics. Only installed kits receive events."""

from collections import defaultdict
from copy import deepcopy
from math import prod

from combat_classic_control import DaiEnma, Kamaitachi, Kotodama, Menreiki, Momiji
from combat_classic_fields import Moon, Mountain, Omoikane, StonePrincess, Whale
from combat_classic_guard import DreamFox, Firefly, Hakuzosu, Magatsu, Taki
from combat_classic_life import Amaterasu, Arakawa, Ebisu, Snow, Suzume, ThreeTails, IronRat, OneEye, Seimei

KITS = {
    "渺念萤草": Firefly,
    "白藏主": Hakuzosu,
    "梦山白藏主": DreamFox,
    "泷": Taki,
    "祸津神": Magatsu,
    "思金神": Omoikane,
    "石长姬": StonePrincess,
    "云间不见岳": Mountain,
    "空相面灵气": Menreiki,
    "大夜摩天阎魔": DaiEnma,
    "镰鼬": Kamaitachi,
    "流光追月神": Moon,
    "鲸汐千姬": Whale,
    "言灵": Kotodama,
    "心狩鬼女红叶": Momiji,
    "骁浪荒川之主": Arakawa,
    "蝉冰雪女": Snow,
    "入内雀": Suzume,
    "天照": Amaterasu,
    "晨晖惠比寿": Ebisu,
}
from combat_ladder_fields import DreamMagatsu, FireSuzuka, Mikami, Kinnara, Season, Hannya
from combat_ladder_control import BoneSnake, AsuraHunter, Brew, GoldSheep, Lamp, Mirror
from combat_ladder_strike import TrueFox, DragonSuzuka, Phoenix, Bishamon, MoonRead, YoungWind, Karuta
from combat_ladder_support import Peach, Sunshine, Fortune
from combat_linked_passives import Ink, Ridge, Sparrow
from combat_bonds import SpiderLily, Weaver

KIT_TYPES = {**KITS, "晴明": Seimei, "三尾狐": ThreeTails, "铁鼠": IronRat, "独眼小僧": OneEye,
             "夜溟彼岸花": SpiderLily, "纺愿缘结神": Weaver,
             "绘世花鸟卷": Ink, "不见岳": Ridge, "心友犬神": Sparrow,
             "笼梦祸津神": DreamMagatsu, "天火命铃彦姬": FireSuzuka, "市加美": Mikami,
             "瑶音紧那罗": Kinnara, "季": Season, "御怨般若": Hannya, "缚骨清姬": BoneSnake,
             "修罗鬼童丸": AsuraHunter, "神酿星熊童子": Brew, "鬼金羊": GoldSheep, "浮世青行灯": Lamp,
             "云外镜": Mirror, "本真三尾狐": TrueFox, "龙吟铃鹿御前": DragonSuzuka, "百羽凤凰火": Phoenix,
             "毗沙门天": Bishamon, "月读": MoonRead, "初翎山风": YoungWind, "歌留多": Karuta,
             "灼华桃花妖": Peach, "晴思日和坊": Sunshine, "福悦座敷童子": Fortune}
EVENTS = (
    "overflow before after cast hit death speed resist redirect incoming absorb allowed "
    "active crit_bonus crit_delta discount immune control defense_ignore rescue ratio before_cast "
    "after_expire pay outgoing defense flat_defense advanced negative attack_floor end_attack gauge_immune "
    "flat_attack hit_bonus noncrit_bonus painting_ended target_ignore body_factor"
).split()


class ClassicRules:
    def __init__(self, battle):
        self.owners = tuple(
            KIT_TYPES[u.species](battle, u)
            for u in battle._units.values()
            if u.species in KIT_TYPES and any(getattr(s, "source", None) for s in u.skills)
        )
        self.by_key = {kit.k: kit for kit in self.owners}
        self.listeners = defaultdict(list)
        self.hit_group = None

    def opening(self):
        for kit in self.owners:
            self.restore_unit(kit.k)
            for name in EVENTS:
                if callback := getattr(kit, name, None):
                    self.listeners[name].append((kit, callback))

        if any(isinstance(kit, StonePrincess) for kit in self.owners):
            # Restore only the selected unit. Replaying a battle opener would pay
            # team orbs twice and could reapply marks to unrelated allies.
            battle = self.owners[0].b
            self.initial = {}
            for key in battle._original_keys:
                sources = (
                    battle._kit.cooldowns,
                    battle._kit.counters,
                    battle._kit.stances,
                    battle._kit.fields,
                    battle._kit.reserves,
                )
                local = [
                    {k: v for k, v in store.items() if (k[0] if isinstance(k, tuple) else k) == key}
                    for store in sources
                ]
                kit = self.by_key.get(key)
                keep = {"b", "f", "k", "side", "skills", "maxed", "busy"}
                kit_state = {n: v for n, v in vars(kit).items() if n not in keep} if kit else {}
                self.initial[key] = deepcopy(
                    (
                        battle._field.states[key],
                        battle._field.shields[key],
                        local,
                        kit_state,
                        battle._field.max_hp[key],
                    )
                )

    def rewind(self, key):
        if key not in self.initial:
            return
        battle = self.owners[0].b
        states, shields, local, kit_state, maximum = deepcopy(self.initial[key])
        if key in self.by_key:
            vars(self.by_key[key]).update(kit_state)
        battle._field.cap_life(key, maximum)
        battle._souls.lethal_save_used.discard(key)
        battle._field.states[key] = states
        battle._field.shields[key] = shields
        battle._field.soul_overrides.pop(key, None)
        for store, startup in zip(
            (
                battle._kit.cooldowns,
                battle._kit.counters,
                battle._kit.stances,
                battle._kit.fields,
                battle._kit.reserves,
            ),
            local,
        ):
            for token in tuple(store):
                if (token[0] if isinstance(token, tuple) else token) == key:
                    del store[token]
            store.update(startup)
        if battle._field.has_soul(key, "火灵"):
            from combat_souls import FIRE_SPIRIT_ORBS

            pool = battle._orbs[battle._units[key].side]
            pool.balance = min(pool.cap, pool.balance + FIRE_SPIRIT_ORBS)

    def restore_unit(self, key):
        kit = self.by_key.get(key)
        if kit and hasattr(kit, "opening"):
            kit.opening()

    def emit(self, name, *args):
        for kit, callback in self.listeners[name]:
            if not kit.busy:
                callback(*args)

    def total(self, name, *args):
        return sum(callback(*args) for kit, callback in self.listeners[name])

    def factor(self, name, *args):
        return prod(callback(*args) for kit, callback in self.listeners[name])

    def first(self, name, *args):
        for kit, callback in self.listeners[name]:
            if not kit.busy and (value := callback(*args)):
                return value
        return None

    def incoming(self, key, source, amount, single, indirect):
        for kit, callback in self.listeners["incoming"]:
            amount = callback(key, source, amount, single, indirect)
        return amount

    def absorb(self, key, amount, source):
        left = amount
        for kit, callback in self.listeners["absorb"]:
            if left > 0:
                left -= callback(key, left, source)
        return amount - left

    def corrupt(self, key):
        return any(isinstance(kit, Suzume) and kit.blood.get(key) for kit, _ in self.listeners["absorb"])

    def occupied(self, key):
        return self.standing(key) or any(isinstance(kit, Snow) and key in kit.corpses for kit in self.owners)

    def standing(self, key):
        kit = self.by_key.get(key)
        return isinstance(kit, Arakawa) and kit.standing

    def control(self, key, status):
        for _, callback in self.listeners["control"]:
            status = callback(key, status)
        return status
