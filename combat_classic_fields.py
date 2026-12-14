"""Source-timed fields, resource marks and the stone body's four stored lives."""

from combat_classic_base import ClassicKit
from combat_kits import TimedValue

FIRE = frozenset(
    "炼狱茨木童子 烬天玉藻前 鬼王酒吞童子 浮世青行灯 缚骨清姬 大夜摩天阎魔 心狩鬼女红叶 福悦座敷童子 云间不见岳 天火命铃彦姬 阎魔 茨木童子 青行灯 玉藻前 不知火 阿修罗 食灵 铃彦姬 闻人翊悬 平将门 思金神 鬼使白 凤凰火 清姬 座敷童子 狸猫 武士之灵 古笼火 百羽凤凰火".split()
)


class Omoikane(ClassicKit):
    def opening(self):
        self.faith = 0
        self.magic = False
        if self.maxed and self.unique() and (k := self.strongest()):
            self.active("智火长明", k)

    def grow(self, n):
        self.faith += n
        if self.faith < 12:
            return
        self.faith = 0
        for k in self.allies():
            self.shield(k, "信仰", self.f.max_hp[self.k] * 0.16, 2)
        holders = [k for k in self.allies() if "智识之火" in self.f.states[k] and k in self.b._gauges]
        if self.maxed and holders:
            self.b.grant_turn(max(holders, key=lambda k: self.f.effective_attack(self.f.units[k])))

    def active(self, name, target):
        if name == "智火长明":
            lost = 0.24 * self.f.hp[self.k]
            self.lose_life(self.k, lost)
            self.mark(target, "智识之火", 1, dispellable=False, mark=True)
            # This mark has no duration in the text.
            self.f.states[target]["智识之火"].turns = None
            if self.maxed:
                self.shield(self.k, "智火长明", lost)
                self.change_orbs(3)

    def crit_bonus(self, attacker, target):
        return (
            (0.6 if self.maxed else 0.3)
            if self.unique()
            and self.f.units[attacker].side == self.side
            and "智识之火" in self.f.states[attacker]
            else 0.0
        )

    def cast(self, actor, skill, selected, hits, cost):
        if not self.unique('警醒') or actor.side != self.side:
            return
        if actor.key == self.k and skill.name == "焰途" and self.maxed:
            self.grow(1)
        if getattr(skill, "kind", "") != "active":
            return
        self.magic = True
        if ("智识之火" in self.f.states[actor.key] or actor.species in FIRE) and any(
            "智识之火" in self.f.states[k] for k in self.allies()
        ):
            dealt = {}
            for h in hits[:40]:
                left = 24 * self.u.attack - dealt.get(h.target, 0.0)
                amount = min(left, h.damage * (0.20 if self.maxed else 0.12))
                if amount > 0 and self.f.living(h.target):
                    self.strike("启蒙", (h.target,), 1.0, fixed=amount, single=True)
                    dealt[h.target] = dealt.get(h.target, 0.0) + amount

    def after(self, actor, magic):
        if self.unique("警醒") and self.maxed and not self.magic:
            self.grow(1)
        self.magic = False


class StonePrincess(ClassicKit):
    def opening(self):
        self.flowers = 4
        self.peaks = [0.0, 0.0, 0.0, 0.0]
        self.initial_max = self.f.max_hp[self.k]
        if self.unique():
            # Four quarters of the original life, not four full-sized health bars.
            self.f.max_hp[self.k] = self.f.hp[self.k] = self.initial_max * 0.25
            for k in self.allies():
                self.root(k)

    def root(self, key):
        self.shield(key, "磐根之佑", self.u.attack * 0.24)

    def before(self, key):
        if not self.unique():
            return
        if self.f.units[key].side == self.side:
            self.root(key)
        if key == self.k and self.maxed:
            cd, crit = self.b._caster_crit(self.u)
            current = (cd, 0.20 * self.flowers, self.f.effective_attack(self.u), crit)
            for i in range(self.flowers):
                self.peaks[i] = max(self.peaks[i], current[i])

    def floor(self, i):
        return self.peaks[i] if getattr(self, "flowers", 0) > i and self.maxed and self.unique() else 0.0

    def rescue(self, key):
        if key != self.k or self.flowers <= 1 or self.f.flag(key, "seals_passive"):
            return 0.0
        self.flowers -= 1
        self.f.hp[key] = self.initial_max * 0.25
        return self.f.hp[key]

    def allowed(self, name, target):
        return name != "磐长纪" or (
            target in self.f.units
            and self.f.units[target].species != "石长姬"
            and self.f.units[target].unit_kind == "shikigami"
        )

    def active(self, name, target):
        if name == "磐长纪":
            self.b._classic.rewind(target)
        elif name == "永恒回响":
            n = sum(any(s.name == "磐根之佑" for s in self.f.shields[k]) for k in self.allies())
            for k in self.allies():
                if k != self.k and n:
                    self.mark(k, "磐根·鼓舞", 1, damage_factor=1 + 0.02 * n)

    def ratio(self, actor, name):
        return (
            max(0.20 * self.flowers, self.floor(1))
            if actor == self.k and self.unique() and name in ("永恒回响", "叩岩")
            else 0.0
        )


class Mountain(ClassicKit):
    def opening(self):
        self.cores = 0
        self.roast = {}
        if self.maxed and self.unique():
            self.b._kit.fields[self.k, "御神火界"] = TimedValue("御神火界", 3)
            self.active("炎崖", None)

    def roast_target(self, k, n):
        self.roast[k] = min(5, self.roast.get(k, 0) + n)

    def add(self, n):
        for _ in range(n):
            allies = [k for k in self.allies() if self.f.units[k].unit_kind != "summon"]
            if allies:
                self.f.heal(min(allies, key=self.hp_fraction), 2 * self.u.defense)
            self.cores += 1
            if self.cores == 8:
                self.cores = 0
                self.strike(
                    "崩山炙落", self.allies(enemy=True), 6, basis="caster_defense", segments=3, cap=20
                )
                for k in self.allies(enemy=True):
                    self.roast_target(k, 5)

    def active(self, name, target):
        if name == "炎崖" and self.maxed:
            for k in self.allies(enemy=True):
                self.roast_target(k, 3)
        if name == "归山之路":
            self.add(2)
            if self.maxed:
                for k in self.allies():
                    self.mark(
                        k,
                        "归山之路",
                        2,
                        defense_delta=0.25 * self.u.defense,
                        attack_delta=min(1.6 * self.u.defense, 0.25 * self.f.units[k].attack),
                    )

    def discount(self, k):
        return int(
            self.maxed
            and self.unique()
            and self.f.units[k].side == self.side
            and self.f.units[k].species in FIRE
            and "御神火界" in self.b.fields_for(self.k)
        )

    def before_cast(self, actor, skill):
        if (
            self.unique()
            and "御神火界" in self.b.fields_for(self.k)
            and actor.side == self.side
            and getattr(skill, "kind", "") == "active"
        ):
            self.mark(actor.key, "御神火界", 1, damage_factor=1.25 if self.maxed else 1.15)
            if actor.species in FIRE:
                self.add(1)

    def after(self, actor, magic):
        if self.unique() and "御神火界" in self.b.fields_for(self.k):
            self.roast_target(actor.key, 1)

    def hit(self, source, h, single, indirect):
        if (
            self.unique()
            and source
            and self.f.units[source].side == self.side
            and self.f.units[source].species in FIRE
            and self.roast.get(h.target, 0)
            and h.damage
        ):
            self.roast[h.target] -= 1
            self.strike("炙烤", (h.target,), 3, basis="caster_defense", cap=20, single=True)

    def incoming(self, k, source, amount, single, indirect):
        return (
            amount * 1.16
            if self.unique() and source and self.f.units[source].species in FIRE and self.roast.get(k, 0)
            else amount
        )


class Moon(ClassicKit):
    def opening(self):
        self.light = 3
        self.glow = 0
        if self.maxed and self.unique("绮罗舞"):
            self.advance(4)

    def advance(self, n):
        pool = self.b._orbs[self.side]
        pool.progress += n
        while pool.progress >= 5:
            pool.progress -= 5
            overflow = max(0, pool.balance + pool.next_payout - pool.cap)
            self.change_orbs(pool.next_payout)
            pool.next_payout = min(5, pool.next_payout + 1)
            if overflow and self.able():
                self.gain(overflow)

    def gain(self, n):
        self.glow = min(10, self.glow + n)
        for k in self.allies():
            self.mark(
                k,
                "照君",
                1,
                attack_factor=1 + self.glow * (0.10 if self.maxed else 0.05),
                speed_delta=3 * self.glow if self.maxed else 0,
                mark=True,
                dispellable=False,
            )
            self.f.states[k]["照君"].turns = None

    def before(self, k):
        if (
            self.maxed
            and self.unique("绮罗舞")
            and self.f.units[k].side == self.side
            and self.b.orbs_for(self.side) < 3
            and self.light
        ):
            self.light -= 1
            self.advance(1)

    def after(self, actor, magic):
        if self.unique("绮罗舞") and actor.key == self.k:
            self.advance(3)
            self.gain(2)
            self.light = 3

    def cast(self, actor, skill, selected, hits, cost):
        if actor.key == self.k and skill.name == "流明" and self.maxed and self.b._rng.random() < 0.50:
            pool = self.b._orbs[self.f.units[selected].side]
            pool.progress = max(0, pool.progress - 1)

    def active(self, name, target):
        for k in self.allies():
            if self.f.units[k].unit_kind != "summon":
                self.mark(k, "集落光", 1, mark=True, dispellable=False)

    def after_expire(self, key, expired):
        if self.maxed and self.unique() and "集落光" in expired:
            self.cleanse(key, one=True)
            self.mark(key, "集落光·余辉", 2, attack_factor=1.3, speed_delta=30)


class Whale(ClassicKit):
    def opening(self):
        self.ocean = {}
        self.whales = []
        self.bless(self.k, permanent=True)
        if self.maxed and self.unique():
            self.b._kit.fields[self.k, "永生之海"] = TimedValue("永生之海", 2)

    def bless(self, k, permanent=False):
        self.mark(k, "汐流祝福", 2 if self.maxed else 1, clock=self.k, mark=True, dispellable=False)
        if permanent:
            self.f.states[k]["汐流祝福"].turns = None

    def active(self, name, target):
        if name == "鲛人歌":
            self.bless(target)
        elif name == "鲸息洄梦":
            if "永生之海" in self.b.fields_for(self.k):
                self.summon_whale("极昼鲸")
            self.b._kit.fields[self.k, "永生之海"] = TimedValue("永生之海", 2)

    def discount(self, k):
        return int(
            self.unique() and self.f.units[k].side == self.side and "永生之海" in self.b.fields_for(self.k)
        )

    def control(self, key, status):
        if (
            self.unique()
            and self.linked(key, "汐流祝福")
            and status.kind == "control"
            and status.name not in ("冰眠", "霜冻")
        ):
            from combat_effects import Status

            return Status("冰眠", "control", 1, blocks_action=True, dispellable=False)
        return status

    def before(self, k):
        if self.linked(k, "汐流祝福"):
            self.f.states[k].pop("冰眠", None)

    def hit(self, source, h, single, indirect):
        k = h.target
        if self.maxed and self.unique() and self.linked(k, "汐流祝福") and self.f.living(k):
            if "冰眠" in self.f.states[k] and h.hp_loss:
                self.shield(k, "冰眠", h.hp_loss, 1)
            if self.hp_fraction(k) < 0.8:
                self.mark(k, "冰眠", 1, kind="control", blocks_action=True, dispellable=False)
        if (
            self.unique()
            and "永生之海" in self.b.fields_for(self.k)
            and source
            and self.f.units[source].side == self.side
            and self.f.units[k].side != self.side
            and self.f.units[k].unit_kind != "summon"
            and h.damage
        ):
            store = self.ocean.setdefault(k, [])
            if len(store) < 9:
                store.append(min(50 * self.u.attack, h.damage * (0.3 if self.maxed else 0.2)))

    def death(self, key):
        if self.linked(key, "汐流祝福"):
            self.summon_whale("永夜鲸")

    def summon_whale(self, name):
        if sum(w[0] == name for w in self.whales) < 2:
            self.whales.append([name, 2 if self.maxed else 1, 0])

    def after(self, actor, magic):
        # Only the documented 10% advance is known. No invented natural summon speed.
        if (
            actor.side == self.side
            or actor.unit_kind == "summon"
            or "永生之海" not in self.b.fields_for(self.k)
            or not self.maxed
        ):
            return
        for whale in tuple(self.whales):
            whale[2] += 1
            if whale[2] < 10:
                continue
            whale[2] = 0
            if whale[0] == "永夜鲸":
                self.change_orbs(1)
                for k in self.allies():
                    self.shield(k, "永夜鲸", 0.98 * self.f.effective_attack(self.u))
            else:
                for k in sorted(self.allies(enemy=True), key=self.b.hp_of)[:3]:
                    store = self.ocean.setdefault(k, [])
                    if len(store) < 9:
                        store.append(1.58 * self.f.effective_attack(self.u))
                for k, values in tuple(self.ocean.items()):
                    if values and self.f.living(k):
                        self.strike("海凝", (k,), 1.0, fixed=sum(values), indirect=True)
                self.ocean.clear()
            whale[1] -= 1
            if not whale[1]:
                self.whales.remove(whale)
