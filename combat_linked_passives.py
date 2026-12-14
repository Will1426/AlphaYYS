"""Checks for ink, mountain and guard effects. No asset dependencies."""
from combat_classic_base import ClassicKit
from combat_kits import TimedValue


class Ink(ClassicKit):
    def enabled(self):
        return self.maxed and self.unique("墨气常萦")

    def opening(self):
        if not self.enabled() or getattr(self, "started", False):
            return
        self.started = True
        for key in self.allies():
            if self.f.units[key].unit_kind != "summon":
                bonus = self.f.max_hp[key] * .10
                self.f.max_hp[key] += bonus
                self.f.hp[key] += bonus

    def resist(self, key):
        return .20 if self.f.units[key].side == self.side and self.enabled() else 0.

    def painting_ended(self, owner):
        if owner == self.k and self.enabled() and (not self.b._open or self.b._open.key != owner):
            self.pull(owner, .30)


class Ridge(ClassicKit):
    """Base and max skill presets. Only the field bonus depends on the active skill level."""

    def __init__(self, battle, unit):
        super().__init__(battle, unit)
        self.cloud = self.rock = 0
        self.previous = {}
        self.switched = set()
        self.boosts = {}

    def passive(self):
        return self.unique("古山之神")

    def opening(self):
        if self.maxed and self.passive():
            self.cloud = self.rock = 1
        if self.maxed and "水宿山行" in self.skills and self.unique():
            self.b._kit.fields[self.k, "山行"] = TimedValue("山行", 3)

    def field(self, key):
        u = self.f.units[key]
        return (u.side == self.side and u.unit_kind != "summon" and self.live()
                and (self.k, "山行") in self.b._kit.fields)

    def flat_attack(self, key):
        if self.maxed and self.field(key):
            return min(.5 * self.u.defense, .2 * self.f.units[key].attack)
        return 0.

    def before(self, key):
        if key == self.k and self.maxed and self.passive():
            if self.b._rng.random() < .5:
                self.cloud = min(5, self.cloud + 1)
            else:
                self.rock = min(5, self.rock + 1)

    def before_cast(self, actor, skill):
        key = actor.key
        if not self.field(key):
            return
        if self.previous.get(key, skill.name) == skill.name:
            self.mark(key, "峦纹·云衣", 1, dispellable=False,
                      attack_delta=min(2 * self.u.defense, .4 * actor.attack))
            if self.passive():
                self.cloud = min(5, self.cloud + 1)
        else:
            self.switched.add(key)
        self.previous[key] = skill.name

    def after(self, actor, magic):
        key = actor.key
        self.f.states[key].pop("峦纹·云衣", None)
        if key in self.switched:
            self.switched.remove(key)
            if self.field(key) and self.f.living(key):
                self.shield(key, "峦纹·山色", 3.5 * self.u.defense, 1)
                if self.passive():
                    self.rock = min(5, self.rock + 1)

    def resist(self, key):
        return .30 if (self.side == self.f.units[key].side and self.unique("水宿山行")
                        and any(s.name == "峦纹·山色" for s in self.f.shields[key])) else 0.

    def noncrit_bonus(self, key, damage):
        if "峦纹·非暴击" in self.f.states[key]:
            return min(.03 * self.boosts.get(key, 0) * damage, 60 * self.u.defense)
        return 0.

    def cast(self, actor, skill, primary, hits, cost):
        if actor.key != self.k or skill.name != "重峦" or not self.passive():
            return
        allies = [k for k in self.allies() if self.f.units[k].unit_kind != "summon"]
        cloud, rock = self.cloud, self.rock
        self.cloud = self.rock = 0
        for k in allies:
            if rock:
                self.f.heal(k, rock * self.u.defense)
            if cloud:
                prior = self.boosts.get(k, 0) if "峦纹·非暴击" in self.f.states[k] else 0
                self.boosts[k] = min(5, cloud + prior)
                self.mark(k, "峦纹·非暴击", 2 if self.maxed else 1, dispellable=False, mark=True)
        for _ in range(rock if self.maxed else 0):
            candidates = [(k, name, st.effect.kind == "control") for k in allies
                          for name, st in self.f.states[k].items()
                          if st.effect.negative and st.effect.dispellable and not st.effect.mark]
            if not candidates:
                break
            pool = [v for v in candidates if v[2]] or candidates
            key, name, _ = self.b._rng.choice(pool)
            self.b.dispel(key, name)


class Sparrow(ClassicKit):
    def __init__(self, battle, unit):
        super().__init__(battle, unit)
        self.carrier = None
        self.stacks = 0
        self.empowered = {}

    def enabled(self):
        return self.unique("残心·雀守")

    def hit_bonus(self, key):
        return self.empowered.get(key, 0) * .20

    def transfer(self, target, layers):
        if self.carrier is not None:
            self.f.states[self.carrier].pop("雀之印", None)
        self.carrier, self.stacks = None, 0
        if target is None or not self.f.living(target):
            return
        if layers >= 5:
            if self.able():
                self.strike("雀灵·天心斩", [target], .80 if self.maxed else .60,
                            single=True, segments=5)
            return
        self.mark(target, "雀之印", 9999, kind="debuff", mark=True, dispellable=False)
        if "雀之印" in self.f.states[target]:
            self.carrier, self.stacks = target, layers

    def death(self, key):
        if self.carrier == key and self.enabled():
            self.transfer(min(self.allies(enemy=True), key=self.hp_fraction, default=None), 1)

    def own_basic(self, key):
        repeat = key == self.carrier
        if repeat and self.maxed:
            for ally in self.allies():
                if self.f.units[ally].unit_kind == "onmyoji":
                    self.pull(ally, .10)
                    level = min(3, self.empowered.get(ally, 0) + 1)
                    self.empowered[ally] = level
                    self.mark(ally, "残心·雀守", 9999, mark=True, dispellable=False,
                              attack_factor=1 + .20 * level)
        self.transfer(key, self.stacks + 1 if repeat else max(1, self.stacks))

    def cast(self, actor, skill, primary, hits, cost):
        if not self.enabled() or actor.side != self.side or primary is None or not self.f.living(primary):
            return
        if actor.key == self.k and skill.name == "天心斩":
            self.own_basic(primary)
        elif actor.unit_kind == "onmyoji" and primary == self.carrier:
            assist = (self.maxed and self.able() and skill.scope == "enemy"
                      and any(h.target == primary and h.hp_loss > 0 for h in hits))
            if getattr(skill, "kind", "") == "basic":
                self.transfer(primary, self.stacks + 1)
            if assist and self.f.living(primary) and "天心斩" in self.skills:
                self.strike("天心斩·助战", [primary], 1.25, single=True)
                if self.f.living(primary):
                    self.own_basic(primary)
