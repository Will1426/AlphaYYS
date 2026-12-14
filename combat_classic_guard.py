"""Healing, damage interception and reactions. Coefficients follow each kit's public source."""

from combat_classic_base import ClassicKit


class Firefly(ClassicKit):
    def opening(self):
        self.power = self.spent_cap = self.growth = self.seed_speed = 0
        self.seeds = {}
        if self.maxed and self.unique("渺渺一旅"):
            self.sow(self.allies())

    def sow(self, keys):
        for k in keys:
            if self.f.units[k].unit_kind != "summon":
                self.seeds[k] = 2

    def flat_defense(self, key):
        return 30 * sum(self.seeds.values()) if self.maxed and key == self.k and self.unique("渺渺一旅") else 0

    def speed(self, key):
        return self.seed_speed if key == self.k and self.maxed else 0

    def overflow(self, key, amount):
        if self.unique("渺渺一旅") and self.f.units[key].side == self.side and self.f.units[key].unit_kind != "summon":
            stored = min(amount, max(0, 18 * self.u.attack - self.spent_cap))
            self.power += stored
            self.spent_cap += stored

    def before(self, key):
        if key == self.k:
            self.spent_cap = self.seed_speed = 0
            self.seeds.clear()

    def after(self, actor, magic):
        if actor.key == self.k and self.unique("渺渺一旅"):
            self.sow(self.allies() if self.maxed else (self.k,))

    def hit(self, source, hit, single, indirect):
        k = hit.target
        if not self.seeds.get(k) or not self.unique("渺渺一旅") or hit.hp_loss <= 0 or not self.f.living(k):
            return
        if indirect:
            self.power += hit.hp_loss
            if k == self.k:
                self.growth = min(3, self.growth + 1)
        else:
            self.seeds[k] -= 1
            self.seed_speed += 8
        self.f.heal(k, self.f.effective_attack(self.u) * (0.70 if indirect else 0.35))

    def cast(self, actor, skill, selected, hits, cost):
        if actor.key == self.k and skill.name == "流光之箭":
            self.release(False, selected)

    def active(self, name, target):
        return self.release(True, target)

    def release(self, aoe, selected):
        if not self.unique():
            return ()
        hits = []
        keys = self.allies(enemy=True) if aoe else (selected,)
        keys = [k for k in keys if k and self.f.living(k)]
        cap = (3.4 + 1.2 * self.growth if aoe else 2.0) if self.maxed else (3.4 if aoe else 1.0)
        amount = min(self.power, self.u.attack * cap)
        if amount and keys:
            self.power -= amount
            hits.extend(
                self.strike("蒲公英之力", keys, 1.0, fixed=amount / len(keys), single=not aoe, no_souls=True)
            )
        if aoe and self.maxed:
            self.growth = min(3, self.growth + 1)
        if not aoe and amount and keys:
            for _ in range(min(3, int(self.power / (3.45 * self.u.attack)))):
                if self.b._rng.random() < 0.30:
                    hits.extend(
                        self.strike("蒲公英追击", keys, 1.0, fixed=amount, single=True, no_souls=True)
                    )
        return hits


class Hakuzosu(ClassicKit):
    def opening(self):
        self.shadows = {}
        self.cover = None
        self.last_break = None

    def speed(self, key):
        if "守护誓约" in self.skills and self.maxed and key == self.k and not self.f.flag(key, "seals_passive"):
            return max(0, 60 - 10 * len(self.shadows))
        return 0

    def resist(self, key):
        return self.speed(key) / 100

    def before(self, key):
        if key == self.k:
            self.shadows.clear()
        self.cover = None
        if self.able() and "狐影结界" in self.b.fields_for(self.k):
            self.cover = min(self.allies(), key=self.hp_fraction, default=None)

    def after(self, actor, magic):
        if self.unique("守护誓约") and actor.key == self.k:
            self.shadows = {k: 0.10 * self.f.max_hp[self.k] for k in self.allies() if k != self.k}

    def redirect(self, key):
        if key == self.cover and key != self.k and self.able() and "狐影结界" in self.b.fields_for(self.k):
            return self.k

    def incoming(self, key, source, amount, single, indirect):
        if (
            self.unique()
            and self.f.units[key].side == self.side
            and (single or indirect)
            and "狐影结界" in self.b.fields_for(self.k)
        ):
            return amount * (0.50 if self.maxed else 0.65)
        return amount

    def absorb(self, key, amount, source):
        if not self.unique("守护誓约") or key not in self.shadows:
            return 0
        absorbed = min(self.shadows[key], amount * (0.40 if self.maxed else 0.20))
        self.shadows[key] -= absorbed
        if self.shadows[key] <= 0:
            del self.shadows[key]
            group = self.b._classic.hit_group
            if (
                self.maxed
                and source
                and self.f.living(source)
                and self.able()
                and group is not self.last_break
            ):
                self.last_break = group
                self.strike("狐影反击", (source,), 0.1, basis="caster_max_hp", single=True)
                if self.live() and self.f.living(source):
                    from combat_effects import Status

                    self.inflict(self.k, source, Status("狐影·降暴", "debuff", 1), base_chance=1.0)
        return absorbed


class DreamFox(ClassicKit):
    def opening(self):
        self.commander_pulls = 0
        self.pulled_turn = None
        self.commander = next(
            (k for k in self.allies() if self.f.units[k].unit_kind in {"onmyoji", "hero"}), None
        )
        self.seimei = self.commander is not None and self.f.units[self.commander].species == "晴明"
        if self.maxed and self.unique():
            target = self.strongest(others=True)
            if target:
                self.guard(target)

    def guard(self, k):
        for ally in self.allies():
            self.f.states[ally].pop("守护之印", None)
        self.mark(k, "守护之印", 2, clock=self.k, mark=True, dispellable=False)

    def allowed(self, name, target):
        return (name != "斩梦刀" or self.seimei) and (name != "梦山誓" or not self.seimei)

    def active(self, name, target):
        if name == "白狐咒":
            existing = any(self.linked(k, "守护之印") for k in self.allies())
            self.f.restore(target, (self.f.max_hp[target] - self.f.hp[target]) * 0.2)
            self.guard(target)
            if self.commander in self.b._gauges:
                self.pull(self.commander, 0.50 if self.maxed and existing else 0.30)
                if self.seimei:
                    for t in list(self.b._kit.cooldowns):
                        if t[0] == self.commander:
                            self.b._kit.cooldowns.pop(t)
        elif name in ("斩梦刀", "梦山誓"):
            for k in self.allies(enemy=True):
                self.mark(k, "符咒·破", 2, kind="debuff", damage_factor=0.70, mark=True, dispellable=False)
            if name == "斩梦刀" and self.maxed:
                for k in self.allies():
                    self.f.restore(k, (self.f.max_hp[k] - self.f.hp[k]) * 0.2)
            if name == "梦山誓" and self.maxed:
                for k in self.allies():
                    self.mark(k, "符咒·生", 3, taken_factor=0.7)
                for k in self.allies(enemy=True):
                    self.mark(k, "符咒·灭", 3, kind="debuff", taken_factor=1.3)

    def before(self, key):
        if key == self.commander:
            self.commander_pulls = 0
        if self.unique() and "符咒·破" in self.f.states[key]:
            self.strike("符咒·破", (key,), 0.08, basis="caster_max_hp", indirect=True, single=True, cap=16)

    def incoming(self, key, source, amount, single, indirect):
        if (
            self.maxed
            and self.live()
            and self.linked(key, "守护之印")
            and self.b._open
            and self.b._open.key == key
        ):
            return 0.0
        return amount

    def hit(self, source, hit, single, indirect):
        if (
            self.maxed
            and self.unique()
            and self.linked(hit.target, "守护之印")
            and source
            and self.f.living(source)
        ):
            self.mark(source, "符咒·破", 2, kind="debuff", damage_factor=0.7, mark=True, dispellable=False)
            if (
                self.seimei
                and self.commander in self.b._gauges
                and self.commander_pulls < 3
                and self.pulled_turn is not self.b._open
            ):
                self.pulled_turn = self.b._open
                self.commander_pulls += 1
                self.pull(self.commander, 0.10)

    def cast(self, actor, skill, selected, hits, cost):
        if actor.key == self.commander and getattr(skill, "kind", "") == "active" and self.unique():
            for k in self.allies():
                if self.linked(k, "守护之印"):
                    self.f.restore(k, (self.f.max_hp[k] - self.f.hp[k]) * 0.2)
                    if self.seimei:
                        self.pull(k, 0.4)
            if self.seimei and self.maxed:
                self.strike(
                    "斩梦刀", self.allies(enemy=True), 0.30, basis="caster_max_hp", indirect=True, cap=16
                )
                self.active("斩梦刀", None)


class Taki(ClassicKit):
    def opening(self):
        self.vigil = 4 if self.maxed else 0
        self.cover = None
        self.renew()

    def renew(self):
        if self.vigil and self.unique() and not any(s.name == "泷之契" for s in self.f.shields[self.k]):
            self.vigil -= 1
            self.shield(self.k, "泷之契", self.u.hp * (0.15 if self.maxed else 0.1))

    def crit_bonus(self, attacker, target):
        if (
            self.unique()
            and self.f.units[target].side == self.side
            and self.f.units[attacker].unit_kind != "monster"
        ):
            return -min(0.4 * self.vigil, 0.8 * self.f.units[attacker].crit_damage)
        return 0.0

    def active(self, name, target):
        if name == "涛泷之佑":
            self.vigil = min(4, self.vigil + 1 + int(self.u.crit / (0.4 if self.maxed else 0.5)))
            self.renew()
        elif name == "泷之决荡":
            for ally in self.allies():
                self.f.states[ally].pop("护航", None)
            self.mark(target, "护航", 2, clock=self.k, mark=True, dispellable=False)
            return self.surge()

    def surge(self):
        return self.strike(
            "决荡时刻",
            self.allies(enemy=True),
            1.5 * (1 + self.vigil if self.maxed else 1),
            basis="caster_initial_defense",
            true=True,
            no_souls=True,
            no_passive=self.maxed,
        )

    def discount(self, k):
        return (2 if self.maxed else 1) if self.unique() and self.linked(k, "护航") else 0

    def cast(self, actor, skill, selected, hits, cost):
        if self.unique() and self.linked(actor.key, "护航"):
            if self.maxed:
                self.pull(self.k, 0.15)
            if not cost and self.able():
                self.surge()

    def hit(self, source, hit, single, indirect):
        if hit.target == self.k:
            self.renew()


class Magatsu(ClassicKit):
    def opening(self):
        self.layers = 7
        self.last = None
        self.curse = None
        self.echo = False

    def use(self, n):
        old = self.layers
        self.layers = max(0, old - n)
        if old and not self.layers:
            self.f.restore(self.k, 0.25 * self.f.max_hp[self.k])
            self.pull(self.k, 0.5)

    def resist(self, key):
        return 1.0 if key == self.k and not self.layers else 0.0

    def immune(self, key, status):
        return self.unique() and self.maxed and key == self.k and self.layers > 3 and status.kind == "control"

    def allowed(self, name, target):
        return (name != "祸咒" or self.layers == 0) and (name != "祷言" or self.layers > 0)

    def pray(self, target, own):
        if not self.layers or not self.f.living(target):
            return
        self.use(2 if own else 1)
        self.shield(target, "祷言", self.f.max_hp[self.k] * (0.2 if own else 0.1), 2)
        if self.maxed:
            for k in self.allies():
                self.mark(k, "祷言·增伤", 2, damage_factor=1.4)

    def crit_bonus(self, attacker, target):
        return (
            0.27
            if self.maxed
            and self.unique()
            and self.layers
            and self.f.units[attacker].side == self.side
            and self.b.shield_of(attacker) > 0
            else 0.0
        )

    def active(self, name, target):
        if name == "祷言":
            self.pray(target, True)
        if name == "祸咒":
            self.curse = target
            if self.f.living(target):
                self.mark(target, "咒蚀", 1, clock=self.k, kind="debuff", mark=True, dispellable=False)
            for k in (*self.allies(), *self.allies(enemy=True)):
                self.lose_life(k, min(0.1 * self.f.max_hp[k], 9 * self.u.attack))

    def before(self, k):
        if k == self.k:
            self.echo = False

    def hit(self, source, hit, single, indirect):
        k = hit.target
        if not self.unique() or not self.f.living(k) or self.f.units[k].side != self.side:
            return
        if k == self.k and hit.damage and single and not indirect and self.layers:
            self.use(1)
            self.strike(
                "咒纱",
                self.allies(enemy=True),
                1.0,
                fixed=hit.damage * 0.45,
                true=True,
                no_souls=True,
                no_passive=True,
            )
        if (
            self.maxed
            and self.layers
            and hit.hp_loss > 0.10 * self.f.max_hp[k]
            and self.last is not self.b._open
            and self.f.units[k].unit_kind != "summon"
        ):
            self.last = self.b._open
            self.pray(k, False)
        if k == self.k and self.curse and self.linked(self.curse, "咒蚀") and hit.hp_loss:
            self.strike(
                "咒蚀", (self.curse,), 1.0, fixed=hit.hp_loss, true=True, no_souls=True, no_passive=True
            )
        if (
            k == self.k
            and self.maxed
            and self.layers == 0
            and not self.echo
            and source
            and self.f.units[source].side != self.side
        ):
            self.echo = True
            self.strike(
                "祸咒·反击",
                self.allies(enemy=True),
                0.10,
                basis="caster_max_hp",
                ignore_target=True,
                no_passive=True,
                cap=9,
            )
