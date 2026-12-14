"""Marks and active/passive pressure on the orb bar and action rail."""

from collections import Counter

from combat_classic_base import ClassicKit
from combat_effects import Status
from combat_kits import TimedValue


class Menreiki(ClassicKit):
    def opening(self):
        self.masks = 0
        self.black = False
        self.eye = None
        self.recorded = 0.0
        self.last_masks = 0

    def ignite(self):
        if self.eye and self.f.living(self.eye):
            self.f.states[self.eye].pop("一线目", None)
            if self.recorded:
                self.strike("一线目·引燃", (self.eye,), 1.0, fixed=self.recorded, single=True, indirect=True)
        self.eye = None
        self.recorded = 0.0

    def enter(self):
        self.ignite()
        self.black = True
        self.cleanse(self.k)
        if self.f.living(self.k):
            self.f.restore(self.k, self.f.max_hp[self.k])
        else:
            # Entering 黑光 from lethal damage is a rescue, not a heal on a corpse.
            self.f.hp[self.k] = self.f.max_hp[self.k]

    def allowed(self, name, target):
        if name == "表里之相":
            return not self.black and self.masks >= 4
        if name == "梦虚空境":
            return not self.black
        return name != "轮回一息" or self.black

    def active(self, name, target):
        if name == "梦虚空境":
            repeat = target == self.eye
            self.ignite()
            if not self.f.living(target):
                return
            self.eye = target
            self.mark(target, "一线目", 3, kind="debuff", mark=True, defense_factor=0.8, dispellable=False)
            if repeat and self.maxed:
                self.mark(
                    target, "一线目·封", 1, kind="debuff", clock=self.k, seals_passive=True, dispellable=False
                )
        if name == "表里之相":
            self.enter()
            if self.maxed:
                self.b.grant_turn(self.k)
        if name == "轮回一息":
            hits = []
            for _ in range(1 + (self.masks if self.maxed else 0)):
                if not self.f.living(target):
                    target = min(self.allies(enemy=True), key=self.b.hp_of, default=None)
                if target is None:
                    break
                hits.extend(self.strike(name, (target,), 0.63, indirect=True, single=True))
            return hits

    def before(self, key):
        if key == self.k and self.eye and self.maxed:
            self.recorded += 1.31 * self.f.effective_attack(self.u)

    def after(self, actor, magic):
        if self.maxed and self.unique() and actor.key == self.k:
            if self.masks == self.last_masks:
                self.masks = min(7, self.masks + 1)
            self.last_masks = self.masks

    def after_expire(self, key, expired):
        if key == self.eye and "一线目" in expired:
            self.ignite()

    def death(self, key):
        if self.unique() and self.f.units[key].unit_kind != "summon":
            self.masks = min(7, self.masks + 1)

    def defense_ignore(self, actor):
        return self.masks * 50 + 200 * int(self.black) if actor == self.k else 0.0

    def speed(self, k):
        return (
            5 * self.masks
            if self.maxed and self.black and self.unique() and self.f.units[k].side == self.side
            else 0
        )

    def hit(self, source, h, single, indirect):
        if not self.live() or not source:
            return
        if (
            self.maxed
            and self.eye
            and self.f.units[source].side == self.side
            and self.f.units[h.target].side != self.side
        ):
            self.recorded += 0.20 * h.damage
        if source == self.k and self.black:
            self.f.heal(self.k, 0.15 * h.hp_loss)

    def incoming(self, k, source, amount, single, indirect):
        if self.maxed and self.eye and k == self.k:
            self.recorded += 0.3 * amount
            return 0.7 * amount
        return amount

    def rescue(self, key):
        if key == self.k and not self.black and not self.f.flag(key, "seals_passive"):
            self.enter()
            return self.f.hp[key]
        return 0.0


class DaiEnma(ClassicKit):
    def opening(self):
        self.book = None
        self.used = 0
        self.eyes = Counter()

    def eye(self, k, n):
        if not self.live() or not self.f.living(k):
            return
        chance = self.f.application_chance(self.k, k, Status("阎魔之目", "debuff", 1), 0.6)
        if chance is None or self.b._rng.random() >= chance:
            return
        self.eyes[k] += n
        if self.eyes[k] >= 3:
            self.eyes[k] = 0
            self.mark(k, "恶灵刑期", 1, kind="debuff", mark=True, dispellable=False)

    def active(self, name, target):
        if name == "安魂鬼域" and self.unique():
            for k in self.allies(enemy=True):
                self.eye(k, 2)
            if self.maxed and self.f.living(target) and "变形" not in self.f.states[target]:
                chance = self.f.application_chance(self.k, target, Status("阎魔之目", "debuff", 1), 1.0)
                if chance is not None and self.b._rng.random() < chance:
                    self.eyes[target] += 1
                    if self.eyes[target] >= 3:
                        self.eyes[target] = 0
                        self.mark(target, "恶灵刑期", 1, kind="debuff", mark=True, dispellable=False)

    def cast(self, actor, skill, target, hits, cost):
        if actor.key == self.k and self.maxed and skill.name == "亡者裁决":
            self.eye(target, 1)

    def allowed(self, name, target):
        return True

    def before(self, k):
        if self.unique() and "恶灵刑期" in self.f.states[k]:
            for s in self.f.units[k].skills:
                if getattr(s, "kind", None) == "active":
                    self.b._kit.cooldowns.setdefault((k, s.name), TimedValue(s.name, 1))

    def after(self, actor, magic):
        if not self.unique("轮回之簿"):
            return
        if actor.key == self.k:
            self.book = sum(
                self.f.max_hp[k]
                for k in self.b._original_keys
                if self.f.units[k].side == self.side and self.f.units[k].unit_kind != "summon"
            ) * (0.3 if self.maxed else 0.4)
        elif (
            actor.side != self.side
            and self.maxed
            and not any("恶灵刑期" in self.f.states[k] for k in self.allies(enemy=True))
        ):
            self.eye(actor.key, 1)

    def hit(self, source, h, single, indirect):
        if (
            not source
            or self.f.units[h.target].side != self.side
            or self.f.units[h.target].unit_kind == "summon"
            or not self.unique("轮回之簿")
            or self.used >= 5
        ):
            return
        if self.book is not None:
            self.book -= h.hp_loss
        if not ((self.book is not None and self.book <= 0) or h.hp_after == 0):
            return
        self.book = None
        self.used += 1
        if not self.able():
            self.cleanse(self.k, controls=True)
            self.pull(self.k, 0.30)
        elif self.f.living(source) and self.f.units[source].side != self.side:
            self.strike("安魂鬼域", (source,), 2.56 if self.maxed else 2.32, single=True)
            if self.f.living(source):
                self.inflict(
                    self.k,
                    source,
                    Status("变形", "control", 1, blocks_action=True, dispellable=False),
                    base_chance=0.7,
                )
                self.active("安魂鬼域", source)


class Kamaitachi(ClassicKit):
    def after(self, actor, magic):
        if (
            actor.key == self.k
            and "人多势众" in self.skills
            and self.live()
            and not self.f.flag(self.k, "seals_passive")
            and self.b._rng.random() < (0.30 if self.maxed else 0.10)
        ):
            self.b.grant_turn(self.k)

    def cast(self, actor, skill, selected, hits, cost):
        if actor.key == self.k and skill.name == "胖揍" and self.f.living(selected):
            status = self.b._rng.choice(
                (
                    Status("胖揍·破甲", "debuff", 2, defense_factor=0.7),
                    Status("眩晕", "control", 1, blocks_action=True),
                    Status("胖揍·失血", "debuff", 2),
                )
            )
            self.inflict(self.k, selected, status, base_chance=0.2)

    def before(self, k):
        if "胖揍·失血" in self.f.states[k] and self.live():
            self.strike("胖揍·失血", (k,), 0.05, basis="target_max_hp", indirect=True, single=True)


class Kotodama(ClassicKit):
    def opening(self):
        self.ink = 3 if self.maxed else 0
        self.false_fire = 0
        self.first = True
        self.reduction = 1.0

    def immune(self, key, status):
        return "语罪" in self.skills and key == self.k and status.silences and not self.f.flag(key, "seals_passive")

    def resist(self, key):
        return 0.08 * self.ink if key == self.k and self.unique("语罪") else 0.0

    def incoming(self, key, source, amount, single, indirect):
        return amount * (1 - 0.06 * self.ink) if key == self.k and self.unique("语罪") else amount

    def give(self):
        foes = self.allies(enemy=True)
        if not foes:
            return
        enemy = self.f.units[foes[0]].side
        requested = min(5 - self.false_fire, 2 + int(self.first))
        self.first = False
        infected = min(requested, max(0, self.b.orbs_for(enemy) - self.false_fire))
        self.false_fire += requested
        self.change_orbs(requested - infected, enemy)
        if requested > infected:
            k = max(
                (k for k in foes if k in self.b._gauges and self.f.units[k].unit_kind != "summon"),
                key=self.b.gauge_of,
                default=None,
            )
            if k:
                self.strike("义火侵染", (k,), 0.8, single=True)
                if self.f.living(k):
                    self.inflict(
                        self.k, k, Status("沉默", "control", 1, silences=True), base_chance=1.0
                    )

    def grow(self, n):
        self.ink = min(8, self.ink + n)
        if self.ink == 8 and self.able():
            self.ink = 0
            self.strike("言现", self.allies(enemy=True), 1.15 if self.maxed else 0.87)
            if self.maxed:
                self.shield(self.k, "言盾", 0.14 * self.f.max_hp[self.k], 2)
            self.give()

    def active(self, name, target):
        if self.unique():
            self.give()

    def pay(self, actor, cost):
        self.reduction = 1.0
        if actor.side == self.side or not cost or not self.unique():
            return False
        spent = min(cost, self.false_fire)
        self.false_fire -= spent
        if spent == cost:
            return True
        if self.maxed and spent:
            self.reduction = max(0.0, 1 - 0.3 * spent)
            for _ in range(spent):
                self.inflict(
                    self.k, actor.key, Status("沉默", "control", 1, silences=True), base_chance=0.4
                )
        return False

    def outgoing(self, actor):
        return self.reduction if self.f.units[actor].side != self.side else 1.0

    def after(self, actor, magic):
        self.reduction = 1.0
        if actor.side != self.side and actor.unit_kind != "summon" and self.unique("语罪"):
            if self.false_fire and self.f.living(actor.key):
                self.strike("义火", (actor.key,), 0.30 * self.false_fire, single=True)
            self.grow(1)


class Momiji(ClassicKit):
    def opening(self):
        self.forest = 2 if self.maxed else 0
        self.ashes = Counter()
        self.ward_turn = self.debuff_turn = None

    def add(self, k):
        if not self.f.living(k):
            return
        if self.ashes[k] == 5:
            self.mark(k, "红蚀", 2, kind="debuff", mark=True, dispellable=False)
        self.ashes[k] = min(5, self.ashes[k] + 1)
        n = self.ashes[k]
        self.mark(
            k,
            "叶烬",
            2,
            kind="debuff",
            attack_factor=1 - 0.1 * n if self.maxed else 1,
            defense_factor=1 - 0.1 * n if self.maxed else 1,
        )

    def allowed(self, name, target):
        return not (name == "乌翎" and self.forest or name == "叶刃" and not self.forest)

    def active(self, name, target):
        if name == "枫起之舞":
            self.forest = 2
            return
        return self.blades(target)

    def blades(self, target, *, starfire=False):
        hits = []
        current = target
        for _ in range(4 if self.maxed else 2):
            eroded = "红蚀" in self.f.states[current]
            hits.extend(
                self.strike("叶刃", (current,), 1.0 if self.maxed else 0.75, single=True, starfire=starfire)
            )
            if eroded:
                self.strike("红蚀", (current,), 0.8, indirect=True, single=True, no_souls=True)
            if self.unique():
                self.add(current)
            other = [k for k in self.allies(enemy=True) if k != current]
            if not other:
                break
            current = max(other, key=lambda k: self.ashes[k])
        if self.b._open and self.b._open.key == self.k and not self.b._turns.outside:
            self.forest = max(0, self.forest - 1)
        return hits

    def flat_defense(self, key):
        return (
            100 if self.maxed and self.forest and self.unique() and self.f.units[key].side == self.side else 0
        )

    def defense_ignore(self, key):
        return 200 if key == self.k and self.maxed and self.forest else 0

    def crit_delta(self, source, target):
        return -0.20 * self.ashes[source] if target == self.k and self.maxed and self.unique("经霜") else 0.0

    def advanced(self, key, amount):
        if self.unique("经霜") and self.maxed and self.f.units[key].side != self.side and amount >= 0.30:
            self.add(key)

    def negative(self, source, target):
        if (
            self.maxed
            and self.unique("经霜")
            and self.f.units[target].side == self.side
            and self.f.units[source].side != self.side
            and self.debuff_turn is not self.b._open
        ):
            self.debuff_turn = self.b._open
            self.add(source)

    def before(self, k):
        if self.unique() and self.ashes[k] and "叶烬" in self.f.states[k]:
            self.strike("叶烬", (k,), 0.1 * self.ashes[k], single=True, indirect=True)

    def after(self, actor, magic):
        k = actor.key
        if self.ashes[k]:
            self.ashes[k] -= 1
            if not self.ashes[k]:
                self.f.states[k].pop("叶烬", None)
            elif "叶烬" in self.f.states[k]:
                from dataclasses import replace

                old = self.f.states[k]["叶烬"]
                old.effect = replace(
                    old.effect,
                    attack_factor=1 - 0.1 * self.ashes[k] if self.maxed else 1,
                    defense_factor=1 - 0.1 * self.ashes[k] if self.maxed else 1,
                )
                old.turns = 2

    def hit(self, source, h, single, indirect):
        if self.unique("经霜") and h.damage and source and self.f.units[source].side != self.f.units[h.target].side:
            if source == self.k:
                if "红蚀" in self.f.states[h.target] and not indirect:
                    self.strike("红蚀", (h.target,), 0.8, indirect=True, single=True, no_souls=True)
                self.add(h.target)
            if (
                self.forest
                and self.f.units[h.target].side == self.side
                and self.ward_turn is not self.b._open
            ):
                self.ward_turn = self.b._open
                self.add(source)

    def incoming(self, k, source, amount, single, indirect):
        if self.unique("经霜") and self.ashes[k] and indirect:
            amount *= 1 + (0.10 if self.maxed else 0.05) * self.ashes[k]
        if k == self.k and self.forest:
            amount *= (1.10 if self.maxed else 1.20) if indirect else (0.70 if self.maxed else 0.80)
        return amount
