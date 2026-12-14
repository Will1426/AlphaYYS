"""Death, resurrection, possession and soul transfer in the November 2026 duel catalogue."""

from combat_classic_base import ClassicKit
from combat_effects import Status


class Seimei(ClassicKit):
    def talismans(self):
        for enemy, names in ((False, ("符咒·生",)), (True, ("符咒·乱", "符咒·灭"))):
            for k in self.allies(enemy=enemy):
                marks = tuple(n for n in names if n in self.f.states[k])
                if marks:
                    yield k, enemy, marks

    def allowed(self, name, target):
        return name != "言灵·一式" or any(self.talismans())

    def active(self, name, target):
        if name == "言灵·缚":
            vulnerability = 1.4 if self.maxed else 1.1
            old = self.f.states[target].get("符咒·灭")
            if not old or old.effect.taken_factor <= vulnerability:
                if self.inflict(self.k, target, Status("言灵·缚", "debuff", 2,
                                taken_factor=vulnerability), base_chance=1.) == "applied":
                    self.f.states[target].pop("符咒·灭", None)
            cage = Status("言灵·缚·束缚", "control", 2, dispellable=False)
            if self.inflict(self.k, target, cage, base_chance=.5) == "applied":
                self.f.cages[target] = self.f.max_hp[self.k] * (.10 if self.maxed else .05)
            return ()
        if name != "言灵·一式":
            return ()
        hits = []
        for k, enemy, marks in list(self.talismans()):
            if not self.live() or not self.f.living(k):
                continue
            ratio = .1 * len(marks)
            if enemy:
                hits.extend(self.strike(name, (k,), ratio, true=True,
                                        fixed=ratio*self.f.effective_attack(self.u)))
            else:
                self.f.heal(k, ratio*self.f.max_hp[k])
            for mark in marks:
                self.f.states[k].pop(mark, None)
        return hits


class ThreeTails(ClassicKit):
    def enabled(self):
        return "诱惑" in self.skills and self.live() and not self.f.flag(self.k, "seals_passive")

    def outgoing(self, source):
        if source == self.k and self.maxed and self.enabled() and abs(self.f.max_hp[self.k]-self.f.hp[self.k]) < 1:
            return 1.15
        return 1.

    def hit(self, source, hit, single, indirect):
        if source != self.k or hit.hp_loss <= 0 or not self.enabled():
            return
        if self.maxed or self.b._rng.random() < .50:
            self.f.shift_life(self.k, hit.hp_loss * (.40 if self.maxed else .20) * self.f.healing_multiplier)


class IronRat(ClassicKit):
    def hit(self, source, hit, single, indirect):
        if (hit.target == self.k and hit.hp_loss > 0 and self.live() and "横财护身" in self.skills
                and not self.f.flag(self.k, "seals_passive") and source != self.k):
            self.inflict(self.k, source, Status("收买", "debuff", 2, attack_factor=.8), base_chance=.4)


class OneEye(ClassicKit):
    def hit(self, source, hit, single, indirect):
        if (hit.target != self.k or hit.hp_loss <= 0 or not self.live() or "金刚经" not in self.skills
                or self.f.flag(self.k, "seals_passive")):
            return
        bonus = .20 if self.maxed else .10
        for key in self.allies():
            self.mark(key, "金刚经", 1, clock=self.k, dispellable=False,
                      resist_delta=bonus, reflect_rate=bonus)

    def before(self, key):
        if key == self.k:
            for target in self.f.states:
                if self.linked(target,"金刚经"):
                    self.f.states[target].pop("金刚经")


class Arakawa(ClassicKit):
    def opening(self):
        self.rage = self.waves = 0
        self.standing = self.covering = False
        self.strong_slash = False
        self.last_pull = None

    def speed(self, key):
        return 30 * self.rage if key == self.k else 0

    def outgoing(self, key):
        return (1 + 0.20 * self.rage) * (1.40 if self.strong_slash else 1.0) if key == self.k else 1.0

    def defense(self, key):
        return 0.80 if key == self.k and self.maxed and self.rage == 3 else 1.0

    def before_cast(self, actor, skill):
        if actor.key == self.k:
            self.strong_slash = self.maxed and self.rage == 3 and skill.name == "骁浪海作斩"

    def active(self, name, target):
        self.rage = min(3, self.rage + 1)
        self.covering = True

    def before(self, key):
        if key != self.k:
            return
        self.covering = False
        if self.standing:
            total = sum(
                self.f.units[k].attack
                for k in self.b._original_keys
                if self.f.units[k].unit_kind == "shikigami" and self.f.units[k].side == self.side
            )
            base = min((0.22 if self.maxed else 0.20) * total, 1.20 * self.u.attack)
            ratio = 1.20 ** min(5, self.waves) if self.maxed else 1.0
            self.strike(
                "海浪振动",
                self.allies(enemy=True),
                ratio * base / self.u.attack,
                no_souls=True,
                posthumous=True,
            )
            self.waves += 1

    def death(self, key):
        if key != self.k or self.f.flag(key, "seals_passive"):
            return
        self.standing = True
        if self.maxed:
            for ally in self.allies():
                self.f.heal(ally, self.u.attack * 1.25)
        else:
            self.rage = 0

    def incoming(self, key, source, amount, single, indirect):
        if (self.standing or self.covering and self.live()) and self.f.units[key].side == self.side:
            return amount * (1 - 0.10 - min(0.30, int(self.u.attack / 300) * 0.01))
        return amount

    def hit(self, source, hit, single, indirect):
        if (
            self.unique()
            and hit.damage > self.f.max_hp[hit.target] * 0.30
            and self.f.units[hit.target].side == self.side
            and self.last_pull is not self.b._open
        ):
            self.last_pull = self.b._open
            self.pull(self.k, 0.50)
            self.cleanse(self.k, controls=True, one=True)

    def cast(self, actor, skill, selected, hits, cost):
        if actor.key == self.k and skill.name == "骁浪海作斩":
            self.strong_slash = False
            if any(h.hp_before and not h.hp_after for h in hits):
                self.rage = max(0, self.rage - 1)
            if self.maxed:
                self.covering = True


class Snow(ClassicKit):
    def observe(self, observations):
        """Restore the spent passive and eligible bodies without replaying kills."""
        self.spent=bool(observations.get(self.k,{}).get("spring_spent"))
        if not self.spent and self.f.living(self.k):
            for key,row in observations.items():
                if key in self.b._original_keys and row.get("revivable",True) and not self.f.living(key):
                    self.death(key)

    def opening(self):
        self.flowers = 0
        self.spent = False
        self.frozen = None
        self.corpses = set()
        if self.maxed:
            self.wing()

    def wing(self):
        self.shield(self.k, "蝉翼", self.u.defense * (5.85 if self.maxed else 4.50))

    def has_wing(self):
        return any(s.name == "蝉翼" for s in self.f.shields[self.k])

    def thaw(self):
        if self.frozen is not None:
            self.f.states[self.frozen].pop("霜冻", None)
            self.frozen = None

    def before(self, key):
        if key == self.k:
            self.thaw()
            self.f.shields[key][:] = [s for s in self.f.shields[key] if s.name != "蝉翼"]

    def hit(self, source, hit, single, indirect):
        if hit.target == self.k and not self.has_wing():
            self.thaw()

    def crit_delta(self, source, target):
        return -1.0 if target == self.k and self.maxed and self.has_wing() else 0.0

    def defense(self, key):
        if self.unique() and not self.spent and self.f.units[key].side == self.side:
            return 1.30
        return 1.0

    def speed(self, key):
        if self.spent and self.unique("春告") and self.f.units[key].side == self.side:
            return 20
        return 50 * len(self.corpses) if key == self.k and self.maxed else 0

    def outgoing(self, key):
        return 1.20 if self.spent and self.unique("春告") and self.f.units[key].side == self.side else 1.0

    def death(self, key):
        if key == self.k:
            self.thaw()
            self.corpses.clear()
        elif (
            self.unique()
            and not self.spent
            and self.f.units[key].side == self.side
            and self.f.units[key].unit_kind == "shikigami"
            and self.b.can_revive(key)
        ):
            self.corpses.add(key)

    def allowed(self, name, target):
        if name == "永冬":
            return self.frozen is None
        if name == "息吹":
            return not self.spent and target in self.corpses and self.b.can_revive(target)
        return True

    def active(self, name, target):
        if name == "永冬" and self.f.living(target):
            self.wing()
            self.mark(
                target,
                "霜冻",
                1,
                clock=self.k,
                kind="control",
                blocks_action=True,
                gauge_locked=self.maxed,
                mark=True,
                dispellable=False,
            )
            if "霜冻" in self.f.states[target]:
                self.frozen = target
        if name == "息吹":
            for key in self.corpses:
                if self.b.can_revive(key):
                    self.b.revive_classic(key)
            self.corpses.clear()
            self.spent = True
            self.pull(target, 1)

    def after(self, actor, magic):
        if self.spent or not self.unique() or actor.unit_kind == "summon":
            return
        self.flowers += 3 if actor.key == self.k and self.maxed else 1
        if self.flowers >= 6 and self.able():
            self.flowers -= 6
            for k in (*self.allies(), *self.allies(enemy=True)):
                if k != self.k:
                    factor = 0.7 if self.maxed and self.f.units[k].side == self.side else 1.0
                    if self.maxed and k == self.frozen:
                        factor *= 1.5
                    self.strike(
                        "极寒之气", (k,), 4.5 * factor, basis="caster_defense", indirect=True, no_passive=True
                    )


class Suzume(ClassicKit):
    def opening(self):
        self.bound = None
        self.blood = {}
        self.consumed = set()
        if self.unique():
            candidates = [k for k in self.allies() if k != self.k]
            if candidates:
                self.bind(max(candidates, key=lambda k: self.f.units[k].attack))

    def bind(self, key):
        if self.bound:
            self.f.states[self.bound].pop("附身", None)
        self.bound = key
        self.mark(
            key,
            "附身",
            1,
            mark=True,
            dispellable=False,
            defense_delta=min(self.u.defense, self.f.units[key].defense) if self.maxed else 0,
        )
        self.f.states[key]["附身"].turns = None
        if self.maxed:
            self.mark(
                self.k,
                "附身·攻击",
                1,
                mark=True,
                dispellable=False,
                attack_delta=min(self.u.attack, self.f.units[key].attack),
            )
            self.f.states[self.k]["附身·攻击"].turns = None

    def allowed(self, name, target):
        if name in ("附身", "腐化"):
            return (
                target != self.bound
                if name == "附身"
                else not self.blood.get(target) and target not in self.consumed
            )
        return True

    def active(self, name, target):
        if name == "附身":
            self.bind(target)
        elif name == "腐化":
            removed = min(self.f.max_hp[target] * 0.5, self.u.defense * (20 if self.maxed else 10))
            self.f.cap_life(target, self.f.max_hp[target] - removed)
            self.blood[target] = removed

    def rescue(self, key):
        if key != self.bound or key in self.consumed or not self.unique():
            return 0.0
        self.bound = None
        self.f.states[key].pop("附身", None)
        self.f.states[self.k].pop("附身·攻击", None)
        self.consumed.add(key)
        self.blood[key] = min(self.f.max_hp[key] - 1, 40 * self.u.defense)
        self.f.max_hp[key] = self.f.hp[key] = 1.0
        if self.maxed:
            self.cleanse(key, controls=True)
            self.pull(key, 1)
        return 1.0

    def absorb(self, key, amount, source):
        used = min(amount, self.blood.get(key, 0) * 3)
        if used:
            self.blood[key] = max(0.0, self.blood[key] - used / 3)
            if self.blood[key] <= 1e-9:
                del self.blood[key]
        return used

    def crit_delta(self, key, target):
        return -0.10 if self.blood.get(key) else 0.0

    def outgoing(self, key):
        return 1.25 if self.blood.get(key) else 1.0

    def speed(self, key):
        return len(self.blood) * 10 if self.maxed and key == self.k else 0

    def resist(self, key):
        return len(self.blood) * 0.20 if self.maxed and key == self.k else 0.0

    def incoming(self, key, source, amount, single, indirect):
        return amount * (1 - 0.10 * len(self.blood)) if self.maxed and key == self.k else amount

    def cast(self, actor, skill, target, hits, cost):
        if (
            actor.side == self.side
            and actor.key != self.k
            and target in self.f.units
            and self.f.units[target].side != self.side
            and self.able()
            and self.b._basic(skill)
            and (self.maxed and self.consumed or self.b._rng.random() < 0.40)
        ):
            self.strike("雀啄", (target,), 0.50, single=True)
            self.strike(
                "雀啄",
                (target,),
                0.90 if self.maxed else 0.50,
                basis="caster_defense",
                true=True,
                single=True,
            )


class Amaterasu(ClassicKit):
    def opening(self):
        self.holder = None

    def cast(self, actor, skill, target, hits, cost):
        if actor.key == self.k and skill.name == "神圣裁决":
            holder = self.strongest(others=True)
            if holder and self.unique("无灭"):
                if self.holder:
                    self.f.states[self.holder].pop("天晖", None)
                self.holder = holder
                self.mark(holder, "天晖", 2, clock=self.k, attack_factor=0.85, dispellable=False, mark=True)
                self.pull(holder, 0.20)
        elif (
            actor.key == self.holder
            and self.linked(actor.key, "天晖")
            and self.able()
            and self.unique("无灭")
            and self.b._open
            and self.b._open.key == actor.key
        ):
            for h in hits:
                # A blocked/zero-ratio segment has no transferable multiplier.
                # Keep MultiHit strict for malformed nonzero skill definitions.
                if h.multiplier != 0 and not h.redirected_from and self.f.units[h.target].side != self.side:
                    self.strike(
                        "无灭",
                        (h.target,),
                        h.multiplier * (0.70 if self.maxed else 0.55),
                        single=skill.scope == "enemy",
                    )

    def incoming(self, key, source, amount, single, indirect):
        if key == self.k and source and "光涤" in self.f.states[source]:
            return amount * 0.60
        return amount

    def hit(self, source, h, single, indirect):
        if not self.unique("无灭"):
            return
        if (
            h.target == self.k
            and self.live()
            and source
            and self.f.living(source)
            and self.f.units[source].side != self.side
        ):
            self.mark(
                source,
                "光涤",
                1,
                kind="debuff",
                clock=source,
                defense_delta=-150,
                mark=True,
                dispellable=False,
            )
        if (
            source == self.k
            and self.maxed
            and h.hp_before > 0
            and not h.hp_after
            and self.k in self.b._gauges
        ):
            self.pull(self.k, 0.5)

    def rescue(self, key):
        if key == self.holder and self.linked(key, "天晖") and self.unique() and self.f.hp[self.k] > 1:
            self.lose_life(self.k, 1)
            self.f.hp[key] = 1.0
            return 1.0
        return 0.0


class Ebisu(ClassicKit):
    def opening(self):
        self.holder = self.extra = None
        self.first = '洪福降临' in self.skills
        self.prayed = False
        self.sleeping = False

    def doze(self):
        if self.live():
            self.mark(self.k, "打盹", 1, kind="control", blocks_action=True, wake_on_hit=True)
            self.sleeping = "打盹" in self.f.states[self.k]
            if self.maxed and self.sleeping:
                self.change_orbs(1)

    def wake(self):
        if self.sleeping and "打盹" not in self.f.states[self.k]:
            self.sleeping = False
            for k in self.allies():
                if self.f.units[k].unit_kind != "summon":
                    self.f.restore(k, self.f.max_hp[k] * 0.14)

    def hit(self, source, hit, single, indirect):
        self.wake()
        if hit.target == self.k and hit.damage and self.maxed and self.first and self.live():
            self.first = False
            self.doze()

    def release(self):
        if self.holder is not None:
            self.f.loans.pop(self.k, None)
            self.holder = self.extra = None

    def active(self, name, target):
        self.f.restore(target, self.f.max_hp[target] * (0.20 if self.maxed else 0.14))
        self.prayed = True
        if self.holder == target:
            if any(s.effect.kind == "control" for s in self.f.states[target].values()):
                self.cleanse(target, controls=True)
            elif target in self.b._gauges:
                self.b.grant_turn(target)
                self.extra = target
        elif target != self.k and (self.maxed or self.b._rng.random() < 0.50):
            if not self.f.flag(self.k, "seals_soul"):
                soul = self.f.loans[self.k][1] if self.k in self.f.loans else self.f.soul_of(self.k)
                if soul:
                    self.release()
                    self.holder = target
                    self.f.loans[self.k] = (target, soul)

    def after(self, actor, magic):
        if actor.key == self.extra:
            self.release()
        if '洪福降临' in self.skills and actor.key == self.k and self.live() and not self.f.flag(self.k, "seals_passive"):
            for k in self.allies(enemy=True):
                self.push(k, 0.15 if self.maxed else 0.10)
            if self.maxed:
                self.change_orbs(2)
            if self.prayed:
                self.doze()
            elif self.extra is None:
                self.release()
            self.prayed = False
        self.wake()

    def after_expire(self, key, expired):
        self.wake()

    def death(self, key):
        if key in (self.k, self.holder):
            self.release()
