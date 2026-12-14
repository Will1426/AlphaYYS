"""Linked skill branches for binds and temporary abilities. No temporary button enters the roster."""
from dataclasses import replace

from combat_classic_base import ClassicKit
from combat_declarations import DeclaredSkill
from combat_effects import Status


def seed_owner(battle, key):
    return next((k for k in battle._classic.owners
                 if isinstance(k, SpiderLily) and k.live() and k.seeds.get(key)), None)


def commands(battle, actor):
    skills = actor.skills
    weaver = battle._classic.by_key.get(actor.key)
    if isinstance(weaver, Weaver) and "守缘刃" in weaver.skills:
        root = weaver.skills["守缘刃"]
        # The parent command selects red by default. The second branch is explicit.
        skills += (replace(root, name="守缘刃·青"),
                   replace(root, name="再结尘缘", scope="field", other_only=False))
    if "溟种" in battle._field.states[actor.key] and (lily := seed_owner(battle, actor.key)):
        skills += (replace(lily.skills["赤色凋零"], name="花烬", scope="ally", cost=int(lily.maxed),
                           unique_effect=None),)
    return skills


def burn_seeds(battle, key, selected):
    lily = seed_owner(battle, key)
    # Remove one from each, twice if the caster selects itself.
    for k in (key, selected):
        lily.remove(k, 1)
    if not lily.seeds:
        lily.wake()


def break_cage(battle, actor, skill):
    # Treat the source and recipient as the same unit, without dealing any HP damage.
    field, key = battle._field, actor.key
    power = (next((row["multipliers"][0] for row in skill.effects if row["type"] == "basic"), 1.)
             if isinstance(skill, DeclaredSkill) else skill.multipliers[0])
    cd, crit = battle._caster_crit(actor)
    hit = field.effective_attack(actor) * power * 300 / (300 + field.effective_defense(actor))
    hit *= field.referee_damage * (cd if battle._rng.random() < crit else 1.)
    for state in field.states[key].values():
        hit *= state.effect.damage_factor * state.effect.taken_factor
    remaining = field.cages.get(key, 0) - hit
    if remaining > 0:
        field.cages[key] = remaining
    else:
        field.cages.pop(key, None)
        field.states[key].pop("言灵·缚·束缚", None)


class SpiderLily(ClassicKit):
    def opening(self):
        self.seeds = {}
        self.flowers = self.awakenings = 0
        self.limit = 3
        self.asleep = False
        if self.maxed and "赤色凋零" in self.skills and self.unique():
            self.active("赤色凋零", None)

    def allowed(self, name, target):
        return name != "赤色凋零" or (self.unique() and not self.flowers and not self.asleep)

    def active(self, name, target):
        if name != "赤色凋零":
            return
        self.lose_life(self.k, self.f.hp[self.k] * .4)
        self.mark(self.k, "沉眠", 9999, immune_negative=True, dispellable=False, mark=True)
        self.asleep = True
        targets = [k for k in self.allies(enemy=True) if self.f.units[k].unit_kind != 'summon']
        for _ in range(6):
            if not targets:
                break
            fewest = min(self.seeds.get(k, 0) for k in targets)
            k = self.b._rng.choice([k for k in targets if self.seeds.get(k, 0) == fewest])
            self.mark(k, "溟种", 9999, mark=True, dispellable=False)
            self.seeds[k] = self.seeds.get(k, 0) + 1
            self.b._kit.counters[k, "溟种"] = self.seeds[k]
        if not self.seeds:
            self.wake()

    def remove(self, key, n):
        left = max(0, self.seeds.get(key, 0) - n)
        self.b._kit.counters[key, "溟种"] = left
        if left:
            self.seeds[key] = left
        else:
            self.seeds.pop(key, None)
            self.f.states[key].pop("溟种", None)

    def gain(self, n):
        added = min(10-self.flowers, n)
        if added <= 0:
            return
        self.flowers += added
        self.b._kit.counters[self.k, "溟花"] = self.flowers
        self.mark(self.k, "溟花", 9999, dispellable=False, mark=True)
        self.f.heal(self.k, self.f.max_hp[self.k] * .1 * added)

    def clear_flowers(self):
        self.flowers = self.b._kit.counters[self.k, "溟花"] = 0
        self.f.states[self.k].pop("溟花", None)

    def wake(self):
        if not self.asleep:
            return
        self.f.states[self.k].pop("沉眠", None)
        self.asleep = False
        if self.live() and self.maxed:
            self.awakenings = min(3, self.awakenings + 1)
            self.limit = min(10, self.limit + 1)
            self.mark(self.k, "溟花·攻击", 9999, dispellable=False, mark=True,
                      attack_delta=.1 * self.awakenings * self.u.attack)

    def before(self, key):
        if key != self.k or not self.asleep or self.b._open.rift:
            return
        count = sum(n for k, n in self.seeds.items() if self.f.living(k))
        for k in tuple(self.seeds):
            self.remove(k, 10)
        self.gain(min(self.limit, count))
        self.wake()

    def after(self, actor, magic):
        if not self.live():
            return
        if actor.key == self.k and not self.asleep:
            self.clear_flowers()
        if not self.b._open.natural:
            return
        for _ in range(self.seeds.get(actor.key, 0)):
            if not self.live() or not self.f.living(actor.key):
                break
            hits = self.strike("溟种", (actor.key,), 1., single=True)
            if hits and not any(h.hp_loss for h in hits):
                self.gain(1)

    def cast(self, actor, skill, target, hits, spent):
        if actor.key != self.k or skill.name not in ("落溟", "殛尽黄泉") or not self.flowers:
            return
        enemies = list(self.allies(enemy=True))
        victims = [target] if target in enemies else []
        if victims:
            enemies.remove(target)
        for i in range(self.flowers):
            if enemies and (i or not victims):
                victims.append(enemies.pop(self.b._rng.randrange(len(enemies))))
            for k in victims:
                if self.live():
                    self.strike("火照之路", (k,), .8, single=True)
        self.clear_flowers()
        self.pull(self.k, .25)

    def death(self, key):
        if key == self.k:
            for k in tuple(self.seeds):
                self.remove(k, 10)
            self.clear_flowers()
            self.asleep = False
        elif key in self.seeds:
            self.remove(key, 10)
            if not self.seeds:
                self.wake()


class Weaver(ClassicKit):
    def opening(self):
        self.partner = self.colour = self.discounted = None
        self.pulled = set()
        self.pending = set()
        self.dust = {}
        self.crit_up = {}

    def allowed(self, name, target):
        if name in ("守缘刃", "守缘刃·青", "再结尘缘"):
            if not self.unique():
                return False
            if name == "再结尘缘":
                return self.partner is not None
            return not self.partner and target != self.k and self.f.units[target].unit_kind != "summon"
        return True

    def gauge_immune(self, key, source, forward):
        return ("守缘刃" in self.skills and self.live() and
                ((key == self.k and source != self.k) or (key == self.partner and not forward)))

    def release(self, cleanse=False):
        if self.partner:
            k = self.partner
            self.f.states[k].pop("胜天之缘·" + self.colour, None)
            if cleanse:
                for n, s in tuple(self.f.states[k].items()):
                    if s.effect.negative and s.effect.dispellable and not s.effect.mark:
                        self.b.dispel(k, n)
        self.partner = self.colour = None
        self.pulled.clear()

    @property
    def power(self):
        return self.b._kit.counters.get((self.k, "神力"), 0)

    def red_chance(self, target):
        if self.power >= 4:
            return 1.
        return float(self.colour == "赤") if target == self.partner else .5

    def cure(self, key):
        cd, chance = self.b._caster_crit(self.u)
        crit = self.b._rng.random() < chance
        amount = self.f.max_hp[self.k] * .08
        if self.maxed and self.hp_fraction(key) >= 1:
            self.shield(key, "与世结缘", amount, 2)
        self.f.heal(key, amount * (cd if crit else 1.))
        return crit

    def active(self, name, target):
        self.b._kit.counters[self.k, "神力"] = min(5, self.power + (1 if name == "与世结缘" else 2))
        self.mark(self.k, "神力", 9999, dispellable=False, mark=True, resist_delta=.20*self.power)
        if name == "再结尘缘":
            self.release(True)
            return
        if name != "与世结缘":
            self.partner, self.colour = target, ("青" if name.endswith("青") else "赤")
            self.mark(target, "胜天之缘·" + self.colour, 999, dispellable=False, mark=True)
            return
        if self.cure(target) and self.maxed:
            self.crit_up[target] = min(1.10, self.b._caster_crit(self.u)[0] * .4)
            self.mark(target, "尘缘·暴伤", 1, dispellable=False)
        if self.power >= 3:
            for k in self.allies():
                if k != target and self.f.units[k].unit_kind != "summon":
                    self.cure(k)
        if self.maxed:
            for k in {target, self.k}:
                self.mark(k, "庇护", 1, dispellable=False)
        colour = "赤青" if self.power >= 5 else self.colour if target == self.partner else self.b._rng.choice("赤青")
        if target in self.dust and self.dust[target] != colour:
            colour = "赤青"
        self.dust[target] = colour
        for c in colour:
            self.mark(target, "尘缘·" + c, 1, dispellable=False, mark=True)

    def before(self, key):
        self.pulled.discard(key)
        if key == self.k:
            for k in self.allies():
                self.f.states[k].pop("尘缘·减伤", None)
        if key in self.pending and not self.b._open.natural:
            self.pending.remove(key)
            self.discounted = key
        if not self.live() or key not in self.dust:
            return
        if self.maxed:
            self.change_orbs(1)
        if "青" in self.dust[key]:
            for k in self.allies():
                if k != key:
                    self.cleanse(k, one=True)
            self.mark(key, "尘缘·减伤", 999, dispellable=False, taken_factor=1/1.5)

    def crit_bonus(self, key, target):
        return self.crit_up.get(key, 0.) if "尘缘·暴伤" in self.f.states[key] else 0.

    def discount(self, key):
        return 2 if self.discounted == key else 0

    def after(self, actor, magic):
        k = actor.key
        if self.live() and self.partner and k in (self.k, self.partner):
            recipient = self.partner if k == self.k else self.k
            if recipient not in self.pulled:
                self.pulled.add(recipient)
                self.pull(recipient, .30)
        if k in self.dust and any(s is self.f.states[k].get(s.effect.name) and s.effect.name.startswith("尘缘·")
                                  and s.effect.name[-1] in "赤青" for _, s in self.b._open.timed_effects[0]):
            colour = self.dust.pop(k)
            if "赤" in colour and self.discounted != k and self.live() and self.f.living(k) and self.b.next_actor:
                self.pending.add(k)
                self.b.grant_turn(k)
        self.discounted = None

    def death(self, key):
        if key in (self.k, self.partner):
            self.release()
        self.pending.discard(key)
        self.dust.pop(key, None)
