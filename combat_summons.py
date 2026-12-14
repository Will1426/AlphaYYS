"""Battleground summon slots, deployments and their sourced combat clocks (see SHIKIGAMI.md)."""
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction

from combat_declarations import DeclaredSkill
from combat_effects import Status, SupportResult

BATH, FLOWER, LANCE, FISH, PAINT = "别馆私汤", "龙胆蓝璃", "海原贝戟", "胖金", "浮生画影"
BATH_POSITION = Fraction(7, 10)


@dataclass
class Occupant:
    name: str
    owner: str
    side: str
    key: str | None
    max_level: bool
    marked: str | None = None
    remaining: int | None = None
    growth: int = 0
    tides: int = 0
    sorrow: int = 0
    basics: int = 0


class SummonBoard:
    def __init__(self, battle):
        self.b = battle
        self.field = battle._field
        self.slots = {}
        self.bodies = {}
        self.tide_boost = Counter()
        self.blades = Counter()
        self.dreams = {}
        self.rules = {u.key: {s.mechanic: s for s in u.skills if getattr(s, "mechanic", None)}
                      for u in battle._units.values()}
        self.clocks = {}
        for key, rules in self.rules.items():
            if "lance" in rules and rules["lance"].max_level:
                self.field.control_immune.add(key)

    def owned(self, owner, name):
        for obj in self.slots.values():
            if obj.owner == owner and obj.name == name:
                return obj
        return None

    def placement(self, actor, name):
        if name == PAINT:
            return next(side for side in self.b._orbs if side != actor.side)
        return actor.side

    def check(self, actor, skill, selected):
        if skill.mechanic in {"tide_recall", "paint_heal"}:
            name = LANCE if skill.mechanic == "tide_recall" else PAINT
            if not self.owned(actor.key, name):
                raise ValueError("Requires the caster's deployed summon")
        for row in skill.effects:
            if row["type"] == "summon":
                name = row["name"]
                old = self.slots.get(self.placement(actor, name))
                if old and (old.owner != actor.key or old.name != name or name not in (BATH, FLOWER)):
                    raise ValueError("The summon slot is occupied")
        if selected in self.bodies and self.bodies[selected].name in (BATH, LANCE):
            if any(row["type"] in ("swap_gauge", "grant_turn") for row in skill.effects):
                raise ValueError("This summon cannot act")

    def cast(self, owner, name, max_level, selected=None, position=None):
        side = self.placement(owner, name)
        old = self.slots.get(side)
        if old:
            if (old.owner, old.name) != (owner.key, name):
                return
            if name == FLOWER:
                if old.growth < 3:
                    old.growth += 1
                    self.field.max_hp[old.key] += owner.attack * .39
                self.field.hp[old.key] = self.field.max_hp[old.key]
                if position is not None:
                    self.b._gauges[old.key].position = position
            elif name == BATH:
                self.field.restore(old.key, self.field.max_hp[old.key])
                for k in self.field.targets(owner, "all_allies", None):
                    self.bathe(old, k, crossed=False)
            return
        obj = Occupant(name, owner.key, side, None, max_level, marked=selected)
        self.slots[side] = obj
        if name == PAINT:
            obj.remaining = 4
            return
        # Passive bodies do not enter the rail. Flower and fish have an independent clock.
        hp = owner.attack * 5.5
        # The summon copies current stats at spawn. BATH/LANCE and
        # FLOWER then replace max HP using the original attack, never PvP HP again.
        speed = float(self.b._speed(owner.key))
        attack = self.field.effective_attack(owner)
        defense = self.field.effective_defense(owner)
        crit_damage, crit = self.b._caster_crit(owner)
        crit = max(0., min(1., crit))
        skills = ()
        if name == '虚假之月':
            hp = max(1., self.field.max_hp[owner.key] * .45)
        elif name == FLOWER:
            hp = owner.attack * (3.6 if max_level else 2.4)
            speed *= .95
            skills = (DeclaredSkill("璃刃", 1, "basic", "enemy", 0,
                      (dict(type="damage", basis="caster_max_hp", multipliers=[.5]),), (),
                      "https://yys.huijiwiki.com/wiki/雪御前"),)
        elif name == FISH:
            hp = self.field.max_hp[owner.key] * (.30 if max_level else .10)
            attack = self.field.effective_attack(owner) * (1.20 if max_level else 1.)
            # The summoned unit inherits DEF and crit damage, no crit rate.
            crit = 0.
            skills = (DeclaredSkill("胖金普攻", 1, "basic", "all_enemies", 0,
                      (dict(type="basic", multipliers=[1.]),), (), "https://www.onmyojigame.com/zh/onmyoji/kagura.html",
                      unmodeled_notes="待核验: 可选术印的御魂及被动屏蔽。"),)
            obj.remaining = 3
        elif name == LANCE:
            obj.tides = 3 if max_level else 0
            self.field.control_immune.discard(owner.key)
        # Unique incarnations prevent a pending hit on a defeated body hitting its replacement.
        index = self.clocks.get((owner.key, name), 0) + 1
        self.clocks[owner.key, name] = index
        key = f"@{owner.key}/{name}/{index}"
        while key in self.field.units:
            key += "@"
        if hp <= 0:
            self.release(obj)
            return
        obj.key = key
        unit = replace(owner, key=key, species=name, unit_kind="summon", soul=None,
                       hp=hp, attack=attack, defense=defense, speed=speed,
                       crit=crit, crit_damage=crit_damage, shield=0, skills=skills, effect_hit=0, effect_resist=0)
        self.b.add_summoned_unit(unit, mobile=bool(skills), position=position or Fraction())
        self.bodies[key] = obj
        if name in (FLOWER, LANCE, BATH, '虚假之月'):
            self.field.debuff_immune.add(key)

    def observe_body(self, owner_key, name, ratio):
        """Restore a seen body once. A refresh must not act like another cast."""
        owner=self.field.units.get(owner_key)
        mechanic={FLOWER:"flower",LANCE:"lance"}.get(name)
        rule=self.rules.get(owner_key,{}).get(mechanic)
        if (not owner or not rule or not self.field.living(owner_key)
                or not isinstance(ratio,(int,float)) or not 0<ratio<=1):
            return False
        obj=self.slots.get(owner.side)
        if obj and (obj.name!=name or obj.owner!=owner_key):
            return False
        if obj is None:
            self.cast(owner,name,rule.max_level)
            obj=self.owned(owner_key,name)
        if not obj or not obj.key:
            return False
        self.field.shift_life(obj.key,self.field.max_hp[obj.key]*ratio-self.field.hp[obj.key])
        return True

    def release(self, obj):
        if self.slots.get(obj.side) is not obj:
            return
        del self.slots[obj.side]
        if obj.name == PAINT and self.b._classic:
            self.b._classic.emit("painting_ended", obj.owner)
        if obj.key is not None:
            self.bodies.pop(obj.key, None)
            self.b._gauges.pop(obj.key, None)
            self.field.shift_life(obj.key, -self.field.hp[obj.key])
            self.field.debuff_immune.discard(obj.key)
        if obj.name == LANCE and obj.max_level:
            self.field.control_immune.add(obj.owner)

    def on_death(self, key):
        obj = self.bodies.get(key)
        if obj:
            self.release(obj)
        # An eliminated team cannot keep fighting through independent summons.
        side = self.field.units[key].side
        if not any(u.key not in self.bodies and self.field.living(u.key) and
                   u.key not in self.field.apparitions and u.side == side for u in self.field.units.values()):
            for item in tuple(self.slots.values()):
                if self.field.units[item.owner].side == side:
                    self.release(item)

    def on_kill(self, attacker, victim, position):
        rule = self.rules.get(attacker.key, {}).get("flower")
        if rule and self.field.units[victim].unit_kind != "summon" and self.field.living(attacker.key):
            self.cast(attacker, FLOWER, rule.max_level, position=position)

    def on_start(self, key):
        obj = self.owned(key, LANCE)
        if obj:
            obj.sorrow = min(5, obj.sorrow + 1)

    def on_end(self, key, acted):
        for obj in tuple(self.slots.values()):
            if obj.remaining is not None and ((obj.name == FISH and obj.key == key) or
                    (obj.name == PAINT and obj.owner == key and obj is self.b._open.summon_clock)):
                obj.remaining -= 1
                if obj.remaining == 0:
                    self.release(obj)
        if acted and key in self.dreams:
            owner, max_level = self.dreams.pop(key)
            self.field.states[key].pop("汐梦", None)
            pool = self.b._orbs[self.field.units[key].side]
            pool.balance = max(0, pool.balance - 3)
            if max_level and pool.balance == 0 and self.field.living(key) and self.field.living(owner):
                self.b.apply_status(owner, key, Status("深度冰冻", "control", 1, False, True, speed_delta=-20))

    def mark_dream(self, actor, key, max_level):
        if self.owned(actor.key, LANCE) and self.field.units[key].unit_kind != "monster":
            mark = Status("汐梦", "debuff", 1, dispellable=False, mark=True, until_action=True)
            if self.b.apply_status(actor.key, key, mark) == "applied":
                self.dreams[key] = actor.key, max_level

    def add_tides(self, obj, count, *, from_fire=False):
        if from_fire and not obj.max_level:
            count = sum(self.b._rng.random() < .5 for _ in range(count))
        payouts, obj.tides = divmod(obj.tides + count, 7)
        pool = self.b._orbs[obj.side]
        pool.balance = min(pool.cap, pool.balance + 3 * payouts)
        self.tide_boost[obj.side] = min(5, self.tide_boost[obj.side] + payouts)

    def spend(self, actor, cost):
        lance = self.slots.get(actor.side)
        if cost and lance and lance.name == LANCE:
            self.add_tides(lance, cost, from_fire=True)

    def bathe(self, obj, key, *, crossed=True):
        rules = self.rules[obj.owner]
        spring = rules.get("spring")
        if not spring or not self.field.living(obj.owner) or self.field.flag(obj.owner, "seals_passive"):
            return
        amount = .98 * self.field.effective_attack(self.field.units[obj.owner])
        if crossed and key == obj.owner and spring.max_level:
            amount *= 2
        self.recover(key, amount)
        if not spring.max_level and self.b._rng.random() >= .40:
            return
        states = [s.effect for s in self.field.states[key].values() if s.effect.negative
                  and s.effect.dispellable and not s.effect.mark]
        controls = [s for s in states if s.kind == "control"]
        if states:
            self.b.dispel(key, self.b._rng.choice(controls or states).name)

    def recover(self, key, amount):
        # 恢复 is separate from 治疗: no healing-received modifier, critical or healing proc.
        return self.field.restore(key, amount)

    def crossing(self, key, before, after):
        if before < BATH_POSITION <= after:
            obj = self.slots.get(self.field.units[key].side)
            if obj and obj.name == BATH:
                self.bathe(obj, key)
                if obj.owner == key and obj.max_level:
                    return max(Fraction(1), after)
        return after

    def threshold(self, key):
        obj = self.slots.get(self.field.units[key].side)
        if (obj and obj.name == BATH and obj.owner == key and obj.max_level
                and self.b._gauges[key].position < BATH_POSITION):
            return BATH_POSITION
        return 1

    def received(self, key):
        obj = self.slots.get(self.field.units[key].side)
        if obj and obj.name == FLOWER and obj.owner == key:
            return 0.
        if obj and obj.name == LANCE and obj.max_level and key in (obj.owner, obj.key):
            return .70
        return 1.

    def damage_factors(self, actor, target, basic, group):
        side = self.field.units[actor].side
        factor = 1 + .15 * self.tide_boost.get(side, 0)
        bath = self.slots.get(side)
        if basic and bath and bath.name == BATH:
            factor *= (1.5 if bath.max_level else 1.2) * (2 if bath.owner == actor else 1)
        paint = self.slots.get(self.field.units[target].side)
        if group and paint and paint.name == PAINT and self.field.units[paint.owner].side == side and paint.max_level:
            factor *= 1.2
        return factor

    def hit(self, hit, *, can_transfer):
        if hit.hp_loss <= 0:
            return
        obj = self.slots.get(self.field.units[hit.target].side)
        if obj and obj.name == LANCE:
            self.recover(hit.target, .30 * hit.hp_loss)
        if (can_transfer and obj and obj.name == PAINT and obj.marked != hit.target
                and self.field.living(obj.marked)):
            amount = min(hit.hp_loss * (.20 if obj.max_level else .10), 12 * self.field.max_hp[obj.owner])
            self.b._take_damage(obj.marked, amount, 1., False, hit.segment, False, 1.,
                                redirected_from=hit.target)

    def paint_heal(self, actor, selected, row):
        obj = self.owned(actor.key, PAINT)
        allies = [k for k in self.field.targets(actor, "all_allies", None)
                  if self.field.units[k].unit_kind != "summon"]
        results = []
        for hop in range(1 + row["count"]):
            key = selected if hop == 0 else min(allies, key=lambda k: self.field.hp[k] / self.field.max_hp[k])
            crit = self.b._rng.random() < actor.crit
            amount = self.field.max_hp[key] * row["ratio"] * (actor.crit_damage if crit else 1.)
            healed = self.field.heal(key, amount)
            results.append(SupportResult(key, healed, 0, None))
            if crit and healed and self.field.living(obj.marked):
                fraction = 1. if self.field.units[obj.marked].unit_kind == "monster" else .2
                damage = min(healed * fraction, 12 * self.field.max_hp[actor.key])
                self.b._take_damage(obj.marked, damage, 1., False, hop + 1, False, 1., redirected_from=key)
                self.b._guardians.resolve()
                if not self.field.living(actor.key):
                    break
        return results

    def basic_finished(self, actor):
        obj = self.slots.get(actor.side)
        if not obj:
            return
        if obj.name == LANCE and obj.owner == actor.key and obj.max_level:
            self.add_tides(obj, 1)
        if obj.name != BATH or not self.field.living(obj.owner) or self.field.blocked(obj.owner):
            return
        obj.basics += 1
        if obj.basics == 6:
            obj.basics = 0
            cat = self.field.units[obj.owner]
            for segment in range(6):
                enemies = self.field.targets(cat, "all_enemies", None)
                if not enemies:
                    break
                dolls = [k for k in enemies if self.field.units[k].unit_kind == "summon"
                         and self.field.units[k].species == "诅咒草人"]
                key = self.b._rng.choice(dolls or enemies)
                row = dict(type="damage", multipliers=[1.25], ignore_target_souls=True)
                hits = self.b._declared_hits(cat, cat.skills[0], row, (key,), key)
                self.b._kit.log.append(("after_basic", cat.key, "泉水化猫", (key,), hits, ()))
            if self.owned(obj.owner, BATH):
                self.cast(cat, BATH, obj.max_level)
