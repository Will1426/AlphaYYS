"""Black-health accounting and the blood flower. Source dates are in each public kit."""
from dataclasses import dataclass


@dataclass
class Flower:
    bearer: str
    rescue_available: bool = True
    rift_available: bool = True
    total_paid: float = 0.


class LifeRules:
    def __init__(self, battle):
        self.b = battle
        self.f = battle._field
        self.flowers = {}
        self.pending_breath = {}
        self.initial_hp = self.f.max_hp.copy()
        for owner, _ in battle._turns.holders("花吻烈魂"):
            side = self.f.units[owner].side
            if any(self.f.units[k].side == side for k in self.flowers):
                continue
            team = [u for u in self.f.units.values() if u.side == side and u.unit_kind == "shikigami"]
            self.flowers[owner] = Flower(max(team, key=lambda u: u.attack).key)

    def ability(self, key, name):
        skill = self.b._turns.by_name.get(name, {}).get(key)
        return skill if skill and key not in self.f.tombs and not self.f.flag(key, "seals_passive") else None

    def pay(self, owner, amount):
        """HP loss is a payment: no shields, defense, reactive souls or death."""
        loss = min(max(0., self.f.hp[owner]-1.), amount)
        self.f.shift_life(owner, -loss)
        flower = self.flowers[owner]
        flower.total_paid += loss
        self.f.iron[owner] = min(self.initial_hp[owner]*.50, self.f.iron.get(owner, 0.)+loss)
        return loss

    def share(self, target, incoming):
        for owner, flower in self.flowers.items():
            skill = self.ability(owner, "花吻烈魂")
            if flower.bearer==target and target!=owner and skill and self.f.living(owner):
                share = incoming * (.50 if skill.max_level else .40)
                self.pay(owner, share)
                return incoming - share
        return incoming

    def rescue(self, target):
        for owner, flower in self.flowers.items():
            if (flower.bearer == target and flower.rescue_available and self.f.living(owner)
                    and (skill := self.ability(owner, "花吻烈魂"))):
                flower.rescue_available = False
                self.f.hp[target] = 1.
                if skill.max_level:
                    self.f.iron[target] = min(self.initial_hp[owner]*.5, flower.total_paid)
                return 1.
        return 0.

    def set_flower(self, actor, target):
        if actor.key in self.flowers:
            self.flowers[actor.key].bearer = target

    def before(self, key):
        if key in self.flowers:
            self.flowers[key].rift_available = True

    def after(self, key):
        for owner, flower in self.flowers.items():
            skill = self.ability(owner, "花吻烈魂")
            if (self.f.living(owner) and flower.bearer==key and flower.rift_available
                    and skill and skill.max_level):
                flower.rift_available = False
                self.b._turns.queue(owner, owner)

    def death(self, key):
        unit = self.f.units[key]
        self.pending_breath.pop(key, None)
        if key in self.b._turns.mirror_owners.values():
            self.b._turns.release_mirror(key)
        self.f.black_hp.pop(key, None)
        self.f.iron.pop(key, None)
        if unit.unit_kind == "shikigami":
            for owner, skill in self.b._turns.holders("黄泉战旗"):
                if skill.max_level and self.f.units[owner].side != unit.side:
                    extra = self.initial_hp[owner]*.35
                    self.f.max_hp[owner] += extra
                    self.f.heal(owner, extra)

    def purify_pool(self, key):
        """Eligible effects before one roll. The recipient is sampled first."""
        return [(k,n) for k in self.f.targets(self.f.units[key], "all_allies", None)
                for n,s in self.f.states[k].items() if s.effect.negative and s.effect.dispellable and not s.effect.mark]

    def purify(self, key, skill):
        if skill.max_level:
            self.f.restore(key, self.f.max_hp[key]*.5)
        self.f.black_hp.pop(key, None)
        # The passive chooses a recipient, then a dispellable effect. Rebuild after each dispel.
        for _ in range(2):
            candidates = {}
            for ally, name in self.purify_pool(key):
                candidates.setdefault(ally, []).append(name)
            if not candidates:
                break
            ally = self.b._rng.choice(tuple(candidates))
            self.b.dispel(ally, self.b._rng.choice(candidates[ally]))
        if skill.max_level:
            self.b.advance_gauge(key,.5)

    def breath_available(self, key, skill):
        if (not self.f.living(key) or key in self.f.apparitions or self.f.blocked(key)
                or not self.ability(key, skill.name) or self.b._automatic(key)):
            return False
        try:
            self.b._cast_targets(self.f.units[key], skill, key)
        except ValueError:
            return False
        return True

    def finish_breaths(self):
        # A jump-queue cast follows the whole attack. It does not take a normal turn.
        from combat_kits import TimedValue
        pending, self.pending_breath = self.pending_breath, {}
        for key, skill in pending.items():
            if self.breath_available(key, skill):
                self.b._kit.cooldowns[key, skill.name] = TimedValue(skill.name, skill.cooldown)
                self.purify(key, skill)

    def black_damage(self, key, source, damage, raw_damage):
        """Black HP stays inside displayed HP. Only the black portion ignores defense/reduction."""
        if not damage or key in self.f.tombs:
            return damage
        black = self.f.black_amount(key)
        owner_skill = self.ability(key,"龙息之力")
        attacker_skill = self.ability(source, "龙息之力")
        if owner_skill or attacker_skill:
            real = self.f.hp[key] - black
            if real > 1e-9:
                self.f.black_hp[key] = min(self.f.hp[key], black + damage)
                if (owner_skill and owner_skill.max_level and self.f.black_hp[key] >= self.f.hp[key]
                        and self.breath_available(key, owner_skill)):
                    self.pending_breath[key] = owner_skill
                    if self.b._open is None:
                        self.finish_breaths()
                return 0.
            # The attack coefficient was applied before shield absorption.
            # A fully black recipient does not reduce unrelated attacks by 70%.
            damage = raw_damage
        elif black > 0 and raw_damage > 0:
            # When an ordinary attack straddles the boundary apply mitigation to the red remainder.
            spent = min(raw_damage,black)
            damage = spent + damage*(1-spent/raw_damage)
        # Debit only what actually lands. 溯回时隙 can defer part of this hit.
        return damage
