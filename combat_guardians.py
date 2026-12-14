"""Hit- and turn-driven guardian events. The guardians themselves do not take a summon slot."""
from collections import Counter, deque
from fractions import Fraction

from combat_effects import Status


class GuardianHooks:
    def __init__(self, battle):
        self.b = battle
        self.f = battle._field
        self.rules = battle._summons.rules
        self.fox_loss = Counter()
        self.fox_used = Counter()
        self.speed_bonus = Counter()
        self.pending = deque()
        self.countering = False
        self.ghost_turns = {}
        self.umbrellas = [owner for owner, rules in self.rules.items() if "umbrella" in rules]
        self.owners = {k for k, rules in self.rules.items() if "fox" in rules or "dragon" in rules}

    def start_turn(self, key):
        if key in self.owners:
            self.fox_used[key] = 0

    def spell(self, key):
        if "fox" in self.rules.get(key, {}) and self.speed_bonus[key] < 90 and key in self.b._gauges:
            self.speed_bonus[key] += 30
            self.b._gauges[key].speed += 30

    def loss(self, key, hp_loss):
        if hp_loss <= 0 or not self.f.living(key) or key in self.f.apparitions:
            return
        rules = self.rules.get(key, {})
        if "fox" in rules and not self.f.flag(key, "seals_passive"):
            step = self.f.units[key].hp * self.b.modifiers.max_hp * .15
            total = self.fox_loss[key] + hp_loss
            steps = int((total + step * 1e-12) / step)
            self.fox_loss[key] = max(0., total - steps * step)
            allowed = min(steps, 4 - self.fox_used[key])
            self.fox_used[key] += allowed
            self.pending.extend((key, "fox") for _ in range(allowed))
        for owner in self.umbrellas:
            if (self.f.units[owner].side != self.f.units[key].side or not self.f.living(owner)
                    or self.f.flag(owner, "seals_passive") or self.f.hp[key] >= .60 * self.f.max_hp[key]):
                continue
            skill = self.rules[owner]["umbrella"]
            token = owner, skill.name
            if token in self.b._kit.cooldowns:
                continue
            from combat_kits import TimedValue
            self.b._kit.cooldowns[token] = TimedValue(skill.name, 2)
            effect = Status(skill.name, "buff", 2 if skill.max_level else 1,
                            dispellable=False, taken_factor=.65 if skill.max_level else .8)
            allies = self.f.targets(self.f.units[owner], "all_allies", None)
            for ally in allies:
                if not self.f.living(owner):
                    break
                if self.f.living(ally):
                    self.b.apply_status(owner, ally, effect)
            self.b._kit.log.append(("hp_threshold", owner, skill.name, allies, (), ()))

    def direct_hit(self, target):
        if (not self.countering and "dragon" in self.rules.get(target, {}) and self.f.living(target)
                and not self.f.flag(target, "seals_passive") and self.b._rng.random() < .1):
            self.pending.append((target, "dragon"))

    def resolve(self):
        if self.countering or not self.pending:
            return
        self.countering = True
        try:
            while self.pending:
                owner, rule = self.pending.popleft()
                if not self.f.living(owner) or owner in self.f.apparitions:
                    continue
                actor = self.f.units[owner]
                skill = self.rules[owner][rule]
                targets = self.f.targets(actor, "all_enemies", None)
                if not targets:
                    continue
                row = dict(type="damage", multipliers=[1.2 if skill.max_level else 1.])
                hits = self.b._declared_hits(actor, skill, row, targets, None)
                if skill.max_level and self.f.living(owner):
                    effect = (Status("天狐神火·破防", "debuff", 2, defense_factor=.60) if rule == "fox" else
                              Status("眩晕", "control", 1, dispellable=False, blocks_action=True))
                    for target in targets:
                        if not self.f.living(owner):
                            break
                        if self.f.living(target):
                            self.b.apply_status(owner, target, effect, base_chance=.20 if rule == "dragon" else None)
                self.b._kit.log.append(("guardian", owner, skill.name, targets, tuple(hits), ()))
        finally:
            self.countering = False

    def enter_ghost(self, key):
        if "续命" not in self.f.states[key] or key not in self.b._gauges:
            return False
        self.f.states[key].clear()
        self.f.shields[key].clear()
        self.f.apparitions.add(key)
        self.f.untargetable.add(key)
        self.ghost_turns[key] = 2
        self.b._gauges[key].position = Fraction()
        return True

    def end_ghost(self, key, was_ghost):
        if not was_ghost:
            return
        self.ghost_turns[key] -= 1
        if not self.ghost_turns[key]:
            self.ghost_turns.pop(key)
            self.f.apparitions.discard(key)
            self.f.untargetable.discard(key)
            self.b._gauges.pop(key, None)
            self.b._summons.on_death(key)
