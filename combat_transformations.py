"""In-place lethal replacements, Raiko's attached guardian and delayed reactions."""
from dataclasses import dataclass
from collections import Counter, deque

from combat_kits import TimedValue
from combat_effects import Status


@dataclass
class Tomb:
    owner_side: str
    old_max: float
    gauge: object


class ReplacementHooks:
    def __init__(self, battle):
        self.b = battle
        self.f = battle._field
        self.abilities = battle._turns.by_name
        self.suppressed_once = set()
        self.heavenly_blades = {key:6 for key, _ in battle._turns.holders("神之领域")}
        self.form_used = set()
        self.fire_marks = set()
        self.attachments = {}
        self.used_armor = Counter()
        self.evolution = {}
        self.counter_count = Counter()
        self.sword_marks = {}
        self.pending = deque()
        self.resolving = False

    def enabled(self, name, key):
        return (key in self.abilities.get(name, {}) and key not in self.f.tombs and
                not self.f.flag(key, "seals_passive"))

    def heavenly_owner(self, key):
        if not self.b._open or self.b._open.key != key or self.b._open.issued_heavenly or self.b._open.rift:
            return None
        if self.f.units[key].unit_kind=='summon' or not self.f.living(key) or self.f.blocked(key):
            return None
        return next((owner for owner in self.heavenly_blades if owner!=key and self.heavenly_blades[owner]>0
                     and self.f.units[owner].side==self.f.units[key].side and self.f.living(owner)
                     and not self.f.blocked(owner) and owner not in self.f.tombs and owner not in self.f.untargetable),None)

    def heavenly(self,key,target):
        owner=self.heavenly_owner(key)
        if not owner or target not in self.f.targets(self.f.units[key],"all_enemies",None):
            raise ValueError("当前回合或目标不能使用天威")
        self.b._open.issued_heavenly=True
        self.heavenly_blades[owner]-=1
        skill=self.abilities["神之领域"][owner]
        effect=dict(type="damage", multipliers=[2.31 if skill.max_level else 2.11], recipient="selected",
                    raw_cap=self.f.units[key].attack*4,ignore_target_souls=skill.max_level)
        hits=self.b._declared_hits(self.f.units[owner],skill,effect,(target,),target)
        if skill.max_level and self.enabled("神之领域",owner):
            layers=self.f.shields[owner]
            old=[s for s in layers if s.name=="雷盾"]
            if len(old)>=2:layers.remove(old[0])
            self.f.add_shield(owner,self.f.effective_attack(self.f.units[owner])*.49,turns=2,name="雷盾",dispellable=False)
        self.b._kit.log.append(("pre_cast",owner,"天威",(target,),tuple(hits),()))
        if self.b.terminal_score(self.f.units[key].side) is not None:
            self.b._open=None
        return hits

    def transform(self, key):
        self.form_used.add(key)
        self.b._kit.stances[(key,)] = TimedValue("离殇", None)
        self.f.hp[key] = self.f.max_hp[key]
        self.f.states[key].clear()
        self.b._kit.fields.pop((key, "星火"), None)
        for states in self.f.states.values():
            star = states.get("星火")
            if star and star.clock_owner == key:
                del states["星火"]

    def lethal(self, target, source):
        if target in self.f.tombs:
            tomb = self.f.tombs.pop(target)
            self.f.max_hp[target] = tomb.old_max
            self.f.hp[target] = 1.
            self.b._gauges[target] = tomb.gauge
            return 1.
        if (source is not None and self.enabled("神之领域", source) and
                self.f.units[target].unit_kind == "shikigami" and target not in self.suppressed_once and
                self.f.units[target].side != self.f.units[source].side and
                self.b._turns._effective_owner(source, "神之领域")):
            # Lethal damage ends the fox form. Release its passengers before saving
            # the original body for a subsequent one-HP tomb recovery.
            self.b._teams.unmerge_all(target)
            self.suppressed_once.add(target)
            self.f.tombs[target] = Tomb(self.f.units[source].side, self.f.max_hp[target], self.b._gauges.pop(target))
            tomb_hp = self.f.units[source].attack * 1.5
            self.f.set_body_life(target, tomb_hp, tomb_hp)
            self.f.states[target].clear()
            self.f.shields[target].clear()
            return self.f.hp[target]
        if self.enabled("离影", target) and target not in self.form_used:
            self.transform(target)
            return self.f.hp[target]
        return 0.

    def start(self, key):
        if self.enabled("神之领域", key) and self.b._turns._effective_owner(key,"神之领域"):
            self.heavenly_blades[key]=6
        self.used_armor[key] = 0.
        self.counter_count[key] = 0
        if key in self.evolution:
            steps, turns = self.evolution[key]
            if turns <= 1:
                del self.evolution[key]
            else:
                self.evolution[key] = steps, turns - 1

    def after_turn(self, actor):
        for key in self.form_used:
            if not self.f.living(key) or key in self.f.tombs:
                continue
            if key == actor:
                self.f.cap_life(key, self.f.max_hp[key] * .85)
            self.f.restore(key, .40 * (self.f.max_hp[key] - self.f.hp[key]))

    def starfire_factor(self, source, target):
        result = 1.
        for key, defensive in ((source,False),(target,True)):
            state = self.f.states[key].get("星火")
            if state is None:
                continue
            owner = state.clock_owner
            skill = self.abilities.get("星火满天", {}).get(owner)
            if skill and skill.max_level:
                n = self.b.orbs_for(self.f.units[owner].side)
                result *= (1 - .10 - n*.02)/.90 if defensive else (1 + .10 + n*.02)/1.10
        return result

    def after_cast(self, actor, skill):
        if skill.name != "烬染不夜" or not skill.max_level:
            return
        for _ in range(self.b.orbs_for(actor.side)):
            if not self.f.living(actor.key):
                break
            targets = self.f.targets(actor, "all_enemies", None)
            if not targets:
                break
            target = self.b._rng.choice(targets)
            hits = self.b._declared_hits(actor, skill, dict(type="damage",multipliers=[.46]), (target,), target)
            self.b._kit.log.append(("after_magic", actor.key, "烬染不夜·余火", (target,), hits, ()))

    def armor_owner(self, target):
        for owner in self.abilities.get("鬼胄", {}):
            if (self.f.living(owner) and self.enabled("鬼胄", owner) and
                    (owner == target or self.attachments.get(owner) == target)):
                return owner
        return None

    def absorb(self, target, amount):
        owner = self.armor_owner(target)
        if owner is None:
            return 0.
        attack = self.f.units[owner].attack
        bond = self.abilities.get("血之契", {}).get(owner)
        ratio = .50 if owner in self.attachments and bond and bond.max_level else .30
        absorbed = max(0., min(amount, attack * ratio, 6 * attack - self.used_armor[owner]))
        self.used_armor[owner] += absorbed
        return absorbed

    def hit(self, target, source, no_damage, *, secondary=False):
        if source is None or source == target or secondary:
            return
        mark = self.sword_marks.get(target)
        if mark and self.f.living(target):
            owner, count = mark
            if count == 1:
                del self.sword_marks[target]
            else:
                self.sword_marks[target] = owner, count - 1
            if self.f.living(owner):
                self.pending.append(("剑伤", owner, target))
        if no_damage and not self.resolving:
            owner = self.armor_owner(target)
            if owner and self.enabled("剑之垒", owner) and self.counter_count[owner] < 5:
                self.counter_count[owner] += 1
                self.pending.append(("剑之垒", owner, source))

    def resolve(self):
        if self.resolving or not self.pending:
            return
        self.resolving = True
        self.b._turns.outside += 1
        try:
            while self.pending:
                name, owner, target = self.pending.popleft()
                if not self.f.living(target) or not self.f.living(owner):
                    continue
                actor = self.f.units[owner]
                if name == "剑伤":
                    skill = self.abilities["鬼神之策"][owner]
                    ratio = (.90 if skill.max_level else .70)
                    hits = (self.b._take_damage(target, self.f.effective_attack(actor)*ratio, ratio,
                                                False, 1, True, 1., ignore_souls=True, source=owner),)
                else:
                    skill = self.abilities["剑之垒"][owner]
                    step = self.evolution.get(owner, (0, 0))[0]
                    ratio = (1.5 + .2 * step) if skill.max_level else (1.3 + .1 * step)
                    targets = self.f.targets(actor, "all_enemies", None) if skill.max_level and step >= 2 else (target,)
                    self.evolution[owner] = min(2, step + 1), 2 if skill.max_level else 1
                    hits = self.b._declared_hits(actor, skill, dict(type="damage",multipliers=[ratio]), targets, target)
                self.b._kit.log.append(("reaction", owner, name, tuple(h.target for h in hits), hits, ()))
        finally:
            self.b._turns.outside -= 1
            self.resolving = False
