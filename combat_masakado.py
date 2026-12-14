"""布都御魂、架势与时之隙。倍率出处见 shikigami/平将门.py。"""
from dataclasses import replace

from combat_kits import TimedValue


class Masakado:
    def __init__(self, battle):
        self.b = battle
        self.kits = battle._turns.by_name.get("时隙轮转", {})
        self.mastered_burst = {key for key, skill in battle._turns.by_name.get("骄阳长明", {}).items() if skill.max_level}
        self.defeats = {}
        self.last_defense = {}
        self.switched = set()
        for key in self.kits:
            self.initial_stance(key)
            self.defeats[key] = 0

    def initial_stance(self, key):
        # A reconstructed enemy starts from a placeholder loadout. Use the
        # sampled panel until an actual switch has supplied a better state.
        if key not in self.switched:
            u = self.b._units[key]
            self._set_stance(key, u.attack > 7 * u.defense)

    def stance(self, key, offensive):
        self.switched.add(key)
        self._set_stance(key, offensive)

    def _set_stance(self, key, offensive):
        self.b._kit.stances[(key,)] = TimedValue("攻击架势" if offensive else "防守架势", None)

    def holder(self, key):
        if key not in self.kits:
            return False
        owner = next(self.b._turns.holders("时隙轮转", self.b._units[key].side), None)
        return owner is not None and owner[0] == key

    def strengthen(self, key):
        if self.holder(key):
            counts = self.b._kit.counters
            counts[key,"布都御魂"] += 1
            if counts[key,"布都御魂"]%3 == 0:
                self.b._turns.queue(key,key)

    def on_defeat(self, victim):
        unit = self.b._units[victim]
        if unit.unit_kind=="shikigami":
            for key in self.kits:
                if self.b._units[key].side!=unit.side and self.b._field.living(key):
                    self.defeats[key] = min(5,self.defeats[key]+1)

    def on_hit(self, key, *, transferred=False):
        if transferred or not self.b._field.living(key) or self.b.stance_of(key)!="防守架势" or not self.holder(key):
            return
        b = self.b
        u = b._units[key]
        amount = min(5*u.defense,.70*u.attack)
        b._field.heal(key,amount)
        if self.kits[key].max_level:
            for ally in b._field.targets(u,"all_allies",None):
                if ally!=key:
                    b._field.heal(ally,.70*amount)
        if b._open is not None and self.last_defense.get(key) is not b._open:
            self.last_defense[key] = b._open
            self.strengthen(key)

    def end_rift(self, key):
        if key not in self.kits or not self.kits[key].max_level:
            return
        states = self.b._field.states[key]
        for name, state in tuple(states.items()):
            if state.effect.negative and state.turns is not None:
                state.turns -= 1
                if state.turns<=0:
                    del states[name]

    def burst(self, actor, skill, row, targets, selected):
        b, key = self.b, actor.key
        if b.stance_of(key)=="攻击架势" and self.holder(key):
            if not b._turns.out_of_turn(key):
                self.strengthen(key)
            if self.kits[key].max_level:
                bonus = .05*min(3,b._kit.counters[key,"布都御魂"])
                row = {**row, "multipliers":[r+bonus for r in row["multipliers"]]}
        hits = list(b._declared_hits(actor,skill,row,targets,selected))
        if selected in targets and b._field.living(selected) and b._field.living(key):
            ratio = .18 + (.05*self.defeats.get(key,0) if skill.max_level else 0.)
            total = sum(h.absorbed + h.hp_loss for h in hits)
            if total>0:
                fixed = dict(type="damage",multipliers=[ratio],fixed_amount=total*ratio,recipient="selected")
                hits.extend(replace(h,segment=4) for h in b._declared_hits(actor,skill,fixed,(selected,),selected))
        if any(h.hp_before>0 and h.hp_after==0 and not h.recovered for h in hits):
            b._teams.add_orbs(actor.side,3)
            self.strengthen(key)
        return tuple(hits)
