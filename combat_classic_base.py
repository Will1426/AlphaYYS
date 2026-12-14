"""Shared access to existing hit, gauge, shield and status settlement for duel kits."""

from types import SimpleNamespace

from combat_effects import Status


class ClassicKit:
    def __init__(self, battle, unit):
        self.b = battle
        self.f = battle._field
        self.k = unit.key
        self.side = unit.side
        self.skills = {skill.name: skill for skill in unit.skills}
        self.maxed = any(getattr(s, "max_level", False) for s in unit.skills)
        self.busy = False

    @property
    def u(self):
        return self.f.units[self.k]

    def allies(self, *, enemy=False):
        return self.f.targets(self.u, "all_enemies" if enemy else "all_allies", None)

    def strongest(self, *, others=False):
        return max(
            (
                k
                for k in self.allies()
                if self.f.units[k].unit_kind == "shikigami" and (not others or k != self.k)
            ),
            key=lambda k: self.f.units[k].attack,
            default=None,
        )

    def live(self):
        return self.f.hp[self.k] > 0 and self.k not in self.f.tombs

    def able(self):
        return self.live() and not self.f.blocked(self.k)

    def unique(self, required=None):
        if required and required not in self.skills:
            return False
        return (
            next(
                (
                    kit
                    for kit in self.b._classic.owners
                    if type(kit) is type(self)
                    and (not required or required in kit.skills)
                    and kit.side == self.side
                    and kit.live()
                    and not self.f.flag(kit.k, "seals_passive")
                ),
                None,
            )
            is self
        )

    def inflict(self, source, target, effect, *, base_chance=None):
        # A preceding hit can kill either unit through a counterattack.
        if not self.f.living(source) or not self.f.living(target):
            return "unavailable"
        return self.b.apply_status(source, target, effect, base_chance=base_chance)

    def pull(self, target, fraction):
        if target in self.b._gauges and self.f.living(target):
            self.b.advance_gauge(target, fraction, source=self.k)

    def push(self, target, fraction):
        if target in self.b._gauges and self.f.living(target):
            self.b.delay_gauge(target, fraction, source=self.k)

    def mark(self, key, name, turns, *, clock=None, kind="buff", **kwargs):
        if not self.f.living(key) or not self.f.living(self.k):
            return
        status = Status(name, kind, turns, **kwargs)
        if self.b.apply_status(self.k, key, status) == "applied" and clock:
            # An immediate cleanse or status reflection may already have consumed it.
            current = self.f.states[key].get(name)
            if current is not None:
                current.clock_owner = clock

    def shield(self, key, name, value, turns=None, *, clock=None):
        self.f.shields[key][:] = [s for s in self.f.shields[key] if s.name != name]
        return self.f.add_shield(key, value, turns=turns, dispellable=False, name=name, clock_owner=clock)

    def lose_life(self, key, amount):
        paid = min(amount, max(0.0, self.f.hp[key] - 1.0))
        self.f.shift_life(key, -paid)
        return paid

    def hp_fraction(self, key):
        return self.f.hp[key] / self.f.max_hp[key]

    def cleanse(self, key, *, controls=False, one=False):
        names = [
            n
            for n, s in self.f.states[key].items()
            if (s.effect.kind == "control" if controls else s.effect.negative) and n != "霜冻"
        ]
        for name in names[:1] if one else names:
            self.f.states[key].pop(name, None)

    def strike(
        self,
        name,
        targets,
        ratio,
        *,
        basis="caster_attack",
        fixed=None,
        indirect=False,
        true=False,
        no_souls=False,
        no_passive=False,
        single=False,
        segments=1,
        cap=None,
        ignore_target=False,
        ignore_defense=0,
        posthumous=False,
        starfire=False,
    ):
        targets = tuple(
            k for k in targets if k is not None and self.f.living(k) and k not in self.f.untargetable
        )
        if not targets:
            return ()
        skill = SimpleNamespace(name=name, scope="enemy" if single else "all_enemies")
        effect = dict(
            type="damage",
            multipliers=[ratio] * segments,
            basis=basis,
            indirect=indirect,
            true_damage=true,
            ignore_souls=no_souls,
            ignore_passive=no_passive,
            ignore_target_souls=ignore_target or starfire,
            ignore_defense=ignore_defense,
            extra_starfire=starfire,
            posthumous=posthumous,
        )
        if fixed is not None:
            effect["fixed_amount"] = fixed
        if cap is not None:
            effect["cap_attack"] = cap
        previous = self.busy
        self.busy = True
        try:
            hits = self.b._declared_hits(self.u, skill, effect, targets, targets[0] if single else None)
        finally:
            self.busy = previous
        self.b._kit.log.append(("trigger", self.k, name, targets, tuple(hits), ()))
        return hits

    def change_orbs(self, delta, side=None):
        pool = self.b._orbs[side or self.side]
        pool.balance = max(0, min(pool.cap, pool.balance + delta))

    def linked(self, key, name):
        state = self.f.states[key].get(name)
        return state is not None and state.clock_owner == self.k
