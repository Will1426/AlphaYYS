"""Duel target scopes, configurable rank modifiers, shields and timed states."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite


SCOPES = frozenset({"enemy", "all_enemies", "ally", "all_allies", "self", "field"})
UNIT_KINDS = frozenset({"shikigami", "onmyoji", "hero", "summon", "monster"})
EffectPolicy = Callable[[float, float, float], float]


def probability(value):
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expected a finite probability in [0, 1]")
    return value


def nonnegative(*values):
    if any(not isfinite(value) or value < 0 for value in values):
        raise ValueError("Expected finite nonnegative values")


def community_effect_chance(base, effect_hit, effect_resist):
    """Chance to apply a status without ignore-resist or additive bonuses."""
    return min(1.0, base * (1 + effect_hit) / (1 + effect_resist))


@dataclass(frozen=True)
class DuelModifiers:
    """Entry multipliers and the independent referee clock. Fixtures have no referee."""

    max_hp: float = 1
    healing: float = 1
    shield: float = 1
    damage_taken: float = 1
    referee_speed: int = 0
    damage_per_lap: float = 0.
    healing_per_lap: float = 0.
    healing_lap_cap: int = 0

    def __post_init__(self):
        nonnegative(self.max_hp, self.healing, self.shield, self.damage_taken,
                    self.referee_speed, self.damage_per_lap, self.healing_lap_cap)
        if not isfinite(self.healing_per_lap):
            raise ValueError("Expected a finite healing adjustment")
        if self.max_hp == 0:
            raise ValueError("The max HP multiplier must be positive")


@dataclass(frozen=True)
class Status:
    """A named state with a duration in recipient turns. Flat panel deltas are explicit."""

    name: str
    kind: str                   # buff, debuff or control
    turns: int
    dispellable: bool = True
    blocks_action: bool = False
    attack_delta: float = 0
    defense_delta: float = 0
    speed_delta: float = 0
    healing_received: float = 1
    wake_on_hit: bool = False
    until_action: bool = False
    defense_factor: float = 1
    immune_negative: bool = False
    mark: bool = False
    seals_soul: bool = False
    seals_passive: bool = False
    confuses: bool = False
    silences: bool = False
    gauge_locked: bool = False
    attack_factor: float = 1
    damage_factor: float = 1
    taken_factor: float = 1
    release_if_last: bool = False
    orb_discount: int = 0
    charges: int = 0
    resist_delta: float = 0.
    reflect_rate: float = 0.
    immune_control: bool = False

    def __post_init__(self):
        if not self.name or self.kind not in {"buff", "debuff", "control"}:
            raise ValueError("Expected a named buff, debuff or control")
        if type(self.turns) is not int or self.turns < 1:
            raise ValueError("Status duration must be a positive number of turns")
        if not all(isfinite(x) for x in (self.attack_delta, self.defense_delta, self.speed_delta, self.resist_delta)):
            raise ValueError("Panel deltas must be finite")
        nonnegative(self.defense_factor, self.attack_factor, self.damage_factor, self.taken_factor,
                    self.healing_received, self.reflect_rate)
        if any(type(x) is not int or x<0 for x in (self.orb_discount,self.charges)) or bool(self.orb_discount)!=bool(self.charges):
            raise ValueError("A discount requires positive charges and a positive orb reduction")

    @property
    def negative(self):
        return self.kind in {"debuff", "control"}


@dataclass(frozen=True)
class SupportSkill:
    """A scope and an explicitly supplied payload for healing, shielding or states."""

    name: str
    scope: str
    cost: int = 0
    heal: float = 0
    shield: float = 0
    status: Status | None = None
    base_chance: float | None = None   # None means an unconditional application.
    selection_scope: str | None = None

    def __post_init__(self):
        if not self.name or self.scope not in SCOPES:
            raise ValueError("A support action needs a name and a valid scope")
        if type(self.cost) is not int or self.cost < 0:
            raise ValueError("Orb cost must be a nonnegative integer")
        nonnegative(self.heal, self.shield)
        if self.base_chance is not None:
            probability(self.base_chance)
            if self.status is None:
                raise ValueError("A base application chance requires a status")


@dataclass
class _TimedStatus:
    effect: Status
    turns: int
    clock_owner: str | None = None


@dataclass
class _EffectiveSoul:
    name: str | None
    turns: int
    clock_owner: str


@dataclass
class _Shield:
    amount: float
    turns: int | None
    dispellable: bool
    name: str
    clock_owner: str | None = None


@dataclass(frozen=True)
class SupportResult:
    target: str
    healed: float
    shield_added: float
    status_result: str | None    # applied, immune, or not_applied
    status_name: str | None = None


class DuelField:
    def __init__(self, units, modifiers, effect_policy, rng):
        self.units = units
        self.modifiers = modifiers
        self.referee_laps = 0
        self.cages = {}
        self.effect_policy = effect_policy
        self.rng = rng
        # Duel scaling applies to heroes only. Summons carry an inherited panel.
        self.max_hp = {key: u.hp if u.unit_kind in ("summon", "monster") else u.hp * modifiers.max_hp
                       for key, u in units.items()}
        self.hp = self.max_hp.copy()
        self.starting_resist_bonus = {}
        self.mirror_resist = {}
        self.black_hp = {}
        self.iron = {}
        self.oil_owners = {}
        self.soul_reserves = {}
        self.ready_dream = set()
        self.wish_stats = {}
        self.lock_casters = {}
        self.lotus_damage = {}
        self.classic = None
        self.loans = {}
        self.forest_hearts = {}
        self.forest_attack = {}
        self.shields = {key: [] for key in units}
        self.barriers = {}
        self.auras = {}
        self.attack_growth = {}
        self.tombs = {}
        self.ember_forms = set()
        self.apparitions = set()
        self.untargetable = set()
        self.control_immune = set()
        self.debuff_immune = set()
        self.fate_attack = {}
        self.ride_resist = set()
        self.soul_overrides = {}
        self.states = {key: {} for key in units}
        for key, unit in units.items():
            self.add_shield(key, unit.shield)

    def living(self, key):
        return (key in self.hp and self.hp[key] > 0) or key in self.apparitions

    def target_side(self, key):
        return self.tombs[key].owner_side if key in self.tombs else self.units[key].side

    def visible_to(self, actor, key):
        lock = self.states[key].get('心锁')
        owner = self.lock_casters.get(key)
        return not lock or not owner or actor.key in (owner,key)

    def targets(self, actor, scope, selected):
        if selected is not None and not self.living(selected):
            raise ValueError("Select a living unit")
        if scope == "field":
            return ()
        allied = scope in {"ally", "all_allies", "self"}
        if scope in {"enemy", "ally"}:
            if selected is None or selected in self.untargetable or not self.visible_to(actor, selected) or (self.target_side(selected) == actor.side) != allied:
                raise ValueError("Select one living unit of the requested side")
            return (selected,)
        # A click used to confirm an automatic scope is only an input observation.
        if scope == "self":
            return (actor.key,)
        return tuple(key for key, unit in self.units.items()
                     if self.living(key) and key not in self.untargetable and self.visible_to(actor,key) and (self.target_side(key) == actor.side) == allied)

    def red_lotus_loss(self, key):
        # Stack accumulation counts whole percentage points. Avoid losing a stack
        # because e.g. (1 - 0.8) / .01 is just below 20 in binary floats.
        return int((1 - self.hp[key] / self.max_hp[key]) * 100 + 1e-9) / 100

    def aura_factor(self, key, stat):
        seen = set()
        total = 1.0
        for (owner,name,attribute),row in self.auras.items():
            if (attribute != stat or name in seen or not self.living(owner) or self.flag(owner,"seals_passive")
                    or self.units[owner].side != self.units[key].side or row["who"]=="self" and owner!=key):
                continue
            value = row["value"]
            if row.get("marked") and (key == owner or row["marked"] in self.states[key]):
                value = row["marked_value"]
            lost = self.red_lotus_loss(key) if name == "红莲" else 1-self.hp[key]/self.max_hp[key]
            total *= value + row.get("per_missing_hp",0) * lost
            seen.add(name)
        return total

    def black_amount(self, key):
        """玄血 is part of current life. Read older, inconsistent snapshots without mutating them."""
        return max(0., min(self.hp[key], self.black_hp.get(key, 0.)))

    def _spend_black(self, key, amount):
        if key not in self.black_hp:
            return amount
        black = self.black_amount(key)
        spent = min(black, amount)
        self.black_hp[key] = black - spent
        return amount - spent

    def shift_life(self, key, delta):
        """Direct HP changes (payment, redistribution, flip), outside damage and healing.

        Model reductions as consuming the black portion first. An increase
        converts that portion back to red before adding displayed life.
        """
        if delta < 0:
            loss = min(self.hp[key], -delta)
            self._spend_black(key, loss)
            self.hp[key] -= loss
            return -loss
        gain = min(self.max_hp[key] - self.hp[key], self._spend_black(key, delta))
        self.hp[key] += gain
        return gain

    def cap_life(self, key, maximum):
        """Change the ceiling, paying only the portion of current life that no longer fits."""
        if self.hp[key] > maximum:
            self.shift_life(key, maximum - self.hp[key])
        self.max_hp[key] = maximum

    def body_life(self, key):
        return self.max_hp[key], self.hp[key], self.black_amount(key)

    def set_body_life(self, key, maximum, current, black=0.):
        """Replace a body, never transferring the previous body's black bar to it."""
        self.max_hp[key], self.hp[key] = maximum, current
        if black > 0:
            self.black_hp[key] = min(black, current)
        else:
            self.black_hp.pop(key, None)

    @property
    def healing_multiplier(self):
        m = self.modifiers
        return max(0., m.healing + min(self.referee_laps, m.healing_lap_cap) * m.healing_per_lap)

    @property
    def referee_damage(self):
        return 1. + self.referee_laps * self.modifiers.damage_per_lap

    def heal_parts(self, key, base_amount):
        """Preview offset, displayed gain and overflow. This path uses 治疗 modifiers."""
        nonnegative(base_amount)
        if not self.living(key) or key in self.apparitions or key in self.tombs:
            return 0., 0., 0.
        if self.classic and self.classic.corrupt(key):
            return 0., 0., 0.
        for state in self.states[key].values():
            base_amount *= state.effect.healing_received
        available = base_amount * self.healing_multiplier * self.aura_factor(key,"healing")
        offset = min(self.black_amount(key), available)
        restored = min(self.max_hp[key] - self.hp[key], available - offset)
        return offset, restored, available - offset - restored

    def heal(self, key, base_amount):
        offset, restored, overflow = self.heal_parts(key, base_amount)
        if offset:
            self._spend_black(key, offset)
        self.hp[key] += restored
        if self.classic and overflow:
            self.classic.emit("overflow", key, overflow)
        return restored

    def restore_parts(self, key, amount):
        """Return black HP offset and displayed HP gain without changing the board."""
        if not self.living(key) or key in self.tombs or key in self.apparitions:return 0., 0.
        if self.classic and self.classic.corrupt(key):return 0., 0.
        if '撕裂' in self.states[key]:
            amount *= .10
        offset=min(self.black_amount(key), amount)
        return offset, min(self.max_hp[key]-self.hp[key],amount-offset)

    def restore(self, key, amount):
        """恢复 bypasses healing modifiers; black HP still offsets life increases."""
        offset, v = self.restore_parts(key, amount)
        if offset:
            self._spend_black(key, offset)
        if v:self.hp[key]+=v
        return v

    def add_shield(self, key, base_amount, *, turns=None, dispellable=True, name="shield", clock_owner=None):
        nonnegative(base_amount)
        if turns is not None and (type(turns) is not int or turns < 1):
            raise ValueError("Shield duration must be a positive number of turns")
        amount = base_amount * self.modifiers.shield
        if amount and self.living(key):
            self.shields[key].append(_Shield(amount, turns, dispellable, name, clock_owner))
            return amount
        return 0.0

    def absorb(self, key, damage, *, on_break=None):
        remaining = damage
        side = self.units[key].side
        for token, barrier in tuple(self.barriers.items()):
            if self.units[token[0]].side == side and self.living(token[0]):
                taken = min(remaining,barrier)
                remaining -= taken
                self.barriers[token] -= taken
                if self.barriers[token] == 0:
                    del self.barriers[token]
        layers = self.shields[key]
        while remaining > 0 and layers:
            layer = layers[0]
            taken = min(layer.amount, remaining)
            remaining -= taken
            layer.amount -= taken
            if layer.amount == 0:
                layers.pop(0)
                if on_break:
                    on_break(key, layer)
        return damage - remaining

    def clear_last_enemy_marks(self):
        for side in {u.side for u in self.units.values()}:
            living = [k for k,u in self.units.items() if u.side==side and self.living(k)]
            if len(living)==1:
                states = self.states[living[0]]
                for name,st in tuple(states.items()):
                    if st.effect.release_if_last:
                        del states[name]

    def effective_attack(self, unit):
        states = self.states[unit.key].values()
        attack = max(0.0, unit.attack + self.fate_attack.get(unit.key,0.) + self.forest_attack.get(unit.key,0.) - self.lotus_damage.get(unit.key,0.) + sum(s.effect.attack_delta for s in states))
        if self.classic and self.classic.listeners["flat_attack"]:
            attack += self.classic.total("flat_attack", unit.key)
        for state in states:
            attack *= state.effect.attack_factor
        attack *= 1 + self.attack_growth.get(unit.key, 0.)
        if self.classic and unit.species == '石长姬' and (kit := self.classic.by_key.get(unit.key)):
            attack = max(attack, kit.floor(2))
        return attack

    def flag(self, key, name):
        if key in self.tombs and name in {"seals_passive","seals_soul"}:
            return True
        return any(getattr(state.effect,name) for state in self.states[key].values())

    def soul_of(self, key):
        if key in self.tombs or self.flag(key, "seals_soul"):
            return None
        if key in self.loans:
            return None
        active = self.soul_overrides.get(key)
        return active.name if active is not None else self.units[key].soul

    def effective_souls(self, key):
        own = self.soul_of(key)
        if key in self.tombs or self.flag(key, "seals_soul"):
            return ()
        return tuple(dict.fromkeys(name for name in (own, *(name for target, name in self.loans.values()
                                                   if target == key)) if name))

    def has_soul(self, key, name):
        return name in self.effective_souls(key) if self.loans else self.soul_of(key) == name

    def set_soul_override(self, key, soul, turns, owner):
        if not self.living(key) or not self.living(owner) or type(turns) is not int or turns < 1:
            raise ValueError("A temporary four-piece requires living units and a positive duration")
        self.soul_overrides[key] = _EffectiveSoul(soul, turns, owner)

    def effective_defense(self, unit):
        states = self.states[unit.key].values()
        boon = self.wish_stats.get(unit.key,(0.,0.))[0] if '愿佑' in self.states[unit.key] else 0.
        defense = unit.defense + boon + sum(s.effect.defense_delta for s in states)
        for state in states:
            defense *= state.effect.defense_factor
        oil = self.oil_owners.get(unit.side)
        if oil is not None and self.living(oil):
            defense *= 1 + .08 * self.soul_reserves.get((oil, "灵元"), 0)
        if self.classic:
            defense += self.classic.total("flat_defense", unit.key)
            defense *= self.classic.factor("defense", unit.key)
        return max(0.0, defense)

    def blocked(self, key):
        return any(s.effect.blocks_action for s in self.states[key].values())

    def immune_to_control(self, key):
        return (key in self.control_immune or self.flag(key, "immune_control")
                or self.aura_factor(key,"control_immunity")==0)

    def application_chance(self, source, key, status, base_chance):
        if not self.living(source) or not self.living(key):
            raise ValueError("Applying a status requires living units")
        if base_chance is not None:
            probability(base_chance)
        if self.classic and self.classic.first("immune", key, status):
            return None
        if key in self.apparitions or status.negative and key in self.debuff_immune:
            return None
        if status.kind=="control" and self.immune_to_control(key):
            return None
        if status.negative and any(s.effect.immune_negative for s in self.states[key].values()):
            return None
        if base_chance is None:
            return 1.0
        return probability(self.effect_policy(base_chance, self.effective_hit(source),
                                              self.effective_resist(key)))

    def effective_hit(self, key):
        bonus = self.classic.total("hit_bonus", key) if self.classic else 0.
        return self.units[key].effect_hit + bonus

    def effective_resist(self, key):
        value = self.units[key].effect_resist + self.starting_resist_bonus.get(key, 0.)
        value += sum(s.effect.resist_delta for s in self.states[key].values())
        value += .20 * len(self.forest_hearts.get(key, ()))
        if self.classic:
            value += self.classic.total("resist", key)
        if key in self.ride_resist:
            value += 1.
        if self.units[key].species == '刻世命' and any(s.name == '心界' and s.max_level for s in self.units[key].skills):
            if not any(owner==key and '心锁' in self.states[k] for k,owner in self.lock_casters.items()):
                value += 1.
        wards = [self.mirror_resist.get(layer.clock_owner, 0.) for layer in self.shields[key]
                 if layer.name == '神镜庇佑' and layer.amount > 0]
        return max(0., value + max(wards, default=0.) + (.8 if '愿满夜·抵抗' in self.states[key] else 0.))

    def put_status(self, key, status, chance, *, before_resist=None):
        if status.name == "符咒·灭" and "言灵·缚" in self.states[key]:
            if self.states[key]["言灵·缚"].effect.taken_factor > status.taken_factor:
                return "immune"
        if chance and status.kind == "control" and "庇护" in self.states[key]:
            del self.states[key]["庇护"]
            return "immune"
        if chance is None:
            return "immune"
        if chance == 0 and not before_resist:
            return 'not_applied'
        if chance < 1:
            draw = self.rng.random()
            if draw >= chance:
                return 'resisted' if before_resist is not None and draw < before_resist else 'not_applied'
        if status.name == "符咒·灭":
            self.states[key].pop("言灵·缚", None)
        self.states[key][status.name] = _TimedStatus(status, status.turns)
        return "applied"

    def dispellable_buffs(self, key):
        buffs = [s.effect.name for s in self.states[key].values()
                 if not s.effect.negative and s.effect.dispellable and not s.effect.mark]
        shields = [s.name for s in self.shields[key] if s.dispellable]
        return list(dict.fromkeys(buffs + shields))

    def dispel(self, key, name):
        active = self.states[key].get(name)
        if active and active.effect.dispellable and not active.effect.mark:
            del self.states[key][name]
            return True
        for index, layer in enumerate(self.shields[key]):
            if layer.name == name and layer.dispellable:
                self.shields[key].pop(index)
                return True
        return False

    def timed_at_start(self, key):
        states = tuple((recipient,st) for recipient,entries in self.states.items() for st in entries.values()
                       if st.turns is not None and (st.clock_owner or recipient)==key and not st.effect.until_action)
        shields = tuple((recipient, layer) for recipient, layers in self.shields.items() for layer in layers
                        if layer.turns is not None and (layer.clock_owner or recipient) == key)
        souls = tuple((target, soul) for target, soul in self.soul_overrides.items() if soul.clock_owner == key)
        return states, shields, souls

    def expire(self, key, snapshot, *, on_shield_end=None):
        expired = []
        states, shields, souls = snapshot
        for target, soul in souls:
            if self.soul_overrides.get(target) is soul:
                soul.turns -= 1
                if soul.turns == 0:
                    del self.soul_overrides[target]
        for recipient,active in states:
            name = active.effect.name
            if self.states[recipient].get(name) is active:
                active.turns -= 1
                if active.turns == 0:
                    del self.states[recipient][name]
                    if name == "言灵·缚·束缚":
                        self.cages.pop(recipient, None)
                    if recipient==key:
                        expired.append(active.effect)
        for recipient, layer in shields:
            layer.turns -= 1
            if layer.turns == 0 and any(s is layer for s in self.shields[recipient]):
                self.shields[recipient][:] = [s for s in self.shields[recipient] if s is not layer]
                if on_shield_end:
                    on_shield_end(recipient, layer)
        return expired
