"""Gauge-based duel simulation with five-step orbs and explicit battle effects."""

from collections import deque
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from math import isfinite
from random import Random

from combat_effects import (SCOPES, UNIT_KINDS, DuelField, DuelModifiers, EffectPolicy, Status,
                            SupportResult, SupportSkill, community_effect_chance, nonnegative)
from combat_souls import GUARD_REDUCTION, GUARD_SHARE, ICE, SOUL_IDS, SoulHooks
from combat_declarations import DeclaredSkill
from combat_kits import KitState, TimedValue
from combat_guardians import GuardianHooks
from combat_turn_kits import TurnKits
from combat_masakado import Masakado
from combat_classics import ClassicRules, KIT_TYPES
from combat_transformations import ReplacementHooks
from combat_life_rules import LifeRules
from combat_fate_rules import FateRules
from combat_rail_rules import RailRules
from combat_team_rules import TeamRules
from combat_summons import BATH, BATH_POSITION, FLOWER, LANCE, PAINT, SummonBoard


def _validate_direct_skill(name: str, multipliers: tuple[float, ...], cost: int, scope: str) -> None:
    if scope not in SCOPES:
        raise ValueError("Unknown target scope")
    if not name or not multipliers or any(not isfinite(m) or m <= 0 for m in multipliers):
        raise ValueError("A direct skill needs a name and positive finite hit multipliers")
    if type(cost) is not int or cost < 0:
        raise ValueError("Orb cost must be a nonnegative integer")


@dataclass(frozen=True)
class SingleHit:
    """One direct hit per recipient. Multiplier is the final ratio at this level."""

    name: str
    multiplier: float
    cost: int
    scope: str = "enemy"
    true_damage: bool = False
    pierces_shield: bool = False
    selection_scope: str | None = None

    def __post_init__(self):
        _validate_direct_skill(self.name, self.multipliers, self.cost, self.scope)

    @property
    def multipliers(self) -> tuple[float, ...]:
        return (self.multiplier,)


@dataclass(frozen=True)
class MultiHit:
    """Ordered attack ratios at a fixed level, one target scope and one orb cost."""

    name: str
    multipliers: tuple[float, ...]
    cost: int
    scope: str = "enemy"
    true_damage: bool = False
    pierces_shield: bool = False
    selection_scope: str | None = None

    def __post_init__(self):
        ratios = tuple(self.multipliers)
        _validate_direct_skill(self.name, ratios, self.cost, self.scope)
        object.__setattr__(self, "multipliers", ratios)


@dataclass(frozen=True)
class Unit:
    """Initial total panel. Key identifies one combatant even in a mirror match."""

    key: str
    side: str
    hp: float
    attack: float
    defense: float
    speed: float
    crit: float          # Probability, 0..1
    crit_damage: float   # Total multiplier, e.g. 1.5 for 150%
    skills: tuple[SingleHit | MultiHit | SupportSkill | DeclaredSkill, ...]
    effect_hit: float = 0
    effect_resist: float = 0
    shield: float = 0
    soul: str | None = None          # One active four-piece effect. Panels include two-piece stats.
    species: str | None = None
    unit_kind: str = "shikigami"
    guide_opener: tuple[str, str | None] | None = None  # Optional observed opponent command.

    def __post_init__(self):
        if self.unit_kind not in UNIT_KINDS:
            raise ValueError("Unknown combatant kind")
        if not self.key or not self.side or (not self.skills and self.unit_kind != "summon"):
            raise ValueError("A unit needs an instance key, a side and at least one skill")
        panels = (self.hp, self.attack, self.defense, self.speed, self.crit, self.crit_damage)
        if not all(isfinite(value) for value in panels):
            raise ValueError("Panel values must be finite")
        if self.hp <= 0 or self.speed <= 0 or self.attack < 0 or self.defense < 0:
            raise ValueError("HP and speed must be positive, attack and defense nonnegative")
        if not 0 <= self.crit <= 1 or self.crit_damage <= 0:
            raise ValueError("Use a crit probability in [0, 1] and a positive crit damage ratio")
        if len({skill.name for skill in self.skills}) != len(self.skills):
            raise ValueError("Skill names must be distinct within a unit")
        nonnegative(self.effect_hit, self.effect_resist, self.shield)
        if self.soul is not None and self.soul not in SOUL_IDS:
            raise ValueError("Unknown four-piece soul effect")


@dataclass(frozen=True)
class OrbRules:
    """Standard duel defaults. Fixtures may set a starting balance and a lower cap."""

    initial: int = 4
    cap: int = 8

    def __post_init__(self):
        if type(self.initial) is not int or type(self.cap) is not int:
            raise ValueError("Orb balances and caps must be integers")
        if not 0 <= self.initial <= self.cap <= 8:
            raise ValueError("Expected 0 <= initial orbs <= cap <= 8")


@dataclass
class _Gauge:
    speed: Fraction
    position: Fraction = Fraction(0)

    @property
    def time_to_full(self) -> Fraction:
        return max(0, 1 - self.position) / self.speed


@dataclass
class _TeamOrbs:
    balance: int
    cap: int
    progress: int = 0
    next_payout: int = 3

    def start_turn(self, *, natural: bool) -> None:
        if natural:
            self.progress += 1

    def end_turn(self, *, natural: bool) -> None:
        if natural and self.progress >= 5:
            self.balance = min(self.cap, self.balance + self.next_payout)
            self.progress -= 5
            self.next_payout = min(5, self.next_payout + 1)


@dataclass(frozen=True)
class HitResult:
    multiplier: float
    critical: bool
    damage: float        # Formula result including overkill.
    hp_before: float
    hp_after: float
    target: str | None = None
    absorbed: float = 0
    recovered: float = 0        # Life restored after a lethal hit.
    redirected_from: str | None = None
    segment: int = 1

    @property
    def hp_loss(self) -> float:
        return max(0., self.hp_before + self.recovered - self.hp_after)


@dataclass(frozen=True)
class Turn:
    actor: str
    skill: str
    target: str | None      # Primary single recipient; automatic group scopes have none.
    critical: bool | None   # Single-hit compatibility. Multi-hit outcomes are in hits.
    damage: float           # Sum of raw hit damage before limiting HP loss.
    hp_before: float | None
    hp_after: float | None
    orbs_before: int
    orbs_after_cost: int
    orbs_after: int
    time: Fraction = Fraction(0)   # Absolute virtual time with a unit-length gauge.
    natural: bool = True
    hits: tuple[HitResult, ...] = ()
    scope: str | None = None
    selected_target: str | None = None
    affected_targets: tuple[str, ...] = ()   # Direct scope; see hits for transfers.
    support: tuple[SupportResult, ...] = ()
    dispelled: tuple[tuple[str, str], ...] = ()
    skipped: bool = False

    @property
    def effect_scope(self):
        return self.scope


@dataclass
class _OpenTurn:
    key: str
    natural: bool
    timed_effects: tuple
    timed_kit: list
    arrival: Fraction
    next_lap: Fraction | None
    summon_clock: object = None
    was_ghost: bool = False
    rift: bool = False
    rift_owner: str | None = None
    issued_heavenly: bool = False
    classic_magic: bool = False
    unavailable: frozenset = frozenset()


# Visible effects of unknown age: model one remaining turn, without replaying
# on-cast triggers, spending costs or inferring stacks from a shared sprite.
OBSERVED_STATES = {
    "双封":Status("观测·双封","debuff",1,seals_soul=True,seals_passive=True),
    "被动封印":Status("观测·被动封印","debuff",1,seals_passive=True),
    "缴械":Status("缴械","control",1,seals_soul=True),
    "免控":Status("观测·免控","buff",1,immune_control=True),
    "沉默":Status("沉默","control",1,silences=True),
    "混乱":Status("混乱","control",1,confuses=True),
    **{name:Status(name,"control",1,blocks_action=True,wake_on_hit=name=="睡眠")
       for name in ("冰冻","晕眩","眩晕","睡眠","深度睡眠","沉睡")},
}


class Battle:
    """Gauge arrivals give natural turns. Exact ties retain fixture input order."""

    def __init__(self, units: Sequence[Unit], orbs: OrbRules = OrbRules(), *,
                 rng: Random | None = None, rank: str | None = None,
                 rank_profiles: Mapping[str, DuelModifiers] | None = None,
                 effect_policy: EffectPolicy = community_effect_chance, mode: str = "duel"):
        if mode not in {"duel","pve"}:
            raise ValueError("Unknown battle mode")
        self.mode = mode
        self._units = {unit.key: unit for unit in units}
        if len(self._units) != len(units):
            raise ValueError("Each combatant needs a unique instance key")
        sides = dict.fromkeys(unit.side for unit in units)
        if len(sides) != 2:
            raise ValueError("A battle requires two sides")
        if rank is not None and (rank_profiles is None or rank not in rank_profiles):
            raise ValueError("Supply a calibrated or explicit fixture profile for this rank")
        self.rank = rank
        self.modifiers = DuelModifiers() if rank is None else rank_profiles[rank]
        self._rng = rng if rng is not None else Random()
        self._field = DuelField(self._units, self.modifiers, effect_policy, self._rng)
        self._orbs = {side: _TeamOrbs(orbs.initial, orbs.cap) for side in sides}
        # Preserve decimal panel speeds and simultaneous arrivals across repeated laps.
        self._gauges = {unit.key: _Gauge(Fraction(str(unit.speed))) for unit in units}
        self._time = Fraction(0)
        self._observed_laps = 0
        self._granted: deque[str] = deque()
        self._open: _OpenTurn | None = None
        self._souls = SoulHooks(self._field, self._orbs, self._rng)
        self._kit = KitState(self)
        self._field.soul_reserves = self._kit.reserves
        self._souls.open_battle(self._kit.reserves)
        self._summons = SummonBoard(self)
        self._guardians = GuardianHooks(self)
        self._original_keys = tuple(self._units)
        self._turns = TurnKits(self)
        self._forms = ReplacementHooks(self)
        self._life = LifeRules(self)
        self._rail = RailRules(self)
        self._teams = TeamRules(self)
        self._fate = FateRules(self)
        self._masakado = Masakado(self)
        self._classic = ClassicRules(self) if any(u.species in KIT_TYPES for u in units) else None
        self._field.classic = self._classic
        self._turns.opening()
        for key in self._original_keys:
            self._kit.trigger("battle_start", key)
        self._fate.opening()
        if self._classic:
            self._classic.opening()

    def clone(self, *, seed=None):
        """Snapshot even an open turn, preserving internal aliases and an independent RNG."""
        memo = {id(ICE): ICE}
        if seed is not None:
            memo[id(self._rng)] = Random(seed)
        return deepcopy(self, memo)

    def replace_loadout(self, key, *, hp, attack, defense, speed, crit, crit_damage,
                        effect_hit, effect_resist, soul):
        """Install a sampled base loadout without replaying opening effects or moving a seat."""
        old = self._units[key]
        unit = replace(old, hp=hp, attack=attack, defense=defense, speed=speed, crit=crit,
                       crit_damage=crit_damage, effect_hit=effect_hit, effect_resist=effect_resist, soul=soul)
        ratio = hp / old.hp
        self._units[key] = unit
        if key in self._masakado.kits:
            self._masakado.initial_stance(key)
        # Resampling equipment must preserve changes already made by opening
        # skills (notably Stone Princess's four separate life segments).
        self._field.max_hp[key] *= ratio
        if old.species == "石长姬" and self._classic:
            stone = self._classic.by_key.get(key)
            if stone is not None:
                stone.initial_max *= ratio
        if key in self._field.black_hp:
            self._field.black_hp[key] = self._field.black_amount(key) * ratio
        self._field.hp[key] *= ratio
        for layer in self._field.shields[key]:
            layer.amount *= ratio
        for token in self._field.barriers:
            if token[0] == key:
                self._field.barriers[token] *= ratio
        if key in self._gauges:
            self._gauges[key].speed *= Fraction(str(speed)) / Fraction(str(old.speed))

    def observe_input_phase(self, actor, observations, balances, *, progress=None, referee_laps=None):
        """Hydrate an already visible input phase. Its opening triggers already happened on screen."""
        if self._open is not None or actor not in self._gauges:
            raise ValueError("Expected a fresh world and a living observed actor")
        if referee_laps is not None:
            if type(referee_laps) is not int or referee_laps < 0:
                raise ValueError("Expected a nonnegative count of completed referee laps")
            if self.modifiers.referee_speed:
                self._observed_laps = self._field.referee_laps = referee_laps
        for key,row in observations.items():
            if key not in self._original_keys:
                continue
            if row.get("dead") is True:
                self._field.hp[key] = 0.
                self._field.shields[key].clear()
                self._field.states[key].clear()
                self._gauges.pop(key,None)
                continue
            maximum = self.max_hp_of(key)
            for field in ("hp","shield","gauge"):
                value = row.get(field)
                if value is None:
                    continue
                if not 0 <= value <= (10 if field=="shield" else 1):
                    raise ValueError("Invalid observed "+field+" ratio")
                if field=="hp":
                    self._field.hp[key] = value * maximum
                    if not value:
                        self._gauges.pop(key,None)
                elif field=="shield":
                    self._field.shields[key].clear()
                    if value and self.modifiers.shield > 0:
                        source=row.get("mirror_source")
                        if source in self._units and self._units[source].side==self._units[key].side:
                            self._field.add_shield(key,value*maximum/self.modifiers.shield,
                                turns=row.get("mirror_turns") or 2,clock_owner=source,
                                name="神镜庇佑",dispellable=False)
                        else:
                            self._field.add_shield(key, value * maximum / self.modifiers.shield)
                elif key in self._gauges:
                    self._gauges[key].position = Fraction(str(value))
            if row.get("sealed") is not None:
                self.observe_soul_seal(key,row["sealed"])
            for label in row.get("observed_states", ()):
                status = OBSERVED_STATES.get(label)
                if not status or (key==actor and status.blocks_action):
                    continue
                if status.name not in self._field.states[key]:
                    self._field.put_status(key,status,1.)
            source=row.get("serpent_source")
            if source in self._original_keys and self._units[source].side==self._units[key].side and source!=key:
                turns=max(1,min(2,int(row.get("serpent_turns",2))))
                self._field.put_status(key,Status("不洁之力","buff",turns,dispellable=False,
                    mark=True,damage_factor=1.30,speed_delta=30,taken_factor=0.),1.)
                self._field.states[key]["不洁之力"].clock_owner=source
        # Live 不耗火/减耗 must apply before checking which buttons are legal.
        # Only a visible mark supplies charges. Do not replay its cast or add
        # start-of-turn orbs to an already observed balance.
        for key,row in observations.items():
            source=row.get("dream_source")
            charges=row.get("dream_charges")
            if (source in self._gauges and key in self._gauges and charges in (1,2)
                    and self._units[source].species=="神无月" and self._units[key].side==self._units[source].side):
                from combat_kits import TimedValue
                self._field.put_status(key,Status("入梦","buff",1,dispellable=False,mark=True,
                                                 orb_discount=3,charges=charges),1.)
                self._field.states[key]["入梦"].clock_owner=source
                self._kit.fields[source,"美梦赐予"]=TimedValue("美梦赐予",1)
                self._teams.dream[source]=max(self._teams.dream[source],2)
        if self._classic:
            for kit in self._classic.owners:
                if kit.u.species=="蝉冰雪女":
                    kit.observe(observations)
        for side,value in balances.items():
            pool = self._orbs[side]
            if type(value) is not int or not 0 <= value <= pool.cap:
                raise ValueError("Invalid observed orb count")
            pool.balance = value
        if actor not in self._gauges or self.terminal_score(self._units[actor].side) is not None:
            raise ValueError("No living decision in this observation")
        if progress is not None and 0 <= progress <= 5:
            self._orbs[self._units[actor].side].progress = progress
        self._gauges[actor].position = Fraction(1)
        self._open = _OpenTurn(actor,True,self._field.timed_at_start(actor),self._kit.snapshot(actor),
                               Fraction(1),Fraction(0))
        self._open.summon_clock = self._summons.owned(actor,PAINT)
        self._open.was_ghost = actor in self._field.apparitions

    def observe_soul_seal(self, key, sealed):
        """Keep known durations. A visible seal of unknown age lasts one remaining owner turn."""
        states = self._field.states[key]
        observed_name = "观测·御魂封印"
        if sealed:
            if self._field.flag(key, "seals_soul"):
                return
            self._field.put_status(key, Status(observed_name, "debuff", 1, seals_soul=True), 1.)
            if self._open and self._open.key == key:
                active, shields, overrides = self._open.timed_effects
                self._open.timed_effects = (*active, (key, states[observed_name])), shields, overrides
        else:
            states.pop(observed_name, None)
            for entry in states.values():
                if entry.effect.seals_soul:
                    entry.effect = replace(entry.effect, seals_soul=False)

    def stance_of(self, key):
        return self._kit.stance(key)

    def fields_for(self, key):
        return {name: value.turns for (owner, name), value in self._kit.fields.items()
                if owner == key and (not value.shared_barrier or (owner, name) in self._field.barriers)}

    @property
    def trigger_log(self):
        return tuple(self._kit.log)

    def active_soul(self, key):
        return self._field.soul_of(key)

    def set_effective_soul(self, key, soul, *, turns, source=None):
        """Supply a verified temporary four-piece for one slot; sealing masks it for its own duration."""
        if soul is not None and soul not in SOUL_IDS:
            raise ValueError("Unknown four-piece soul effect")
        self._field.set_soul_override(key, soul, turns, key if source is None else source)

    def reserve_for(self, owner, name):
        return self._kit.reserves.get((owner,name),0)

    def add_summoned_unit(self, unit, *, mobile, position):
        key = unit.key
        self._units[key] = unit
        self._field.max_hp[key] = self._field.hp[key] = unit.hp
        self._field.states[key] = {}
        self._field.shields[key] = []
        if mobile:
            self._gauges[key] = _Gauge(Fraction(str(unit.speed)), position)

    def can_revive(self, key):
        return (key in self._original_keys and not self._field.living(key)
                and not (self._classic and (self._classic.standing(key) or self._units[key].species == "石长姬"))
                and key not in self._field.tombs and key not in self._fate.sacrificed and not self._teams.corpse_occupied(key))

    def revive_classic(self, key):
        if not self.can_revive(key):
            raise ValueError("该席位当前不能复活")
        self._field.hp[key] = self._field.max_hp[key]
        self._field.untargetable.discard(key)
        self._gauges[key] = _Gauge(Fraction(str(self._units[key].speed)))

    def _automatic(self, key):
        return key in self._teams.ghosts or key in self._fate.swords or key in self._fate.fate_stance

    def summon_for(self, side):
        return self._summons.slots.get(side)

    def gauge_of(self, key):
        if key in self._field.tombs:
            return Fraction()
        if key in self._teams.held_gauges:
            return self._teams.held_gauges[key].position
        slot = self._summons.bodies.get(key)
        if slot and key not in self._gauges:
            return BATH_POSITION if slot.name == BATH else Fraction()
        return self._gauges[key].position

    def _speed(self, key):
        speed = self._gauges[key].speed
        delta = sum(s.effect.speed_delta for s in self._field.states[key].values())
        if self._classic:
            delta += self._classic.total("speed", key)
        adjusted = max(Fraction(1), speed + Fraction(str(delta))) if delta else speed
        if key in self._fate.fate_stance:
            adjusted += 100
        factor = self._fate.speed(key)
        if factor != 1:
            adjusted *= Fraction(str(factor))
        if self._turns.mirror_quickens(key):
            adjusted *= Fraction(5, 4)
        group=self._teams.fusion.get(key,())
        if group:adjusted *= Fraction(100+15*len(group),100)
        return adjusted*self._teams.team_speed(key) if self._teams.banquets else adjusted

    def _travel(self, key):
        distance = self._summons.threshold(key) - self._gauges[key].position
        return max(0, distance) / self._speed(key)

    def exchange_gauge(self, acting, target):
        """Move the selected ally to the caster's arrival, and keep the ally's old progress."""
        if not self._open or self._open.key != acting or acting == target:
            raise ValueError("Exchange requires an open turn and another living unit")
        if self._field.flag(acting,"gauge_locked") or self._field.flag(target,"gauge_locked"):
            return
        a,b = self._gauges[acting],self._gauges[target]
        old = b.position
        a.position,b.position = old, self._open.arrival
        b.position = self._summons.crossing(target, old, b.position)

    def terminal_score(self, side):
        """Exact side-relative result, or None while both teams retain a fighting member."""
        if side not in self._orbs:
            raise ValueError("Unknown side")
        alive = {self._units[k].side for k in self._original_keys
                 if self._field.hp[k] > 0 and k not in self._field.tombs and k not in self._field.ember_forms}
        if len(alive) == 2:
            return None
        return float(side in alive) if alive else .5

    @property
    def next_actor(self) -> str | None:
        if self._open is not None:
            return self._open.key
        if self.terminal_score(next(iter(self._orbs))) is not None:
            return None
        if rift := self._turns.pending():
            return rift[0]
        while self._granted and self._granted[0] not in self._gauges:
            self._granted.popleft()
        if self._granted:
            return self._granted[0]
        return min(self._gauges, key=self._travel)

    def advance_gauge(self, key: str, q: float | Fraction, *, source=None) -> None:
        """Move a living unit forward by q full-gauge lengths at the current time."""
        self._shift_gauge(key, q, forward=True, source=source)

    def delay_gauge(self, key: str, q: float | Fraction, *, source=None) -> None:
        """Move a living unit back by q full-gauge lengths, stopping at the start."""
        self._shift_gauge(key, q, forward=False, source=source)

    def _shift_gauge(self, key: str, q: float | Fraction, *, forward: bool, source=None) -> None:
        if isinstance(key,str) and (key in self._teams.held_gauges or key in self._field.tombs):
            return
        if not isinstance(key, str) or (key not in self._gauges and key not in self._summons.bodies):
            raise ValueError("Select a living unit by key")
        if isinstance(q, bool) or not isinstance(q, (int, float, Fraction)):
            raise ValueError("Gauge displacement must be numeric")
        if q < 0 or (isinstance(q, float) and not isfinite(q)):
            raise ValueError("Gauge displacement must be a finite nonnegative number")
        if key not in self._gauges or self._field.flag(key,"gauge_locked"):
            return
        if self._classic and self._classic.first("gauge_immune", key, source, forward):
            return
        gauge = self._gauges[key]
        amount = Fraction(str(q))
        if forward and '牵缠' in self._field.states[key]:
            amount *= Fraction(2,5)
        if forward and '红蚀' in self._field.states[key]:
            amount /= 2
        # During the input phase the visible rail still shows the natural arrival.
        # Pre-turn pushes and pulls of that actor accrue on the next lap.
        pending = self._open if self._open and self._open.key == key else None
        if pending is not None and pending.next_lap is not None:
            old = pending.next_lap
            pending.next_lap = old + amount if forward else max(Fraction(0), old - amount)
            pending.next_lap = self._summons.crossing(key, old, pending.next_lap)
        else:
            old = gauge.position
            gauge.position = old + amount if forward else max(Fraction(0), old - amount)
            gauge.position = self._summons.crossing(key, old, gauge.position)
        if forward and self._classic and amount:
            self._classic.emit('advanced', key, amount)
        if (not forward and amount and self._open and self._open.key != key and self._turns.outside == 0
                and self._units[self._open.key].side != self._units[key].side
                and (skill := self._life.ability(key,'龙韬豹略')) and skill.max_level):
            self._turns.extra_basic(key, self._open.key, label='龙韬豹略·反击')

    def hp_of(self, key: str) -> float:
        return self._field.hp[key]

    def orbs_for(self, side: str) -> int:
        return self._orbs[side].balance

    def max_hp_of(self, key: str) -> float:
        return self._field.max_hp[key]

    def shield_of(self, key: str) -> float:
        return sum(layer.amount for layer in self._field.shields[key])

    def statuses_for(self, key: str) -> tuple[Status, ...]:
        return tuple(replace(s.effect, turns=s.turns) for s in self._field.states[key].values())

    def apply_status(self, source: str, target: str, status: Status, *, base_chance=None) -> str:
        chance = self._field.application_chance(source, target, status, base_chance)
        if chance and status.kind=='control' and self._teams.before_control(target):
            return 'immune'
        if chance and self._rail.resist_status(source, target, status):
            return 'immune'
        if self._classic and chance and status.kind == "control":
            status = self._classic.control(target, status)
        existing = status.name in self._field.states[target]
        dice = (status.negative and self._field.has_soul(target, '骰子鬼')
                and self._units[source].side != self._units[target].side)
        pre_resist = None
        if dice and chance is not None and base_chance is not None:
            pre_resist = self._field.effect_policy(base_chance, self._field.effective_hit(source), 0.)
        controlled = dice and any(s.effect.kind == 'control' for s in self._field.states[target].values())
        outcome = self._field.put_status(target, status, chance, before_resist=pre_resist)
        if outcome == 'resisted':
            if self._turns.dice_counter is None:
                self._turns.dice_counter = target
                try:
                    self._turns.extra_basic(target, source, label='骰子鬼·反击')
                finally:
                    self._turns.dice_counter = None
            return 'not_applied'
        if dice and outcome == 'applied' and status.kind == 'control' and not controlled:
            self.advance_gauge(target, .25)
        if outcome == 'applied' and status.negative and not existing and '无畏' in self._turns.by_name:
            self._fate.debuff(target)
        if self._classic and outcome == 'applied' and status.negative:
            self._classic.emit('negative', source, target)
        if outcome == 'applied' and status.kind == 'control':
            self._rail.reflected(target, status)
        return outcome

    def dispel(self, key: str, name: str) -> bool:
        had = self._rail.control(key)
        removed = self._field.dispel(key, name)
        if removed:
            self._teams.thaw(key,(name,))
            self._rail.removed_control(key,had)
        return removed

    def grant_turn(self, key: str) -> None:
        """Schedule an extra turn ahead of the next natural arrival, preserving gauge progress."""
        if key not in self._gauges or self.next_actor is None:
            raise ValueError("A grant requires a living unit in an ongoing battle")
        self._granted.append(key)

    def begin_turn(self) -> str:
        """Open the displayed turn once so callers can inspect orbs after start effects."""
        key = self.next_actor
        if key is None:
            raise ValueError("The battle has ended")
        if self._open is None:
            self._souls.hidden_hits.clear()
            queued = self._turns.pending()
            natural = not self._granted and not queued
            if natural:
                elapsed = self._travel(key)
                self._time += elapsed
                # The referee advances on the same clock as natural turns. Extra
                # turns and time rifts do not advance this clock or award laps.
                if self.modifiers.referee_speed:
                    self._field.referee_laps = self._observed_laps + int(self._time * self.modifiers.referee_speed)
                for moving, gauge in self._gauges.items():
                    old = gauge.position
                    gauge.position += self._speed(moving) * elapsed
                    gauge.position = self._summons.crossing(moving, old, gauge.position)
            elif queued:
                self._turns.rifts.popleft()
            else:
                self._granted.popleft()
            arrival = self._gauges[key].position
            self._open = _OpenTurn(key, natural, self._field.timed_at_start(key),
                                   self._kit.snapshot(key), arrival, Fraction(0) if natural else None)
            actor = self._units[key]
            converted = self._turns.consume_glory(actor.side, target=key) if natural else None
            if queued or converted:
                self._open.rift = True
                self._open.rift_owner = (queued or converted)[1]
                self._open.natural = False
                return key
            if self._classic:
                self._classic.emit("before", key)
            self._fate.before(key)
            self._teams.start(key)
            self._forms.start(key)
            self._life.before(key)
            self._rail.before(key)
            self._turns.before(key)
            self._open.summon_clock = self._summons.owned(key, PAINT)
            self._open.was_ghost = key in self._field.apparitions
            self._guardians.start_turn(key)
            self._summons.on_start(key)
            self._orbs[actor.side].start_turn(natural=natural and key not in self._summons.bodies
                                              and "封札" not in self._field.states[key])
            self._kit.trigger("pre_turn",key)
            if self._field.living(key):
                self._teams.after_start_damage(key)
                old_orbs=self.orbs_for(actor.side)
                self._souls.start_turn(actor)
                reserve=self._teams.field_owner('愿满夜',actor.side)
                if reserve and self._teams.abilities['愿满夜'][reserve].max_level and self.orbs_for(actor.side)>old_orbs:
                    token=(reserve,'愿力')
                    transfer=min(8-self._kit.reserves.get(token,0),self.orbs_for(actor.side)-old_orbs)
                    self._kit.reserves[token]=self._kit.reserves.get(token,0)+transfer
                    self._orbs[actor.side].balance-=transfer
        return key

    def use_heavenly_might(self, target):
        """Issue an optional allied command while keeping the same open turn and gauge."""
        key = self.begin_turn()
        return self._forms.heavenly(key,target)

    def _leave_arrival(self):
        opened = self._open
        if opened.next_lap is not None:
            if opened.key in self._gauges:
                self._gauges[opened.key].position = opened.next_lap
            opened.next_lap = None

    def _end_turn(self, actor, dealt_damage, *, acted=True):
        self._leave_arrival()
        opened = self._open
        if opened.rift:
            if self._life.pending_breath:
                self._life.finish_breaths()
            if opened.rift_owner==actor.key:
                self._masakado.end_rift(actor.key)
            self._open = None
            return False, ()
        if self._classic:
            self._classic.emit("after", actor, opened.classic_magic)
        self._souls.proc_owners.clear()
        self._fate.after(actor.key)
        self._life.after(actor.key)
        self._rail.after(actor.key)
        self._turns.finish_meals(actor.key)
        self._forms.after_turn(actor.key)
        self._turns.finish_mirror(actor)
        if self._field.living(actor.key):
            self._kit.trigger("post_turn",actor.key)
        dispelled = self._souls.end_turn(actor, dealt_damage)
        if actor.key in self._gauges and self.next_actor is not None and self._souls.wheel_turn(actor):
            self.grant_turn(actor.key)
        had_control = self._rail.control(actor.key)
        expired = self._field.expire(actor.key, opened.timed_effects, on_shield_end=self._turns.shield_ended)
        self._teams.thaw(actor.key, (s.name for s in expired))
        self._souls.expired(actor.key, expired)
        if self._classic and expired:
            self._classic.emit("after_expire", actor.key, {s.name for s in expired})
        self._rail.removed_control(actor.key,had_control)
        prior_stance=self.stance_of(actor.key)
        self._kit.expire(opened.timed_kit)
        if prior_stance=='驭魂' and self.stance_of(actor.key)!='驭魂':
            self._fate.ride_resist.discard(actor.key)
        self._teams.end(actor.key,prior_stance)
        self._orbs[actor.side].end_turn(natural=opened.natural and actor.key in self._original_keys)
        self._summons.on_end(actor.key, acted)
        self._guardians.end_ghost(actor.key, opened.was_ghost)
        if self._life.pending_breath:
            self._life.finish_breaths()
        self._souls.end_bout_hits(actor.key)
        self._open = None
        return opened.natural, dispelled

    def skip_turn(self) -> Turn:
        """Consume and log the turn of a unit that currently cannot act."""
        key = self.next_actor
        if key is None:
            raise ValueError("Only an action-blocked unit can skip its turn")
        if self._field.living(key) and not self._field.blocked(key):
            actor=self._units[key]
            if actor.unit_kind!='summon' or self._open is None or any(self.legal_selections(actor,s) for s in actor.skills):
                raise ValueError("Only an action-blocked unit can skip its turn")
        self.begin_turn()
        actor = self._units[key]
        pool = self._orbs[actor.side]
        before = pool.balance
        if self._field.living(key) and not self._open.rift:
            self._kit.trigger("after_free_action",key)
        natural, dispelled = self._end_turn(actor, False, acted=False)
        return Turn(key, "", None, None, 0, None, None, before, before, pool.balance,
                    time=self._time, natural=natural, dispelled=dispelled, skipped=True)

    def _take_damage(self, key, amount, multiplier, critical, segment, bypass, hp_factor, redirected_from=None,
                     *, ignore_souls=False, double_shields=False, source=None, unmitigated=None, shareable=True, fixed=False):
        field = self._field
        before = field.hp[key]
        if "不洁之力" in field.states[key] or "沉眠" in field.states[key]:
            return HitResult(multiplier,False,0.,before,before,key,redirected_from=redirected_from,segment=segment)
        if not fixed:
            amount *= self._summons.received(key)
            if key in self._masakado.mastered_burst:
                amount *= 1-.07*self._masakado.defeats[key]
        ward = self._teams.use_ward(key,amount) if amount>0 and key in self._teams.fox_guards else 0.
        if self._classic:
            ward += self._classic.absorb(key, amount-ward, source)
        wall = min(amount-ward, field.iron.get(key,0.))
        if wall:
            field.iron[key] -= wall
        armor = ward + wall + (self._forms.absorb(key, amount-wall-ward) if source is not None else 0.)
        shield = 0 if bypass or before == 0 else field.absorb(
            key, (amount - armor) * (2 if double_shields else 1), on_break=self._turns.shield_ended)
        absorbed = armor + shield
        if double_shields:
            amount += shield / 2
        # 破势 and 狂骨 are damage-dealt bonuses; only the portion past the shield benefits.
        # Summing several shield layers can overshoot by a floating-point ulp.
        remaining = max(0., amount - absorbed) * hp_factor
        direct = remaining if unmitigated is None or not amount else unmitigated * remaining/amount
        if shareable and self._life.flowers:
            shared = self._life.share(key, remaining)
            direct *= shared/remaining if remaining else 0.
            remaining = shared
        hp_damage = self._turns.defer(key, self._life.black_damage(key, source, remaining, direct))
        before = field.hp[key]
        if hp_damage > 0:
            field.shift_life(key, -hp_damage)
        recovered = 0.0
        if before > 0 and field.hp[key] == 0:
            self._teams.lethal_lock(key,source)
            recovered = self._forms.lethal(key, source) or self._teams.rescue(key) or self._fate.rescue(key) or self._life.rescue(key) or self._rail.save_sword(key,source)
            if not recovered and self._classic:
                recovered = self._classic.first("rescue", key) or 0.
            if not recovered and not ignore_souls:
                recovered = self._souls.save_from_lethal(key)
            if not recovered and field.states[key].pop("占卜之印·复活",None):
                # Short-horizon approximation of the next-action revival. Consume only once.
                recovered = field.hp[key] = .14 * field.max_hp[key]
            if not recovered:
                death_position=self.gauge_of(key)
                if self._classic:
                    self._classic.emit("death", key)
                if not (self._classic and self._classic.standing(key)) and not self._guardians.enter_ghost(key):
                    self._gauges.pop(key, None)
                self._souls.death(key)
                if self._masakado.kits:
                    self._masakado.on_defeat(key)
                self._life.death(key)
                self._fate.death(key, death_position)
                self._teams.death(key,death_position)
                self._rail.unlock(key)
                self._summons.on_death(key)
                self._field.clear_last_enemy_marks()
        if field.hp[key] == 1:
            self._fate.award_at_one(key)
        hit = HitResult(multiplier, critical, absorbed + hp_damage, before, field.hp[key], key,
                        absorbed, recovered, redirected_from, segment)
        self._teams.crossed_hp(key,before)
        self._guardians.loss(key, hit.hp_loss)
        self._summons.hit(hit, can_transfer=redirected_from is None)
        return hit

    def resolve_kit_attack(self, actor, skill, row, targets, selected):
        """Supply a kit's variable ratios and recipients to the shared segment resolver."""
        if skill.name == "菩提愿" and skill.max_level:
            field = self._kit.fields.get((actor.key, "明香境"))
            if field and field.turns is not None:
                field.turns += 1
            missing = sum(self._units[k].side != actor.side and not self._field.living(k)
                          for k in self._original_keys)
            row = {**row, "multipliers": [1. + .12 * min(5, missing)]}
        if skill.name == "无界拓印" and skill.max_level:
            hits = list(self._declared_hits(actor, skill, row, targets, selected))
            locked = tuple(k for k in targets if self._field.living(k) and "心锁" in self._field.states[k])
            if locked and self._field.living(actor.key):
                hits.extend(self._declared_hits(actor, skill, {**row, "multipliers": row["multipliers"][:2]},
                                                locked, selected))
            for key in locked:
                state = self._field.states[key].get("心锁")
                if state and self._field.lock_casters.get(key) == actor.key:
                    state.turns = state.effect.turns
            return tuple(hits)
        if skill.name=='断末无铭' and skill.max_level:
            for key in targets:
                self._kit.apply(actor,skill,dict(type='dispel_buff',count=1),key,selected)
        if skill.name == '审判仪式' and actor.key in self._fate.saved_body:
            row = {**row, 'multipliers':[self._fate.judgement(actor,skill)]}
        if skill.name == '寂光映月' and skill.max_level and self._teams.wish_spent[actor.key] >= 12:
            row = {**row, 'ignore_target_souls':True, 'ignore_passive':True}
            hits = self._declared_hits(actor,skill,row,targets,selected)
            if self._teams.wish_spent[actor.key] >= 24 and self._field.living(actor.key):
                active = tuple(k for k in targets if self._field.living(k))
                hits += self._declared_hits(actor,skill,{**row,'multipliers':[1.53]},active,selected)
            return hits
        if skill.name=="骄阳长明":
            return self._masakado.burst(actor,skill,row,targets,selected)
        if skill.name=='终式·破空':
            group=self._teams.fusion.get(actor.key,())
            self._field.restore(actor.key,self._teams.native[actor.key].attack)
            initial=sum(self._units[k].side==actor.side for k in self._original_keys)
            count=len(targets)
            if not count:return ()
            d=max(0.,1-.12*max(0,initial-count))/count
            last=(0.,1.,2.,3.60)[len(group)]
            row={**row,'multipliers':[3*d,3*d,3*d*(1+last)]}
        if skill.name=='刹那莲华绽放' and self._open and not self._open.rift and self._open.key==actor.key:
            hits=list(self._declared_hits(actor,skill,row,targets,selected))
            for target,owner in self._teams.lotus.items():
                if owner==actor.key and self._field.living(target) and '金莲' in self._field.states[target]:
                    hits.extend(self._declared_hits(actor,skill,{**row,'multipliers':row['multipliers']*2},(target,),target))
            return tuple(hits)
        if skill.name in {'森之契', '鹿角冲撞'} and selected is not None:
            return self._rail.charge(actor,skill,row,selected)
        if skill.name == '斩' and selected is not None:
            hits = list(self._declared_hits(actor,skill,row,(selected,),selected))
            others = [k for k in self._field.targets(actor,'all_enemies',None) if k != selected]
            if others and self._field.living(actor.key):
                victim = min(others,key=lambda k:self.hp_of(k)/self.max_hp_of(k))
                hits.extend(self._declared_hits(actor,skill,row,(victim,),victim))
            return tuple(hits)
        if skill.name == "天雷万象" and selected is not None:
            advantage = max(0., self.max_hp_of(selected) / self.max_hp_of(actor.key) - 1.)
            steps = int(advantage * 10 + 1e-9)
            bonus = min(.8 if skill.max_level else .5, .03 * steps)
            upgraded = self._turns.by_name.get("神之领域",{}).get(actor.key)
            fighting_spirit = bool(upgraded and upgraded.max_level and not any(s.name=="雷盾" for s in self._field.shields[actor.key]))
            if fighting_spirit:
                bonus = min(1., .03 * steps)
            row = {**row, "multipliers":[(r + (.20 if fighting_spirit else 0)) * (1 + bonus) for r in row["multipliers"]]}
        if skill.mechanic == "tide_recall":
            lance = self._summons.owned(actor.key, LANCE)
            row = {**row, "multipliers": [1.2 + lance.sorrow]}
        flower = self._summons.rules.get(actor.key, {}).get("flower")
        if not flower or self._field.flag(actor.key, "seals_passive"):
            return self._declared_hits(actor, skill, row, targets, selected)
        if skill.mechanic != "snow_slash":
            if skill.scope == "enemy":
                self._summons.blades[actor.key] = min(3, self._summons.blades[actor.key] + 1)
            return self._declared_hits(actor, skill, row, targets, selected)
        hits = []
        for segment, ratio in enumerate(row["multipliers"], 1):
            enemies = self._field.targets(actor, "all_enemies", None)
            if not enemies or not self._field.living(actor.key):
                break
            if selected not in enemies:
                if not skill.max_level:
                    break
                selected = min(enemies, key=self.hp_of)
            if self._summons.blades[actor.key] >= 2:
                self._summons.blades[actor.key] -= 2
                splash = 1.08 if skill.max_level else .88
                shot = dict(type="damage", multipliers=[splash * (1.5 if skill.max_level else 1)],
                            splash=True, splash_multiplier=splash)
                direct = self._direct_hits(actor, MultiHit(skill.name, tuple(shot["multipliers"]), 0, "all_enemies"),
                                           enemies, self.orbs_for(actor.side), shot, selected)
            else:
                self._summons.blades[actor.key] += 1
                direct = self._declared_hits(actor, skill, {**row, "multipliers": [ratio]}, (selected,), selected)
            hits.extend(replace(hit, segment=segment) for hit in direct)
        return tuple(hits)

    def _declared_hits(self, actor, skill, effect, targets, selected):
        # Reuse the same mitigation, critical, redistribution, shield, HP and soul pipeline.
        single = (effect.get("recipient") in {"selected","turn_actor"} or skill.scope=="enemy")
        shape = MultiHit(skill.name, tuple(effect["multipliers"]), 0, "enemy" if single else "all_enemies",
                         effect.get("true_damage",False),effect.get("pierces_shield",False))
        return self._direct_hits(actor,shape,targets,self.orbs_for(actor.side),effect,selected)

    def _caster_crit(self, actor):
        key = actor.key
        crit = actor.crit + (.30 if key in self._forms.form_used or key in self._forms.attachments else 0.)
        if getattr(self._turns.by_name.get('无畏', {}).get(key), 'max_level', False):
            crit += .01 * len(self._fate.intent.get(key, ()))
        if '狐影·降暴' in self._field.states[key]:
            crit -= .30
        if '钱响叮当·降暴' in self._field.states[key]:
            crit -= .20
        cd = actor.crit_damage
        if "秘术·豹眼" in self._field.states[key]:
            cd += .30
        if "秘术·影分身" in self._field.states[key]:
            crit += .30
        if '愿佑' in self._field.states[key]:
            cd += self._teams.boon.get(key, (0., 0.))[1]
        if key in self._teams.wish_spent:
            cd += min(1.2, .05*self._teams.wish_spent[key])
        if '毁灭·加护' in self._field.states[key]:
            cd += .5
        if actor.species == '石长姬' and self._classic and (kit := self._classic.by_key.get(key)):
            cd, crit = max(cd, kit.floor(0)), max(crit, kit.floor(3))
        return cd, crit

    def _direct_hits(self, actor, skill, targets, balance, effect=None, selected=None):
        indirect = bool(effect and effect.get("indirect"))
        stasis = (self._open and self._open.rift and self._open.key == actor.key and skill.name == "烬时之斩"
                  and self._turns.by_name[skill.name][actor.key].max_level)
        ignore_souls = indirect or bool(effect and effect.get("ignore_souls"))
        ignore_passive = stasis or bool(effect and effect.get("ignore_passive"))
        ignore_target = stasis or ignore_souls or bool(effect and effect.get("ignore_target_souls"))
        isolated = (skill.name == '骁浪海作斩' and self._classic and
                    (caster := self._classic.by_key.get(actor.key)) and caster.maxed)
        guard = self._souls.guardian(self._units[targets[0]]) if targets and skill.scope == "enemy" and not ignore_target and not isolated else None
        double_shields = bool(effect and effect.get("double_shields"))
        bypass = skill.true_damage or skill.pierces_shield
        hits = []
        scope = self._souls.wood_attack
        wood = scope[2] if scope and scope[:2] == (actor.key,skill.name) else set()
        start_tombs = {k for k in targets if k in self._field.tombs}
        is_basic = effect.get('type')=='basic' if effect else self._basic(skill)
        blocked_basics = {}
        if not indirect:
            self._rail.before_attack(actor,skill)
        for segment, main_ratio in enumerate(skill.multipliers, 1):
            group = object() if self._classic else None
            for key in targets:
                if self._classic:
                    self._classic.hit_group = group
                if not self._field.living(actor.key) and not (effect and effect.get("posthumous")):
                    break
                if ((key in self._field.tombs) != (key in start_tombs) or key in self._field.apparitions
                        or (effect and not self._field.living(key))):
                    continue
                commanded_key = key
                if self._classic and not ignore_passive and not isolated:
                    key = self._classic.first("redirect", key) or key
                target = self._units[key]
                multiplier = main_ratio
                if effect and effect.get("splash") and commanded_key != selected:
                    splash = effect["splash_multiplier"]
                    multiplier = splash[segment-1] if isinstance(splash,(list,tuple)) else splash
                    if not multiplier:
                        continue
                if self._classic:
                    multiplier += self._classic.total("ratio", actor.key, skill.name)
                # Adjust the damage multiplier for each fully marked
                # recipient. The reduced strike reaches shields and sharing too.
                full_black = (self._field.hp[key] > 0 and key in self._field.black_hp
                              and self._field.hp[key] - self._field.black_amount(key) <= 1e-9)
                if (full_black and skill.name in ("龙叱", "飞龙行道")
                        and self._life.ability(actor.key, "龙息之力")
                        and target.unit_kind != "monster"):
                    multiplier *= .30
                fixed = effect.get("fixed_amount") if effect else None
                if fixed is not None:
                    critical, amount, raw_damage, hp_factor = False, fixed, fixed, 1.
                    position = self.gauge_of(key) if self._field.living(key) else Fraction()
                else:
                    if skill.true_damage:
                        critical, crit_factor, defense_factor = False, 1.0, 1.0
                    else:
                        # Original direct-hit formula and one independent crit draw per segment/recipient.
                        forced = (indirect and self._field.effective_defense(target)==0 or
                                  actor.species=='山风' and skill.name in {'风','斩'})
                        crit_resist = float(bool(self._rail.skill(key,'烈') or '真剑·暴抗' in self._field.states[key]))
                        if self._classic:
                            crit_resist -= self._classic.total("crit_delta", actor.key, key)
                        cd, crit = self._caster_crit(actor)
                        critical = actor.species != '季' and (forced or self._rng.random() < max(0., min(1., crit - crit_resist)))
                        if self._classic and critical:
                            cd += self._classic.total("crit_bonus", actor.key, key)
                        crit_factor = max(0.,cd) if critical else 1.0
                        # Raw damage ignores positive DEF before absorption
                        # when no red life remains. Partial bars split in LifeRules.
                        defense = 0. if full_black else self._field.effective_defense(target)
                        if self._classic:
                            defense = max(0., defense - self._classic.total("defense_ignore", actor.key))
                            if self._classic.listeners["target_ignore"]:
                                defense = max(0., defense - self._classic.total("target_ignore", actor.key, key))
                        if effect and effect.get("ignore_defense"):
                            defense = max(0., defense - effect["ignore_defense"])
                        if self._fate.destroy:
                            defense = max(0., defense - self._fate.ignore_defense(actor.key))
                        if effect and effect.get("extra_starfire"):
                            defense = max(0., defense - 200)
                        defense_factor = 300 / (300 + defense)
                    base = self._field.effective_attack(actor)
                    if effect:
                        base = self._kit.basis(effect.get("basis","caster_attack"),actor,key)
                        if "scale_counter" in effect:
                            base *= self._kit.counters[(actor.key,effect["scale_counter"])]
                    if self._classic and self._classic.listeners['attack_floor'] and (not effect or effect.get('basis','caster_attack')=='caster_attack'):
                        base=max(base,self._classic.total('attack_floor',actor.key))
                    amount = base * multiplier
                    if actor.key in self._forms.form_used:
                        mark = (actor.key, key)
                        if mark in self._forms.fire_marks:
                            self._forms.fire_marks.remove(mark)
                            amount *= 2
                        else:
                            self._forms.fire_marks.add(mark)
                    if effect and "raw_cap" in effect:
                        amount = min(amount, effect["raw_cap"])
                    if effect and "cap_attack" in effect:
                        amount = min(amount,actor.attack*effect["cap_attack"])
                    amount *= crit_factor * self._turns.damage_factor(actor, skill) * self._teams.outgoing(actor.key)
                    if self._rail.skill(actor.key,'烈'):
                        amount *= 1 + .5*(1-self.hp_of(key)/self.max_hp_of(key))
                    if self._rail.blocks[actor.key]:
                        amount *= 1+.2*self._rail.blocks[actor.key]
                    for state in self._field.states[actor.key].values():
                        amount *= state.effect.damage_factor
                    amount *= self.modifiers.damage_taken * self._field.aura_factor(actor.key,'damage')
                    if not skill.true_damage:
                        amount *= self._field.referee_damage
                    if self._fate.intent or '沉沦' in self._field.states[key]:
                        amount *= self._fate.offense(actor.key,key)
                    if self._open and self._open.issued_heavenly and self._open.key == actor.key:
                        amount = 0.
                    if self._classic:
                        amount *= self._classic.factor("outgoing", actor.key)
                        if not critical and self._classic.listeners["noncrit_bonus"]:
                            amount += self._classic.total("noncrit_bonus", actor.key, amount)
                    if self._souls.spell_bonus == (actor.key, skill.name):
                        amount *= 1.40
                    raw_damage = amount
                    amount *= defense_factor * self._field.aura_factor(key,'taken')
                    sword = not ignore_passive and self._rail.skill(key,'真剑·韧心')
                    if sword:
                        amount *= .70 if sword.max_level else .80
                        if is_basic and not indirect:
                            if key not in blocked_basics:
                                blocked_basics[key] = self._rail.prevent_basic(key,actor.key)
                            if blocked_basics[key]:
                                amount = raw_damage = 0.
                    amount *= self._kit.stance_taken_factor(key)
                    for state in self._field.states[key].values():
                        amount *= state.effect.taken_factor
                    amount *= self._forms.starfire_factor(actor.key, key)
                    amount *= self._summons.damage_factors(actor.key, key, is_basic, skill.scope == "all_enemies")
                    amount = self._teams.receive(key,actor.key,is_basic,amount) * self._fate.taken(key,skill.scope=='all_enemies')
                    position = self.gauge_of(key) if self._field.living(key) else Fraction()
                    hp_factor = 1. if ignore_souls else self._souls.outgoing(actor, key, balance) * self._souls.hit_factor(actor.key, key)
                if self._classic and fixed is None:
                    if self._classic.listeners["body_factor"]:
                        hp_factor *= self._classic.factor("body_factor", actor.key, key, indirect)
                    amount = self._classic.incoming(key, actor.key, amount, skill.scope == "enemy", indirect)
                if self._field.loans and any(t == actor.key for t,_ in self._field.loans.values()):
                    # The cap is a 140% bonus on top of the original damage.
                    hp_factor = min(hp_factor, 2.40)
                start_hit = len(hits)
                dangerous = key in self._rail.danger and not indirect
                # Snapshot pre-absorption damage and the recipient's
                # current rebound rate. A newly triggered ward applies next hit.
                ward = self._field.states[key].get("金刚经")
                rebound = prior_black = 0.
                if (ward and amount > 0 and fixed is None and not indirect
                        and actor.key != key and self._teams.burn_owner != actor.key
                        and "不洁之力" not in self._field.states[actor.key]):
                    rate = ward.effect.reflect_rate
                    if rate:
                        rebound = max(1., amount * rate)
                        prior_black = self._field.black_amount(key)
                if fixed is None and guard is not None and guard != key and not dangerous and self._field.living(guard) and self._field.living(key):
                    mitigated = amount * (1 - GUARD_REDUCTION)
                    share = mitigated * GUARD_SHARE
                    hits.append(self._take_damage(key, mitigated - share, multiplier, critical,
                                                  segment, bypass, hp_factor, double_shields=double_shields, source=actor.key))
                    hits.append(self._take_damage(guard, share, multiplier, False, segment,
                                                  bypass, hp_factor, redirected_from=key, double_shields=double_shields, source=actor.key))
                else:
                    hits.append(self._take_damage(key, amount, multiplier, critical, segment, bypass or dangerous, hp_factor,
                                                  ignore_souls=ignore_target or dangerous, double_shields=double_shields, source=actor.key,
                                                  unmitigated=raw_damage, shareable=not indirect and not dangerous and not isolated, fixed=fixed is not None))
                direct = hits[-2] if hits[-1].redirected_from else hits[-1]
                if fixed is None and not ignore_souls and direct.hp_loss > 0:
                    self._souls.record_hp_hit(actor.key, key)
                if (rebound and self._field.living(actor.key)
                        and self._field.black_amount(key) <= prior_black):
                    # Cancel rebound for a converted hit. Rebound is a
                    # source HP adjustment and cannot start a second attack.
                    self._take_damage(actor.key, rebound, 1., False, segment, True,
                                      1., shareable=False, fixed=True)
                if dangerous and key in self._rail.danger:
                    owner,count = self._rail.danger[key]
                    if count==1:
                        del self._rail.danger[key]
                        self._field.states[key].pop('危',None)
                    else:
                        self._rail.danger[key] = (owner,count-1)
                if direct.damage and 'after_hit' in self._kit.hooks and not indirect:
                    self._kit.trigger('after_hit', actor.key, (key,), key)
                self._rail.after_hit(key)
                if self._fate.has_pursuit:
                    self._fate.pursue(key,direct.hp_before)
                self._turns.hit(actor, direct)
                if key in self._masakado.kits and direct.damage>0 and not indirect and not ignore_passive:
                    self._masakado.on_hit(key)
                self._forms.hit(key, actor.key, direct.hp_loss == 0, secondary=indirect or ignore_passive)
                if self._field.living(key):
                    if not ignore_souls and direct.hp_loss > 0 and self._field.living(actor.key):
                        for soul in self._field.effective_souls(actor.key):
                            control = self._souls.control_hit(actor, soul)
                            if control and self._field.living(actor.key) and self._field.living(key):
                                self.apply_status(actor.key, key, control[0], base_chance=control[1])
                    if direct.critical and not ignore_target and not dangerous:
                        self._souls.reactive_shield(key, actor.key)
                    if direct.damage > 0 and not self._guardians.countering and not indirect:
                        for name, state in list(self._field.states[key].items()):
                            if state.effect.wake_on_hit:
                                self._field.states[key].pop(name)
                    if (effect and "on_hit_status" in effect and key not in self._field.apparitions
                            and self._field.living(actor.key) and self._field.living(key)):
                        self.apply_status(actor.key, key, Status(**effect["on_hit_status"]),
                                          base_chance=effect["on_hit_chance"])
                    if not ignore_passive and not indirect and direct.damage > 0:
                        self._guardians.direct_hit(key)
                elif direct.hp_before > 0:
                    self._summons.on_kill(actor, key, position)
                if not indirect and (not ignore_souls or not ignore_target):
                    bonus = self._souls.after_contact(self,actor,key,direct,wood,offensive=not ignore_souls,
                                                      defensive=not ignore_target)
                    if bonus is not None:
                        hits.append(bonus)
                if self._classic and not ignore_passive:
                    for landed in hits[start_hit:]:
                        self._classic.emit("hit", actor.key, landed, skill.scope == "enemy", indirect)
            if not stasis:
                self._forms.resolve()
                self._guardians.resolve()
            if not self._field.living(actor.key) and not (effect and effect.get("posthumous")):
                break
        if hits and self._classic:
            self._classic.emit('end_attack',actor.key)
        return tuple(hits)

    def act_observed(self,label,seat_keys):
        """Map a replay command's side/slot to a battle unit and its effect scope to recipients."""
        actor = self.next_actor
        if actor is None:
            raise ValueError("No active turn for the replay command")
        command = label["command_target"]
        chosen = None
        if command["mode"] == "select_unit":
            chosen = seat_keys.get((command.get("side"), command.get("slot_id")))
            if chosen is None:
                raise ValueError("The command target has no registered battle seat")
        elif command["mode"] == "select_self":
            chosen = actor
        elif command["mode"] != "no_unit_choice":
            raise ValueError("Unknown replay command")
        skill = next((s for s in self._units[actor].skills if s.name == label["skill"]), None)
        if skill is None:
            raise ValueError("The current actor does not have the observed skill")
        if command["mode"]=="select_self" and skill.selection_scope!="self" and skill.scope!="self":
            raise ValueError("Skill does not select the caster")
        immediate = label.get("effect_scope")
        if label.get("effect_timing") == "status_trigger":
            immediate = skill.selection_scope or skill.scope
        if immediate and skill.scope != immediate:
            raise ValueError("Replay effect scope differs from the simulated action")
        return self.act(skill.name, chosen)

    def command_skills(self, actor):
        """Battle-only follow-ups do not change the equipped skill catalogue."""
        if not self._classic:
            return actor.skills
        from combat_bonds import commands
        return commands(self, actor)

    def _cast_targets(self, actor, skill, target_key):
        if self._open and actor.key==self._open.key and skill.name in self._open.unavailable:
            raise ValueError("本回合技能未亮起")
        if skill.name == "花烬":
            from combat_bonds import seed_owner
            owner = seed_owner(self, actor.key)
            if not owner or target_key not in owner.seeds:
                raise ValueError("花烬需要一名携带溟种的友方")
        if "缴械" in self._field.states[actor.key] and self._basic(skill):
            raise ValueError("缴械时无法普攻")
        if "言灵·缚·束缚" in self._field.states[actor.key]:
            if not self._basic(skill) or target_key is not None:
                raise ValueError("束缚时只能普攻破缚")
            return ()
        if not self._automatic(actor.key) and self._field.flag(actor.key, "confuses"):
            if not self._basic(skill) or target_key == actor.key or not self._field.living(target_key) or target_key in self._field.untargetable:
                raise ValueError("混乱时随机普攻其他存活目标")
            return (target_key,)
        if isinstance(skill, DeclaredSkill):
            self._kit.check(actor, skill, target_key)
            self._summons.check(actor, skill, target_key)
        body = self._summons.bodies.get(actor.key)
        if body and body.name == FLOWER:
            enemies = self._field.targets(actor, "all_enemies", None)
            if target_key != min(enemies, key=self.hp_of, default=None):
                raise ValueError("璃刃 selects the lowest current HP")
        elif self._field.flag(actor.key, "silences") and (skill.cost or isinstance(skill, SupportSkill)):
            raise ValueError("Silence permits only a basic attack")
        selection = skill.selection_scope
        if skill.name=='归源术' and target_key in self._teams.fusion.get(actor.key,()):return (target_key,)
        if skill.name in {'息吹','醒时花'} and self.can_revive(target_key):
            return (target_key,)
        if selection == "any":
            if target_key is None or not self._field.visible_to(actor,target_key) or not self._field.living(target_key) or target_key in self._field.untargetable:
                raise ValueError("请选择一个可用的单位")
            return (target_key,)
        if selection:
            if selection not in {"enemy", "ally", "self"}:
                raise ValueError("Invalid primary selection scope")
            if selection == "self" and target_key != actor.key:
                raise ValueError("Select the caster")
            self._field.targets(actor, selection, target_key)
        return self._field.targets(actor, skill.scope, target_key)

    @staticmethod
    def _basic(skill):
        return skill.kind == "basic" if isinstance(skill, DeclaredSkill) else not isinstance(skill, SupportSkill) and skill.cost == 0

    def current_skill(self, actor, skill):
        """Select a form without mutating the template shared by rollout clones."""
        if skill.name == "殛尽黄泉" and ("溟花" in self._field.states[actor.key] or
                (self._open is None and "沉眠" in self._field.states[actor.key]
                 and not self._turns.pending())):
            return replace(skill, selection_scope="enemy")
        if skill.name == "寂灭现前" and self._classic and actor.species == "市加美":
            if self._classic.by_key[actor.key].phantoms < 5:
                return replace(skill, scope="all_allies", selection_scope=None)
            return replace(skill, cost=3)
        return skill

    def legal_selections(self, actor, skill):
        """Enumerate canonical commands for an already opened turn, using act's checks and payment."""
        if self._open is None or self._open.key != actor.key:
            raise ValueError("Open the acting unit's turn before listing selections")
        skill = self.current_skill(actor, skill)
        if "言灵·缚·束缚" in self._field.states[actor.key]:
            return (None,) if self._basic(skill) and "缴械" not in self._field.states[actor.key] else ()
        if not self._automatic(actor.key) and self._field.flag(actor.key, "confuses"):
            if not self._basic(skill):
                return ()
            if isinstance(skill, DeclaredSkill):
                try:
                    self._kit.check(actor, skill, None)
                except ValueError:
                    return ()
            return (None,)
        cost, _, reserves = self._kit.payment(actor, skill)
        if self.orbs_for(actor.side) + sum(self._kit.reserves[key] for key in reserves) < cost:
            return ()
        scope = skill.selection_scope or skill.scope
        if scope == "any":
            choices = tuple(k for k in self._units if self._field.living(k))
        elif skill.name=='归源术':
            choices=tuple(k for k in self._units if self._teams.can_merge(actor.key,k))
        elif skill.name in {'息吹','醒时花'}:
            choices = tuple(k for k in self._original_keys if self._units[k].side == actor.side and self.can_revive(k))
        elif scope in {"enemy", "ally"}:
            choices = self._field.targets(actor, "all_enemies" if scope == "enemy" else "all_allies", None)
        else:
            choices = (actor.key,) if scope == "self" else (None,)
        permitted = []
        for key in choices:
            try:
                self._cast_targets(actor, skill, key)
            except ValueError:
                continue
            permitted.append(key)
        return tuple(permitted)

    def act(self, skill_name: str, target_key: str | None = None) -> Turn:
        """Pay once and resolve the scope. A clicked unit and an effect recipient may differ."""
        actor_key = self.next_actor
        if actor_key is None:
            raise ValueError("The battle has ended")
        actor = self._units[actor_key]
        if not self._field.living(actor_key):
            return self.skip_turn()
        if self._field.blocked(actor_key):
            raise ValueError("The actor cannot act; consume its turn with skip_turn()")
        skill = next((candidate for candidate in self.command_skills(actor) if candidate.name == skill_name), None)
        if skill is None:
            raise ValueError("The current actor does not have this skill")
        skill = self.current_skill(actor, skill)
        selection = skill.selection_scope
        if (skill.name == "殛尽黄泉" and selection == "enemy" and target_key is None
                and not self._field.flag(actor_key, "confuses")):
            # The former untargeted AoE API is unambiguous only against one enemy.
            choices = self._field.targets(actor, "all_enemies", None)
            if len(choices) == 1:
                target_key = choices[0]
        if ("言灵·缚·束缚" not in self._field.states[actor_key] and not self._automatic(actor_key)
                and self._field.flag(actor_key, "confuses")):
            if isinstance(skill, DeclaredSkill):
                self._kit.check(actor, skill, None)
            if target_key is not None or not self._basic(skill):
                raise ValueError("混乱时只能执行无手选的随机普攻")
            candidates = [k for k in self._units if k != actor_key and self._field.living(k) and k not in self._field.untargetable]
            if "失魂" in self._field.states[actor_key]:
                candidates = [k for k in candidates if self._units[k].side == actor.side] or candidates
            target_key = self._rng.choice(candidates)
        targets = self._cast_targets(actor, skill, target_key)
        pool = self._orbs[actor.side]
        # Preserve invalid-action atomicity. A possible turn-start proc is resolved once,
        # even if the player first tries an unaffordable action and then selects another.
        available = pool.balance if self._open is not None else self._souls.maximum_start_balance(actor)
        cost,discount,eligible = self._kit.payment(actor,skill)
        reserves = sum(self._kit.reserves[k] for k in eligible)
        if available + reserves < cost and not (self._open is None and self._kit.pre_turn_can_fund(actor)):
            raise ValueError("Insufficient orbs")
        chances = {}
        if isinstance(skill, SupportSkill) and skill.status is not None:
            chances = {key: self._field.application_chance(actor_key, key, skill.status, skill.base_chance)
                       for key in targets}
        self.begin_turn()
        if not self._field.living(actor_key) or self._field.blocked(actor_key):
            return self.skip_turn()
        # A start-of-turn trigger can silence the actor or remove a recipient.
        targets = self._cast_targets(actor, skill, target_key)
        before = pool.balance
        cost,discount,eligible = self._kit.payment(actor,skill)
        if before + sum(self._kit.reserves[k] for k in eligible) < cost:
            raise ValueError("Insufficient orbs")
        self._leave_arrival()
        if "言灵·缚·束缚" in self._field.states[actor_key]:
            from combat_bonds import break_cage
            break_cage(self, actor, skill)
            natural, dispelled = self._end_turn(actor, False)
            return Turn(actor_key, skill.name, None, None, 0, None, None, before, before,
                        pool.balance, time=self._time, natural=natural, dispelled=dispelled)
        magic = getattr(skill, "kind", None) == "active" or not isinstance(skill, DeclaredSkill) and skill.cost > 0
        self._souls.spell_bonus = None
        if magic and self._field.has_soul(actor_key, "海月火玉"):
            # Oil may cover the ordinary cost but cannot pay the additional jade orb.
            jade = [k for k in eligible if k[1] in {"愿力","义火"}]
            extra = before + sum(self._kit.reserves[k] for k in jade) > cost
        else:
            extra = False
        self._kit.spend(actor,cost,discount,eligible)
        if extra:
            self._kit.spend(actor,1,None,jade)
            self._souls.spell_bonus = (actor_key, skill.name)
            self._souls.proc_owners.add(actor_key)
        self._souls.wood_attack = (actor_key, skill.name, set())
        after_cost = pool.balance
        self._summons.spend(actor, before - after_cost)
        primary = target_key if selection else targets[0] if skill.scope in {"enemy","ally","self"} else None
        hp_before = self.hp_of(primary) if primary is not None else None
        if self._classic:
            self._open.classic_magic = getattr(skill, "kind", None) == "active"
            if self._classic.first("pay", actor, before-after_cost):
                natural, dispelled = self._end_turn(actor, False)
                return Turn(actor.key, "诳默", None, None, 0, None, None, before, after_cost,
                            pool.balance, time=self._time, natural=natural, dispelled=dispelled)
            self._classic.emit("before_cast", actor, skill)
        self._teams.before_cast(actor,skill)
        hits, support = (), []
        if isinstance(skill, DeclaredSkill):
            hits,support,affected = self._kit.resolve(actor,skill,skill.effects,targets,primary,actor_key)
            hits = tuple(hits)
            if skill.cooldown and skill.cooldown_mode in (None,self.mode):
                self._kit.cooldowns[(actor_key,skill.name)] = TimedValue(skill.name,skill.cooldown)
            # A personal stance or a field marker is metadata, not an additional clicked recipient.
            targets = affected or ((actor_key,) if skill.scope=="self" else ())
        elif isinstance(skill, SupportSkill):
            for key in targets:
                healed = self._field.heal(key, skill.heal)
                added = self._field.add_shield(key, skill.shield, name=skill.name)
                result = self._field.put_status(key, skill.status, chances[key]) if skill.status else None
                support.append(SupportResult(key, healed, added, result, skill.status.name if skill.status else None))
        else:
            hits = self._direct_hits(actor, skill, targets, after_cost)
        damage = sum(hit.damage for hit in hits)
        primary_hits = [hit for hit in hits if hit.redirected_from is None]
        critical = primary_hits[0].critical if len(primary_hits) == 1 else None
        dealt_damage = any(hit.hp_loss > 0 for hit in hits)
        if hits:
            attacked = tuple(dict.fromkeys(hit.target for hit in primary_hits if hit.damage > 0))
            self._kit.trigger("after_attack", actor_key, attacked, primary)
        if ((isinstance(skill, DeclaredSkill) and skill.kind == "basic") or
                (not isinstance(skill, (DeclaredSkill, SupportSkill)) and skill.cost == 0)):
            self._summons.basic_finished(actor)
        if isinstance(skill,DeclaredSkill) and skill.kind=="active":
            self._guardians.spell(actor.key)
            self._kit.trigger("after_magic",actor_key)
        if self._field.living(actor_key):
            if self._classic:
                self._classic.emit("cast", actor, skill, primary, hits, before-after_cost)
            self._teams.after_cast(actor,skill,primary,hits)
            self._fate.after_cast(actor,skill,primary,hits)
        self._rail.after_cast(actor,skill,primary,hits)
        if primary and self._field.living(primary) and actor.side != self._units[primary].side:
            self._rail.mark_sp(actor.key,primary)
        if before > after_cost:
            for deer,_ in self._turns.holders('生生不息'):
                if self._units[deer].side != actor.side:
                    self.advance_gauge(deer,.2)
        self._turns.on_cast(actor, skill, primary)
        self._souls.spell_bonus = None
        self._souls.wood_attack = None
        assisted = self._souls.assist(self, actor, skill, primary)
        self._turns.assists(actor, skill, primary, assisted)
        self._forms.after_cast(actor, skill)
        if after_cost==before and not self._open.rift:
            self._kit.trigger("after_free_action",actor_key)
        natural, dispelled = self._end_turn(actor, dealt_damage)
        hp_after = self.hp_of(primary) if primary is not None else None
        return Turn(actor_key, skill.name, primary, critical, damage, hp_before, hp_after,
                    before, after_cost, pool.balance, time=self._time, natural=natural, hits=hits,
                    scope=("ally" if selection == "any" and self._units[primary].side == actor.side else skill.scope), selected_target=None if skill.scope == "field" else target_key, affected_targets=targets,
                    support=tuple(support), dispelled=dispelled)
