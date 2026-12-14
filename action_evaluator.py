"""Evaluate a single live decision using the existing duel kernel and a finite rollout budget.

Call legal_actions(battle) to open/freeze the actual input phase. evaluate_actions(...)
also accepts an unopened battle and opens a private snapshot once. Both modes compare
the same root decision. A belief draw replaces only the supplied opposing shikigami
loadouts. Selection and Monte Carlo statistics are always from the root actor's side.

    report = evaluate_actions(battle, inference, total_rollouts=128, max_turns=40, seed=7)
    for action in report.options:
        print(action.skill_name, action.target_key, action.win_rate, action.delta_vs_best)

"""
from dataclasses import dataclass, replace
from math import prod, sqrt
from random import Random
from statistics import fmean, stdev

from policy_weights import DEFAULT_WEIGHTS, PolicyWeights, dot, load_weights
from combat_declarations import DeclaredSkill
from combat_effects import Status, SupportSkill
from combat_sim import Battle
from combat_souls import SOUL_IDS
from combat_summons import BATH, FLOWER, LANCE
from soul_inference import SoulInference


@dataclass(frozen=True)
class ActionOption:
    skill_name: str
    target_key: str | None
    effect_scope: str | None


SKIP = ActionOption("skip_turn", None, None)


@dataclass(frozen=True)
class ActionEstimate(ActionOption):
    win_rate: float
    std_error: float | None
    rollouts: int
    delta_vs_best: float
    mean_first_damage: float
    mean_first_shield: float
    control_hit_rate: float | None
    terminal_rollouts: int
    depth_cutoffs: int
    unmodeled_cutoffs: int
    tactical_value: float = 0.
    near_best: bool = False

    @property
    def delta_win_rate(self):
        return self.delta_vs_best


@dataclass(frozen=True)
class EvaluationReport:
    actor_key: str | None
    side: str | None
    mode: str
    options: tuple[ActionEstimate, ...]
    total_rollouts: int
    max_turns: int
    forecast_confirmed: bool = False
    skill_comparison: tuple = ()

    @property
    def tied_targets(self):
        """Exact co-leaders for 美梦赐予, before rounding or name availability."""
        if not self.options or self.options[0].skill_name != "美梦赐予":
            return ()
        first = self.options[0]
        group = tuple(sorted(o.target_key for o in self.options
                             if o.skill_name == first.skill_name and o.target_key is not None
                             and (o.win_rate, o.tactical_value) == (first.win_rate, first.tactical_value)))
        return group if len(group) > 1 else ()

    @property
    def recommendation(self):
        return self.options[0] if self.options and not self.tied_targets else None


def legal_actions(battle: Battle) -> tuple[ActionOption, ...]:
    """Open pre-turn hooks exactly once, then enumerate commands executable at this input phase."""
    if battle._open is None and battle.terminal_score(next(iter(battle._orbs))) is not None:
        return ()
    actor = battle._units[battle.begin_turn()]
    if not battle._field.living(actor.key) or battle._field.blocked(actor.key):
        return (SKIP,)
    options=tuple(ActionOption(skill.name, target, ("ally" if skill.selection_scope == "any" and battle._units[target].side == actor.side else battle.current_skill(actor, skill).scope))
                 for skill in battle.command_skills(actor) if not isinstance(skill, DeclaredSkill) or skill.castable
                 for target in battle.legal_selections(actor, skill))
    return (SKIP,) if actor.unit_kind=='summon' and not options else options


def sample_battle(battle: Battle, inference: SoulInference, rng: Random, *, seed: int, side: str | None = None):
    """Sample one hidden team, even on its own turn. Optional side identifies the known team."""
    if any(key not in battle._units or battle._units[key].unit_kind != "shikigami" for key in inference.keys):
        raise ValueError("Enemy bank keys must identify shikigami in this battle")
    hidden_sides = {battle._units[key].side for key in inference.keys}
    if len(hidden_sides) != 1 or side is not None and (side not in battle._orbs or side in hidden_sides):
        raise ValueError("All hidden seats must be on the same opposing side")
    world = battle.clone(seed=seed)
    seals = inference.observed_seals
    for key, particle in inference.sample_enemy_team(rng).items():
        panel = particle.equipment_panel
        world.replace_loadout(key, hp=panel.hp, attack=panel.attack, defense=panel.defense,
                              speed=panel.speed, crit=panel.crit, crit_damage=panel.crit_damage,
                              effect_hit=panel.effect_hit, effect_resist=panel.effect_resist,
                              soul=particle.soul if particle.soul in SOUL_IDS else None)
        if key in seals:
            world.observe_soul_seal(key, seals[key])
    return world


def _effects(skill, mode):
    if isinstance(skill, DeclaredSkill):
        return tuple(row for row in skill.effects if row.get("mode", mode) == mode)
    if isinstance(skill, SupportSkill):
        effects = []
        if skill.heal:
            effects.append(dict(type="heal", amount=skill.heal))
        if skill.shield:
            effects.append(dict(type="shield", amount=skill.shield))
        if skill.status:
            effects.append(dict(type="status", status=vars(skill.status), base_chance=skill.base_chance))
        return tuple(effects)
    return (dict(type="damage", multipliers=skill.multipliers, true_damage=skill.true_damage,
                 pierces_shield=skill.pierces_shield),)


class _TurnPolicy:
    """Fast one-turn estimates for the rollout actors. Actual resolution always goes through Battle."""
    def __init__(self, battle, actor, weights=DEFAULT_WEIGHTS):
        self.weights = weights
        self.b = battle
        self.board = battle._field
        self.actor = actor
        commands = battle.command_skills(actor)
        self.skills = {s.name: battle.current_skill(actor, s) for s in commands}
        self.effects = {s.name: _effects(s, battle.mode) for s in commands}
        living = [u for u in battle._units.values() if self.board.living(u.key)]
        attacks = {u.key: self.board.effective_attack(u) * (1 + u.crit * (u.crit_damage - 1))
                   for u in living}
        typical_attack = max(1., fmean(attacks.values()))
        self.threat = {u.key: .45 + min(2., attacks[u.key] / typical_attack) for u in living}
        self.ready = {u.key: min(1., float(battle.gauge_of(u.key))) for u in living}
        self.health = {u.key: battle.hp_of(u.key) / battle.max_hp_of(u.key) for u in living}
        self.shield = {u.key: battle.shield_of(u.key) for u in living}
        self.arrivals = None
        self.balance = battle.orbs_for(actor.side)
        self.damage_factor = (battle.modifiers.damage_taken * self.board.aura_factor(actor.key, "damage")
                              * prod(s.effect.damage_factor for s in self.board.states[actor.key].values()))
        self.taken = {u.key: self.board.aura_factor(u.key, "taken") * battle._kit.stance_taken_factor(u.key)
                      * prod(s.effect.taken_factor for s in self.board.states[u.key].values()) for u in living}

    def damage_features(self, row, key, selected):
        if "不洁之力" in self.board.states[key] or "沉眠" in self.board.states[key] or not self.b._summons.received(key):
            return
        target = self.board.units[key]
        base = self.b._kit.basis(row.get("basis", "caster_attack"), self.actor, key)
        counters = self.b._kit.counters
        if row.get("scale_counter"):
            base *= counters.get((self.actor.key, row["scale_counter"]), 0)
        ratios = row["multipliers"]
        if row.get("repeat_counter"):
            ratios = tuple(ratios) * counters.get((self.actor.key, row["repeat_counter"]), 0)
        splash = row.get("splash") and key != selected
        if splash:
            ratio = row["splash_multiplier"]
            ratios = ratio if isinstance(ratio, (list, tuple)) else (ratio,) * len(ratios)
        raw = base * sum(ratios)
        if "cap_attack" in row:
            cap = self.actor.attack * row["cap_attack"]
            raw = sum(min(base * ratio, cap) for ratio in ratios)
        damage = raw * self.damage_factor * self.taken[key] * self.b._summons.received(key)
        hp = self.board.hp[key]
        if not row.get("true_damage"):
            damage *= self.board.referee_damage * 300 / (300 + self.board.effective_defense(target))
            damage *= 1 + self.actor.crit * (self.actor.crit_damage - 1)
            if not row.get("pierces_shield") and self.shield[key]:
                # Depleting a temporary barrier has less lasting value than
                # removing HP. Keep the true break/kill boundary unchanged.
                absorbed = min(damage, self.shield[key])
                damage -= .72 * absorbed
                hp += self.shield[key] - .72 * absorbed
        pressure = min(1., damage / max(1., hp))
        yield "splash_pressure" if splash else "damage_pressure", self.threat[key] * pressure
        # A single converting hit can fill the black bar, but cannot kill through red life.
        converts = (len(ratios) == 1 and self.board.hp[key] - self.board.black_amount(key) > 1e-9
                    and (self.b._life.ability(key, "龙息之力") or self.b._life.ability(self.actor.key, "龙息之力")))
        if pressure == 1. and not converts and not (target.species=="石长姬" and self.b._classic and
                getattr(self.b._classic.by_key.get(key),"flowers",1)>1 and not self.board.flag(key,"seals_passive")):
            yield "lethal_kill", self.threat[key]

    def tempo(self, key, fraction, *, push):
        if key not in self.b._gauges or self.board.flag(key, "gauge_locked"):
            return 0.
        return self._unlocked_tempo(key, fraction, push=push)

    def _unlocked_tempo(self, key, fraction, *, push):
        if self.arrivals is None:
            self.arrivals = {}
            for seat in self.ready:
                if seat in self.b._gauges:
                    speed = float(self.b._speed(seat))
                    ready = 0. if seat == self.actor.key else self.ready[seat]
                    self.arrivals[seat] = ((1 - ready) / speed, speed)
        arrival, speed = self.arrivals[key]
        ready = 0. if key == self.actor.key else self.ready[key]
        shift = min(1., fraction) if push else min(1. - ready, fraction)
        end = arrival + (shift if push else -shift) / speed
        # Nominal initiative pressure plus the opposing turns that fit in this window.
        # This is a policy value; actual displacement still stops at the end of the rail.
        rivals = [eta for seat, (eta, _) in self.arrivals.items()
                  if self.board.units[seat].side != self.board.units[key].side]
        passed = sum(min(arrival, end) <= eta < max(arrival, end) for eta in rivals)
        return self.threat[key] * shift * (1 + passed / max(1, len(rivals)))

    def unlocked_value(self, stance, remaining_orbs):
        best = 0.
        for follow in self.actor.skills:
            if getattr(follow, "requires_stance", None) != stance or not follow.castable:
                continue
            prospective = replace(follow, requires_stance=None)
            cost, _, reserves = self.b._kit.payment(self.actor, prospective)
            if cost > remaining_orbs + sum(self.b._kit.reserves[k] for k in reserves):
                continue
            for target in self.b.legal_selections(self.actor, prospective):
                option = ActionOption(follow.name, target, follow.scope)
                value = sum(max(0., v) for feature, v in self.components(option, lookahead=False)
                            if feature not in ("existing_effect", "repeat_status_ev"))
                best = max(best, value)
        return best * self.health[self.actor.key]

    def gust_followup(self,key):
        """Value the immediate attack a swap can bring into this gap, on either side."""
        partner=self.board.units[key]
        if (self.board.blocked(key) or self.board.flag(key,"gauge_locked") or
                self.board.flag(self.actor.key,"gauge_locked") or key not in self.b._gauges):
            return 0.
        strongest=0.
        for skill in partner.skills:
            if not isinstance(skill,DeclaredSkill) or not skill.castable:
                continue
            if ((key,skill.name) in self.b._kit.cooldowns or
                    skill.kind=="active" and self.board.flag(key,"silences") or
                    skill.kind=="basic" and "缴械" in self.board.states[key]):
                continue
            cost,_,reserves=self.b._kit.payment(partner,skill)
            if cost>self.balance+sum(self.b._kit.reserves[k] for k in reserves):
                continue
            # Credit only immediate attack damage. The subsequent simulated
            # turn resolves actual targets, resource costs and start effects.
            ratio=sum(sum(e["multipliers"]) for e in _effects(skill,self.b.mode)
                      if e["type"] in ("damage","basic") and e.get("basis","caster_attack")=="caster_attack")
            strongest=max(strongest,ratio)
        return min(1.,strongest/5.)*self.threat[key]

    def purify_features(self, skill):
        """Preview 龙息之力 without firing hooks, sampling dispels or spending combat RNG."""
        key, board = self.actor.key, self.board
        maximum = board.max_hp[key]
        black = board.black_amount(key)
        restored = board.restore_parts(key, .5 * maximum)[1] if skill.max_level else 0.
        # Red HP = displayed HP - black HP. Purify clears even the remainder
        # beyond the restore offset. The offset must not be credited twice.
        yield "heal_effective", (black + restored) / maximum
        pool = self.b._life.purify_pool(key)
        count = min(2, len(pool))
        yield "dispel_value", count
        if (not skill.max_level or key not in self.b._gauges or key in board.tombs
                or key in self.b._teams.held_gauges):
            return
        # 5732 first samples a recipient, then a status on that recipient.
        # Recalculate the eligible units after the first of the two dispels.
        states = board.states[key]
        locks = [(key, name) for name, s in states.items() if s.effect.gauge_locked]
        if len(locks) > count or any(lock not in pool for lock in locks):
            return
        relevant = set(locks) | {(key,"牵缠"), (key,"红蚀")}

        def pull_amount(remaining):
            if any(lock in remaining for lock in locks):
                return 0.
            pull = .5
            for name, scale in (("牵缠", .4), ("红蚀", .5)):
                if name in states and ((key,name) not in pool or (key,name) in remaining):
                    pull *= scale
            return pull

        def expected_pull(remaining, draws):
            if draws and not relevant.isdisjoint(remaining):
                groups = {}
                for item in remaining:
                    groups.setdefault(item[0], []).append(item)
                return fmean(fmean(expected_pull(remaining - {item}, draws - 1)
                                   for item in group) for group in groups.values())
            pull = pull_amount(remaining)
            return self._unlocked_tempo(key, pull, push=False) if pull else 0.
        tempo = expected_pull(frozenset(pool), count)
        if not (black or restored or count):
            # Spending a whole action only to bring the next one closer can
            # otherwise make the continuation policy wait forever. Credit at
            # most the fraction of basic attack pressure brought forward.
            pressure = max((value for move in self.actor.skills if getattr(move, "kind", None) == "basic"
                            for row in self.effects[move.name] if row["type"] in ("basic", "damage")
                            for target in board.targets(self.actor, "all_enemies", None)
                            for name, value in self.damage_features(row, target, target)
                            if name == "damage_pressure"), default=0.)
            tempo = min(tempo, pull_amount(()) * pressure)
        yield "gauge_pull", tempo

    def effect_features(self, row, key, selected):
        kind = row["type"]
        board = self.board
        if kind in {"basic", "damage"}:
            yield from self.damage_features(row, key, selected)
        elif kind == "random_hits":
            count = len(board.targets(self.actor, "all_enemies", None))
            shots = row["count"] / max(1, count)
            ratio = row["ratio"] * (min(1., shots) + max(0., shots - 1) * row["repeat_factor"])
            yield from self.damage_features({"multipliers": (ratio,)}, key, selected)
        elif kind == "damage_share" and key != selected:
            yield "damage_share", self.threat[key] * row["fraction"]
        elif kind in {"heal", "shield"}:
            size = row.get("amount")
            if size is None:
                ratio = row.get("selected_ratio", row["ratio"]) if key == selected else row["ratio"]
                size = self.b._kit.basis(row["basis"], self.actor, key) * ratio
            fraction = size / board.max_hp[key]
            if kind == "heal":
                offset, gain, _ = board.heal_parts(key, size)
                yield "heal_effective", (offset + gain) / board.max_hp[key]
            else:
                yield "shield_effective", min(.65, fraction * self.b.modifiers.shield) / (1 + self.shield[key] / board.max_hp[key])
        elif kind == "status":
            state = row["status"]
            control = state["kind"] == "control" or state.get("blocks_action") or state.get("silences")
            if ((control and board.aura_factor(key, "control_immunity") == 0)
                    or ((control or state["kind"] == "debuff") and board.flag(key, "immune_negative"))):
                return
            if board.blocked(key) and state["kind"] == "control":
                yield "repeat_status_ev", .5
            elif state["name"] in board.states[key]:
                yield "repeat_status_ev", 1.
            elif state.get("blocks_action") or state.get("silences"):
                chance = row.get("base_chance")
                if chance is not None:
                    chance = board.effect_policy(chance, self.actor.effect_hit, board.units[key].effect_resist)
                yield "hard_control_ev", (1.1 + self.ready[key]) * self.threat[key] * (1. if chance is None else chance)
            else:
                yield "soft_status_ev", 1.
        elif kind == "seal":
            if not board.flag(key, "immune_negative"):
                if board.flag(key, "seals_soul"):
                    yield "existing_effect", .05
                else:
                    yield "soul_seal_ev", self.threat[key]
        elif kind == "push":
            yield "gauge_push", self.tempo(key, row["fraction"], push=True)
        elif kind == "pull":
            yield "gauge_pull", self.tempo(key, row["fraction"], push=False)
        elif kind in {"grant_turn", "swap_gauge"}:
            if board.blocked(key):
                yield "existing_effect", .02
            else:
                gain = 1. if kind == "grant_turn" else 1. - self.ready[key]
                if kind=="swap_gauge" and self.actor.species=="神乐":
                    if self.board.flag(key,"gauge_locked") or self.board.flag(self.actor.key,"gauge_locked"):
                        return
                    yield "turn_grant_or_swap", (.25+.55*gain)*self.gust_followup(key)
                yield "turn_grant_or_swap", gain * self.threat[key] * (.45 + .55 * self.health[key])
        elif kind == "dispel_buff":
            if row.get("count", 1) and board.dispellable_buffs(key):
                yield "dispel_value", 1.
        elif kind == "shorten_debuff":
            shortened = any(s.effect.negative for s in board.states[key].values())
            if shortened:
                yield "shorten_debuff", 1.
            pull = row.get("pull_if_shortened" if shortened else "pull_if_none", 0.)
            yield "gauge_pull", min(1 - self.ready[key], pull) * self.threat[key]
        elif kind == "lose_hp":
            yield "self_hp_cost", -row["fraction"]
        elif kind == "blood_price":
            paid = min(max(0., board.hp[key] - 1.), board.max_hp[key] * row["fraction"])
            room = self.b._life.initial_hp[key] * .5 - board.iron.get(key, 0.)
            yield "self_hp_cost", -paid / board.max_hp[key]
            yield "shield_effective", max(0., min(room, paid)) / board.max_hp[key]
        elif kind == "blood_flower":
            flower = self.b._life.flowers.get(self.actor.key)
            if flower and flower.bearer != key:
                yield "soft_status_ev", self.threat[key] * (1 - self.health[key] + int(flower.rescue_available))
        elif kind == "destroy_mark":
            old = self.b._fate.destroy.get(self.actor.key)
            if old and old.bearer == key:
                yield "self_hp_cost", -min(.5, max(0., board.hp[key] - 1.) / board.max_hp[key])
                yield "reserve_gain", 3 - old.saves
            else:
                yield "soft_status_ev", self.threat[key]
        elif kind == "shadow_lock":
            if not board.flag(key, "gauge_locked"):
                yield "soft_status_ev", self.threat[key]
            yield "gauge_pull", self.tempo(self.actor.key, .4, push=False)
        elif kind == "tide_mark":
            if (self.b._summons.owned(self.actor.key, LANCE) and board.units[key].unit_kind != "monster"
                    and key not in self.b._summons.dreams and key not in board.debuff_immune
                    and not board.flag(key, "immune_negative")):
                yield "soft_status_ev", self.threat[key]
        elif kind == "merge_fox" and key not in self.b._teams.fusion.get(self.actor.key, ()):
            yield "fox_fusion", 1. + self.health[key]
        elif kind == "fox_guard":
            if "狐族庇佑" in board.states[key]:
                yield "existing_effect", .05
            else:
                yield "fox_guard", 1 - self.health[key]
        elif kind == "armor_bond":
            if self.b._forms.attachments.get(self.actor.key) == key:
                yield "existing_effect", .1
            else:
                yield "armor_bond", self.threat[key]
        elif kind == "sword_mark":
            if key in self.b._forms.sword_marks:
                yield "existing_effect", .05
            else:
                yield "sword_mark", self.threat[key]
        elif kind == "transform":
            yield "transform", 1 - self.health[key]
        elif kind == "time_rift":
            if board.units[key].side == self.actor.side:
                if not board.blocked(key) and key != self.actor.key:
                    yield "time_rift", self.threat[key] * (1.5 - self.ready[key] * .35)
            elif "时之缝" in board.states[key]:
                yield "existing_effect", .15
            else:
                yield "time_rift", .65 * self.threat[key]

    def extra_classic_features(self, kit, name, target):
        """Incremental effects only. Normal hits, pulls and heals are separate declarations."""
        f = self.board
        if name == "携芳意":
            if target not in kit.buds:
                yield "soft_status_ev", 1.
            crit = self.actor.crit
            if crit:
                heal = next(row for row in self.effects[name] if row["type"] == "heal")
                base = self.b._kit.basis(heal["basis"], self.actor, target) * heal["ratio"]
                amount = base * self.actor.crit_damage
                offset, gain, _ = f.heal_parts(target, amount)
                normal = sum(f.heal_parts(target, base)[:2])
                yield "heal_effective", crit * (offset + gain - normal) / f.max_hp[target]
                second = kit.second_target(target, gain) if self.skills[name].max_level else None
                if second is not None:
                    if second == target:
                        extra = sum(f.heal_parts(target, 2 * amount)[:2]) - offset - gain
                    else:
                        extra = sum(f.heal_parts(second, amount)[:2])
                    yield "heal_effective", crit * extra / f.max_hp[second]
        elif name == "予愿必还":
            if kit.masks:
                for k in kit.allies(enemy=True):
                    yield from self.damage_features(dict(multipliers=[.07 if kit.maxed else .05],
                                                         basis="caster_max_hp",cap_attack=2), k, target)
                if kit.maxed:
                    yield "reserve_gain", min(2, 9 - kit.masks)
            elif kit.unique():
                value = min(3, 9 - kit.hate)
                yield "reserve_gain", value
                if value and value + kit.hate == 9:
                    yield "gauge_pull", self.tempo(kit.k, .45, push=False)
        elif name == "弥天叶唳":
            count = int((1 - self.health[kit.k] + 1e-8) / .24)
            if count:
                low = min(kit.allies(enemy=True), key=kit.hp_fraction)
                yield from self.damage_features(dict(multipliers=[1.2 if kit.maxed else .6] * count),low,low)
        elif name == "狐惑魅影":
            count = int((1 - self.health[target]) / .25)
            if count:
                yield from self.damage_features(dict(multipliers=[1.45 if kit.maxed else 1.05] * count), target,target)
        elif name == "与我燎原" and target != kit.k and target in kit.flames:
            yield "reserve_gain", 1.
            if kit.flames == {kit.k, target} and not kit.unlocked:
                yield "gauge_pull", self.tempo(kit.k, 1., push=False)
        elif name == "炎崖" and kit.maxed:
            for k in kit.allies(enemy=True):
                yield "soft_status_ev", min(3, 5 - kit.roast.get(k, 0)) / 5
        elif name == "月烬天极" and target:
            yield "reserve_gain", min(2 if kit.maxed else 1, 5 - kit.planets.get(target,0))
        elif name == "安魂鬼域" and kit.unique():
            for k in kit.allies(enemy=True):
                chance = f.application_chance(kit.k,k,Status("阎魔之目","debuff",1),.6) or 0.
                yield "soft_status_ev", chance * self.threat[k] * 2 / 3
        elif name in {"斩梦刀","梦山誓"}:
            for k in kit.allies(enemy=True):
                if "符咒·破" not in f.states[k]:
                    yield "soft_status_ev", .3 * self.threat[k]
                if name == "梦山誓" and kit.maxed and "符咒·灭" not in f.states[k]:
                    yield "soft_status_ev", .3
            if kit.maxed:
                for k in kit.allies():
                    if name == "斩梦刀":
                        yield "heal_effective", sum(f.restore_parts(k,.2*(f.max_hp[k]-f.hp[k]))) / f.max_hp[k]
                    elif "符咒·生" not in f.states[k]:
                        yield "soft_status_ev", .3
        elif name == "永恒回响":
            allies = list(kit.allies())
            n = sum(any(s.name == "磐根之佑" for s in f.shields[k]) for k in allies)
            yield "soft_status_ev", .02 * n * sum(k != kit.k for k in allies)
        elif name == "祸咒":
            if "咒蚀" not in f.states[target]:
                yield "soft_status_ev", self.threat[target]
            for k in (*kit.allies(), *kit.allies(enemy=True)):
                loss = min(.1*f.max_hp[k], 9*kit.u.attack, max(0.,f.hp[k]-1))
                if f.units[k].side == kit.side:
                    yield "self_hp_cost", -loss / f.max_hp[k]
                else:
                    yield "damage_pressure", self.threat[k] * loss / max(1.,f.hp[k])
        elif name == "五光斩":
            if "猪鹿蝶" not in f.states[target]:
                yield "soft_status_ev", .4 * self.threat[target]
            if kit.maxed and "猪鹿蝶·护" not in f.states[kit.k]:
                yield "soft_status_ev", .3
        elif name == "降蛊之瞳" and "瞳蛊" not in f.states[target]:
            yield "soft_status_ev", self.threat[target]
        elif name == "告死暝灯":
            if kit.linked(target,"掠火"):
                yield "reserve_gain", min(2, self.b.orbs_for(f.units[target].side))
            else:
                yield "soft_status_ev", self.threat[target]
        elif name == "萤光落世" and kit.unique() and kit.power:
            foes = list(kit.allies(enemy=True))
            cap = 3.4 + (1.2 * kit.growth if kit.maxed else 0.)
            amount = min(kit.power, kit.u.attack * cap) / max(1, len(foes))
            for k in foes:
                yield "damage_pressure", self.threat[k] * min(1., amount / max(1.,f.hp[k]+self.shield[k]))
        elif name == "真言奥秘" and kit.unique():
            yield "soft_status_ev", min(5 - kit.false_fire, 2 + int(kit.first)) / 5

    def classic_features(self, kit, name, target):
        if name == "言灵·缚":
            yield "soft_status_ev", .4 if kit.maxed else .1
            yield "hard_control_ev", .5 * self.threat[target]
            return
        if name == "赤色凋零":
            yield "stance_change", 1.
            yield "self_hp_cost", -.4 * self.health[kit.k]
            return
        if name in ("守缘刃", "守缘刃·青", "与世结缘", "再结尘缘"):
            if name == "再结尘缘":
                yield "dispel_value", sum(s.effect.negative for s in self.board.states[kit.partner].values())
            elif name == "与世结缘":
                yield "heal_effective", min(1-self.health[target], .08*self.board.max_hp[kit.k]/self.board.max_hp[target])
                yield "turn_grant_or_swap", self.threat[target] * kit.red_chance(target)
            else:
                yield "gauge_pull", .30 * self.threat[target]
            return
        if name == "斗转":
            current = kit.f.hp[kit.k]
            maximum = kit.f.max_hp[kit.k]
            delta = max(1., maximum - current) - current
            yield "orb_cost", -2 * kit.switches
            yield "stance_change", 1.
            yield "heal_effective" if delta > 0 else "self_hp_cost", delta / maximum
        elif name == "苦海浮生":
            if any(s.effect.negative and n != "霜冻" for n, s in kit.f.states[target].items()):
                yield "dispel_value", 1.
            if target not in kit.protected:
                yield "soft_status_ev", self.threat[target]
            low = min(kit.allies(), key=kit.hp_fraction)
            size = (3.6 if kit.maxed else 2.4) * kit.f.effective_defense(kit.u)
            offset, gain, _ = kit.f.heal_parts(low, size)
            yield "heal_effective", (offset + gain) / kit.f.max_hp[low]
        elif name == "戒·定·慧":
            if not kit.drum:
                yield "reserve_gain", 3.
            else:
                yield "orb_gain", 1.
                yield "reserve_gain", min(2, 5 - kit.fortune)
                for k in kit.allies():
                    yield "gauge_pull", self.tempo(k, .10, push=False)
                if kit.maxed:
                    for k in sorted(kit.allies(enemy=True), key=kit.hp_fraction)[:2]:
                        cost = min(.1 * kit.f.max_hp[k], kit.u.attack, max(0., kit.f.hp[k]-1))
                        yield "damage_pressure", self.threat[k] * cost / kit.f.hp[k]
        elif name == "宿影暗渡" and kit.maxed:
            if any(p.balance for side,p in kit.b._orbs.items() if side != kit.side):
                yield "orb_gain", int(self.balance < kit.b._orbs[kit.side].cap)
                yield "soft_status_ev", 1.
        elif name == "焚心照夜":
            for n, s in kit.f.states[target].items():
                if s.effect.kind == "control" and n != "霜冻":
                    yield "dispel_value", self.threat[target]
        elif (name == "永冬" and not kit.f.immune_to_control(target) and target not in kit.f.debuff_immune
              and kit.f.aura_factor(target,"control_immunity") and not kit.f.flag(target, "immune_negative")):
            yield "hard_control_ev", self.threat[target] * (1.1 + self.ready[target])
        elif name == "华落四时生":
            yield "self_hp_cost", -min(.24, max(0., kit.f.hp[kit.k]-1) / kit.f.max_hp[kit.k])
            if not kit.sheltered:
                yield "soft_status_ev", self.threat[kit.k]
            if kit.seasons < 4:
                yield "reserve_gain", 1.
        elif name == "归山之路":
            yield "reserve_gain", 2.
            if kit.maxed and kit.u.defense:
                for k in kit.allies():
                    if "归山之路" not in kit.f.states[k]:
                        yield "soft_status_ev", 1.
        elif name == "附身":
            yield "soft_status_ev", self.threat[target]
        elif name == "表里之相":
            yield "transform", 1.
            offset, gain = kit.f.restore_parts(kit.k, kit.f.max_hp[kit.k])
            yield "heal_effective", (offset + gain) / kit.f.max_hp[kit.k]
            if kit.maxed:
                yield "turn_grant_or_swap", self.threat[kit.k]
        elif name == "梦虚空境" and (target != kit.eye or kit.maxed):
            yield "soft_status_ev", self.threat[target]
        elif name in {"未熄羽", "百羽衔火"} and kit.can_pay_hp():
            cost = .25 if name == "未熄羽" else .5
            yield "self_hp_cost", -min(cost, self.health[kit.k])
            if (self.health[kit.k] <= cost and not kit.f.flag(kit.k, "seals_passive")
                    and not self.shield[kit.k] and not kit.f.black_amount(kit.k)):
                yield "transform", 1.
        elif name == "磐长纪" and target in self.b._classic.initial:
            # Rewind can help either team. Compare actual shields, statuses and cooldowns.
            states, shields, local, _, _ = self.b._classic.initial[target]
            sign = 1 if kit.f.units[target].side == kit.side else -1
            delta = sum(s.amount for s in shields) - sum(s.amount for s in kit.f.shields[target])
            yield "shield_effective", sign * delta / kit.f.max_hp[target]
            now = kit.f.states[target]
            for n in now.keys() - states.keys():
                yield "soft_status_ev", sign if now[n].effect.negative else -sign
            for n in states.keys() - now.keys():
                yield "soft_status_ev", -sign if states[n].effect.negative else sign
            removed = sum(t[0] == target and t not in local[0] for t in self.b._kit.cooldowns)
            yield "soft_status_ev", sign * removed
        elif name == "醒时花":
            yield "heal_effective", 1. if self.b.can_revive(target) else 0.
        elif name in {"祸身示现","迷迹鬼城","撼天伏魔棍"}:
            if name=="祸身示现":
                for k in kit.allies(enemy=True):
                    yield from self.damage_features(dict(multipliers=[.10],basis="caster_max_hp",cap_attack=9),k,target)
            elif target:
                row = dict(multipliers=[3.6+.4*kit.fortune] if name=="撼天伏魔棍" else [.95]*3)
                for k in (kit.allies(enemy=True) if name=="迷迹鬼城" and kit.web else (target,)):
                    yield from self.damage_features(row,k,target)
        elif name=="积重难返":
            yield "field_open", 1.
            for k in kit.allies(enemy=True):
                if self.board.units[k].unit_kind=="shikigami" and not self.board.flag(k,"seals_soul"):
                    yield "soul_seal_ev", self.threat[k]
        elif name in {"虚诞月落","蚀骨","饮过三巡"}:
            yield "field_open", 1.
        elif name in {"爱见舍离","骨锁拥魂","鬼宿奇惊·长星","宾主尽欢"} and target:
            yield "hard_control_ev", self.threat.get(target,0.) if not self.board.blocked(target) else 0.
        elif name in {"晴日华光","祸茧结成","魂火除厄"}:
            yield "shield_effective", 1. if target is None else self.threat.get(target,0.)
        elif name=="言灵·一式":
            for key, enemy, marks in kit.talismans():
                if enemy:
                    yield from self.damage_features(dict(multipliers=[.1*len(marks)], true_damage=True),key,key)
                else:
                    yield "heal_effective", min(.1, 1-self.health[key])
        elif name=="寂灭现前":
            yield "heal_effective", sum(1-self.health[k] for k in kit.allies())/3
            if kit.phantoms>=5 and target:
                yield from self.damage_features(dict(multipliers=[3.39]),target,target)
        elif name == "息吹":
            yield "heal_effective", sum(self.board.units[k].hp / kit.u.hp for k in kit.corpses)
        elif name == "泷之决荡":
            for k in kit.allies(enemy=True):
                yield from self.damage_features(dict(multipliers=[1.5*(1+kit.vigil if kit.maxed else 1)],
                                                     basis="caster_initial_defense",true_damage=True),k,target)
            if not kit.linked(target, "护航"):
                yield "soft_status_ev", self.threat[target]
        elif name == "涛泷之佑":
            yield "shield_effective", max(0, 4-kit.vigil)/4
        elif name == "祷言":
            yield "shield_effective", max(0., .20*self.board.max_hp[kit.k]-self.shield[target])/self.board.max_hp[target]
            if "祷言·增伤" not in self.board.states[target]:yield "soft_status_ev", 1.
        elif name == "白狐咒":
            yield "heal_effective", .20*(1-self.health[target])
            if not kit.linked(target,"守护之印"):yield "soft_status_ev",self.threat[target]
        elif name == "委以重任":
            yield "heal_effective", min(.20, 1-self.health[target])
            if kit.holder==target:yield "turn_grant_or_swap", (1-self.ready[target])*self.threat[target]
            elif self.board.soul_of(kit.k) and target!=kit.k:yield "soft_status_ev", self.threat[target]
        elif name == "智火长明":
            yield "orb_gain",min(3, self.b._orbs[kit.side].cap-self.balance)
            if "智识之火" not in self.board.states[target]:yield "soft_status_ev",self.threat[target]
        elif name == "叶刃":
            yield from self.damage_features(dict(multipliers=[1.]*min(4,len(kit.allies(enemy=True))+1)),target,target)
        elif name == "轮回一息":
            yield from self.damage_features(dict(multipliers=[.63]*(1+kit.masks)),target,target)
        elif name == "鲸息洄梦":
            yield "field_open", 1. if "永生之海" not in kit.b.fields_for(kit.k) else .5
        elif name in {"鲛人歌","飞彩凝辉","川怒","枫起之舞"}:
            yield "soft_status_ev", 1.
        elif name == "腐化":
            yield "shield_effective", min(.5,(20 if kit.maxed else 10)*kit.u.defense/kit.f.max_hp[target])*2
        else:
            yield from self.extra_classic_features(kit, name, target)

    def paint_features(self, row, selected):
        # Follow the same bounce order on local copies. Use expected crit size, never draw RNG.
        board = self.board
        allies = [k for k in board.targets(self.actor, "all_allies", None)
                  if board.units[k].unit_kind != "summon"]
        hp, black = dict(board.hp), dict(board.black_hp)
        for hop in range(1 + row["count"]):
            k = selected if not hop else min(allies, key=lambda t: hp[t] / board.max_hp[t])
            size = board.max_hp[k] * row["ratio"] * (1 + self.actor.crit * (self.actor.crit_damage - 1))
            amount = sum(board.heal_parts(k, size))
            offset = min(amount, black.get(k, 0.), hp[k])
            gain = min(board.max_hp[k] - hp[k], amount - offset)
            hp[k] += gain
            black[k] = black.get(k, 0.) - offset
            yield "heal_effective", (gain + offset) / board.max_hp[k]

    def components(self, option, *, lookahead=True):
        actor = self.actor
        if option == SKIP or self.board.flag(actor.key, "confuses") or "言灵·缚·束缚" in self.board.states[actor.key]:
            return
        skill = self.skills[option.skill_name]
        selected = option.target_key
        targets = self.b._cast_targets(actor, skill, selected) if skill.name in {"归源术","息吹","醒时花"} else (
            (selected,) if skill.selection_scope == "any" else self.board.targets(actor, skill.scope, selected))
        yield "orb_cost", -skill.cost
        counters = {}
        for row in self.effects[skill.name]:
            if row.get("spend_counter") and not self.b._kit.counters.get((actor.key, row["spend_counter"]), 0):
                continue
            if row.get("passive_link") and self.board.flag(actor.key, "seals_passive"):
                continue
            kind = row["type"]
            if kind == "cleanse_black_hp":
                yield from self.purify_features(skill)
            elif kind == "paint_heal":
                yield from self.paint_features(row, selected)
            elif kind == "counter":
                if "below_hp" in row and self.health[actor.key] >= row["below_hp"]:
                    continue
                name = row["name"]
                old = counters.get(name, self.b._kit.counters.get((actor.key, name), 0))
                counters[name] = self.b._kit.counter_value(actor, row, old)
                yield "reserve_gain", counters[name] - old
            elif kind == "summon":
                obj = self.b._summons.owned(actor.key, row["name"])
                if not obj:
                    yield "field_open", 1.
                elif obj.name == FLOWER and obj.growth < 3:
                    yield "reserve_gain", 1.
                elif obj.name == BATH:
                    for k in self.board.targets(actor, "all_allies", None):
                        size = .98 * self.board.effective_attack(actor)
                        yield "heal_effective", sum(self.board.restore_parts(k, size)) / self.board.max_hp[k]
            elif kind == "recall":
                obj = self.b._summons.owned(actor.key, row["name"])
                if obj and obj.name == LANCE and obj.max_level:
                    yield "soft_status_ev", float(not self.board.immune_to_control(actor.key))
            elif kind == "switch_masakado":
                yield "stance_change", 1.
            elif kind == "usurp":
                # 终焉审判 grants a turn but sacrifices every other living original ally.
                yield "stance_change", 1.
                yield "turn_grant_or_swap", self.threat[actor.key]
                for k in self.b._original_keys:
                    if k != actor.key and k in self.health and self.board.units[k].side == actor.side:
                        yield "self_hp_cost", -self.health[k]
            elif kind == "serpent_form":
                if actor.key not in self.b._fate.saved_body:
                    yield "stance_change", 1.
                else:
                    size = actor.attack * (3.8 if skill.max_level else 2.)
                    yield "shield_effective", max(0., size - self.board.hp[actor.key]) / max(1., size)
            elif kind == "classic_action":
                if skill.name == "花烬":
                    yield "dispel_value", 1. + float(selected != actor.key)
                    continue
                kit = self.b._classic.by_key[actor.key]
                yield from self.classic_features(kit, skill.name, selected)
            elif kind == "field":
                if row["name"] in self.b.fields_for(actor.key):
                    yield "existing_effect", .12
                else:
                    yield "field_open", 1.
            elif kind == "stance":
                if row["name"] not in {"neutral", self.b.stance_of(actor.key)}:
                    future = self.unlocked_value(row["name"], self.balance - skill.cost) if lookahead else 0.
                    yield "stance_change", 1. + min(1., row.get("turns", 1) / 2) * future
            elif kind == "reserve":
                space = row["maximum"] - self.b.reserve_for(actor.key, row["name"])
                yield "reserve_gain", max(0, min(space, row["amount"])) * (1.4 if self.balance < 4 else .6)
            elif kind == "orbs":
                if row["amount"] > 0:
                    yield "orb_gain", min(self.b._orbs[actor.side].cap - self.balance, row["amount"])
            else:
                keys = self.b._kit.recipients(actor, row.get("recipient", "targets"), targets, selected, actor.key)
                for key in keys:
                    if self.board.units[key].unit_kind in row.get("exclude_kinds", ()):
                        continue
                    if "below_hp" in row and self.health[key] >= row["below_hp"]:
                        continue
                    if kind == "wither":
                        spec = self.b._fate.wither_effect(skill, key)
                        if spec:
                            chance = self.board.application_chance(actor.key, key, *spec) or 0.
                            yield "soft_status_ev", chance * self.threat[key]
                    else:
                        yield from self.effect_features(row, key, selected)

    def features(self, option):
        result = {}
        for name, value in self.components(option):
            if value:
                result[name] = result.get(name, 0.) + value
        return result

    def score(self, option):
        return dot(self.features(option), self.weights)


def extract_features(battle, actor, option):
    """Evaluate nonlinear battlefield interactions before the linear policy is applied."""
    if isinstance(actor, str):
        actor = battle._units[actor]
    return _TurnPolicy(battle, actor).features(option)


def best_options(options, score, *, minimize=False):
    """Keep every equally scored dream recipient. Do not break ties by seat."""
    if not any(o.skill_name == "美梦赐予" for o in options):
        return ((min if minimize else max)(options, key=score),)
    scores = {o: score(o) for o in options}
    best = (min if minimize else max)(scores, key=scores.get)
    if best.skill_name != "美梦赐予":
        return (best,)
    return tuple(sorted((o for o in options if o.skill_name == best.skill_name
                         and scores[o] == scores[best]), key=lambda o: o.target_key))


def _simulation_choice(battle, group):
    """Only a continuation needs one executable move. Leave combat RNG intact."""
    if len(group) == 1:
        return group[0]
    return Random("dream/" + repr(battle._rng.getstate())).choice(group)


def policy_candidates(battle, options, weights=None):
    if len(options) == 1:
        return tuple(options)
    policy = _TurnPolicy(battle, battle._units[battle.next_actor], weights or load_weights())
    controller = battle._teams.lotus.get(battle.next_actor)
    inverted = controller and '金莲' in battle._field.states[battle.next_actor] and battle._field.living(controller)
    return best_options(options, policy.score, minimize=inverted)


def _policy(battle, options, weights=None):
    return _simulation_choice(battle, policy_candidates(battle, options, weights))


def _play(battle, action):
    return battle.skip_turn() if action == SKIP else battle.act(action.skill_name, action.target_key)


def gust_risk(battle):
    """Read a possible reply before the recommendation, without altering the live root."""
    actor=battle.next_actor
    if not actor:
        return None
    world=battle.clone()
    # No hypothetical attack is applied. Compare the incoming caster's
    # alternatives at the next natural arrival before the current move.
    world._open=None
    world._gauges[actor].position=0
    key=world.next_actor
    if not key or world._units[key].species!="神乐":
        return None
    options=legal_actions(world)
    if not options or world.next_actor!=key:
        return None
    reply=_policy(world,options)
    if reply.skill_name=="通灵·疾风":
        return key,reply.target_key


def _position_value(battle, side):
    """Value the fighting roster at cutoff, including the exposed part of each HP bar."""
    terminal = battle.terminal_score(side)
    if terminal is not None:
        return terminal
    strength = dict.fromkeys(battle._orbs, 0.)
    field = battle._field
    for key in battle._original_keys:
        if not field.living(key) or key in field.tombs or key in field.ember_forms:
            continue
        unit = battle._units[key]
        maximum = battle.max_hp_of(key)
        hp = battle.hp_of(key)
        exposed = field.black_amount(key)
        if exposed:
            defense = field.effective_defense(unit)
            hp -= exposed * defense / (300 + defense)
        if unit.species=="石长姬" and battle._classic:
            stone=battle._classic.by_key.get(key)
            if stone and stone.flowers>1 and not field.flag(key,"seals_passive"):
                hp += maximum * (stone.flowers-1)
                maximum = stone.initial_max
        shield = min(1., battle.shield_of(key) / maximum)
        gauge = battle._gauges.get(key)
        ready = min(1., float(gauge.position)) if gauge is not None else 0.
        strength[unit.side] += .22 + .68 * hp / maximum + .16 * shield + .10 * ready
    own = strength[side]
    other = next(v for k, v in strength.items() if k != side)
    if own + other == 0:
        return .5
    return own / (own + other)


def _first_metrics(battle, turn, barriers_before, triggers_before):
    if turn.skipped:
        return 0., 0., None
    skill = next((s for s in battle.command_skills(battle._units[turn.actor]) if s.name == turn.skill), None)
    controls = {row["status"]["name"] for row in (_effects(skill, battle.mode) if skill else ())
                if row["type"] == "status" and row["status"]["kind"] == "control"}
    hits, support = list(turn.hits), list(turn.support)
    for phase, owner, _, _, extra_hits, extra_support in battle._kit.log[triggers_before:]:
        if owner == turn.actor and phase in {"after_attack", "after_magic"}:
            hits.extend(extra_hits)
            support.extend(extra_support)
    control_hit = any(r.status_name in controls and r.status_result == "applied" for r in support)
    # HP damage excludes overkill and absorption. Shields include barriers and cast-triggered grants.
    barrier_gain = sum(max(0., amount - barriers_before.get(key, 0.))
                       for key, amount in battle._field.barriers.items())
    return (sum(h.hp_loss for h in hits), sum(r.shield_added for r in support) + barrier_gain,
            float(control_hit) if controls else None)


def _rollout(battle, option, side, max_turns, weights, stop=None, *, horizon_average=False):
    barriers = dict(battle._field.barriers)
    trigger_count = len(battle._kit.log)
    first = _play(battle, option)
    metrics = _first_metrics(battle, first, barriers, trigger_count)
    positions = [_position_value(battle,side)] if horizon_average else []
    end = "depth"
    for played in range(1, max_turns):
        if stop is not None and stop():
            return None
        choices = legal_actions(battle)
        if not choices:
            end = "unmodeled"
            break
        _play(battle, _policy(battle, choices, weights))
        if horizon_average and (played+1) % 4 == 0 and played+1 < max_turns:
            positions.append(_position_value(battle,side))
    if battle._open is None and battle.terminal_score(side) is not None:
        end = "terminal"
    value = _position_value(battle, side)
    if positions and end != "terminal":
        # With long HP bars the opening material balance can persist for most
        # of the horizon. Use the last three observations to retain smoothing
        # across adjacent turns without giving the opening lasting weight.
        value = fmean((*positions[-2:],value))
    return value, metrics, end


def _estimate(option, results, tactical=0.):
    values, metrics, endings = zip(*results)
    damage, shield, control = zip(*metrics)
    n = len(values)
    return ActionEstimate(option.skill_name, option.target_key, option.effect_scope,
                          fmean(values), stdev(values) / sqrt(n) if n > 1 else None, n, 0.,
                          fmean(damage), fmean(shield), None if control[0] is None else fmean(control),
                          endings.count("terminal"), endings.count("depth"), endings.count("unmodeled"), tactical)


def _live_decision(root, options, inference, rng, budget, depth, weights, stop, known_targets, selection_stop,
                   forecast_moves=(),forecast_stop=None):
    actor = root.next_actor
    protected={k for k,states in root._field.states.items()
               if "不洁之力" in states or "沉眠" in states or not root._summons.received(k)}
    if protected:
        # An immune focus is dominated for pure attacks, but may still be worth
        # controlling, dispelling or pushing. Preserve an unavoidable last target.
        damage_only={s.name for s in root._units[actor].skills if
                     getattr(s,"effects",()) and all(e["type"] in ("basic","damage") and
                     not e.get("on_hit_status") for e in s.effects)}
        alternatives={o.skill_name for o in options if o.target_key not in protected}
        options=tuple(o for o in options if o.target_key not in protected
                      or o.skill_name not in damage_only & alternatives)
    side = root._units[actor].side
    mode = "belief" if inference is not None else "known"
    policy = _TurnPolicy(root, root._units[actor], weights)
    tactical = {option: policy.score(option) for option in options}
    # Live tie-break only. A discount matters when the recipient can spend
    # orbs soon. Never manufacture wins or alter the paired outcome samples.
    for option in options:
        key=option.target_key
        if key not in policy.ready or policy.board.blocked(key):
            continue
        for effect in policy.effects.get(option.skill_name,()):
            if effect["type"]=="shorten_debuff" and "入梦" in policy.board.states[key]:
                # Pulling a marked damage dealer can convert the discount into
                # an immediate attack. Don't credit a locked or cooling skill.
                recipient=root._units[key]
                usable=[s for s in recipient.skills if isinstance(s,DeclaredSkill)
                        and s.kind=="active" and s.castable and s.cost
                        and (key,s.name) not in root._kit.cooldowns
                        and root._kit.payment(recipient,s)[0]==0]
                if usable:
                    gain=min(1.-policy.ready[key],effect.get("pull_if_none",0.))
                    if any(st.effect.negative for st in policy.board.states[key].values()):
                        gain=min(gain,effect.get("pull_if_shortened",0.))
                    saving=min(3,max(s.cost for s in usable))
                    tactical[option]+=dot({"orb_gain":saving*gain*policy.threat[key]},weights)
            if effect["type"]!="status":
                continue
            state=effect.get("status",{})
            if not state.get("orb_discount") or state["name"] in policy.board.states[key]:
                continue
            recipient=root._units[key]
            cost=max((root._kit.payment(recipient,s)[0] for s in recipient.skills
                      if isinstance(s,DeclaredSkill) and s.kind=="active" and s.castable
                      and (key,s.name) not in root._kit.cooldowns),default=0)
            saving=min(cost,state["orb_discount"])
            # When no order is visible, all units receive the same gauge prior.
            # Prefer a living carry able to use the discount over an arbitrary seat.
            available=.5+.5*policy.ready[key]
            pressure=(policy.threat[key]+policy.health[key])/2
            tactical[option]+=dot({"orb_gain":saving*available*pressure},weights)
    by_skill = {}
    for option in options:
        by_skill.setdefault(option.skill_name, []).append(option)
    completed = 0

    def matched_round(commands, samples, source=rng):
        nonlocal completed
        if len(commands) > budget - completed or (stop and stop()):
            return False
        seed = source.getrandbits(128)
        world = root.clone(seed=seed) if inference is None else sample_battle(root, inference, source, seed=seed)
        results = []
        for index, command in enumerate(commands):
            if stop and stop():
                return False
            trial = world if index == len(commands)-1 else world.clone(seed=seed)
            result = _rollout(trial, command, side, depth, weights, stop, horizon_average=True)
            if result is None:
                return False
            results.append(result)
        # Only complete blocks have identical opponents and random seeds for every target.
        for command, result in zip(commands, results):
            samples[command].append(result)
        completed += len(results)
        return True

    pilot = {o: [] for o in options}
    extended = budget > 128
    pilot_rounds = min(2, max(1, budget // (3 * len(options))))
    if extended:
        pilot_rounds = min(5, max(2, budget // (8 * len(options))))
    for index in range(pilot_rounds):
        if index and selection_stop and selection_stop():
            break
        if not matched_round(options, pilot):
            break
    if not pilot[options[0]]:
        return EvaluationReport(actor, side, mode, (), completed, depth)

    def mean(option, samples):
        return fmean(run[0] for run in samples[option])

    def tie_break(o):
        return tactical[o], o.target_key in known_targets

    def rank(o, samples):
        # Only exact ties use the one-turn heuristic, then name availability.
        return mean(o, samples), tie_break(o)

    # The pilot screens targets, not skills. Cap the number of chances per
    # skill, and validate the runners-up on the same fresh draws as the leaders.
    width = 3 if extended else 2
    groups = []
    for group in by_skill.values():
        pool = sorted(group, key=lambda o: o.target_key or "")
        if len(pool) > width:
            # Shuffle before a stable sort so exact ties at the cutoff rotate
            # across seeds without consuming a draw or favoring early seats.
            Random(group[0].skill_name + repr(root._rng.getstate())).shuffle(pool)
        groups.append(sorted(pool, key=lambda o: rank(o, pilot), reverse=True)[:width])
    contenders = [o for group in groups for o in group]
    predicted = max(contenders, key=lambda o: rank(o, pilot))
    agrees = (extended and len(pilot[predicted]) >= 2
              and (predicted.skill_name, predicted.target_key) in forecast_moves
              and sum((mean(o, pilot), tactical[o]) == (mean(predicted, pilot), tactical[predicted])
                      for o in options) == 1)
    comparison = {o: [] for o in contenders}
    # Pilot worlds are paired across *all* commands. Keep them for ranking.
    # The separate fresh columns still drive replay and the forecast sample floor.
    evidence = {o: list(pilot[o]) for o in contenders}
    best = predicted

    def competitive(o):
        # Uncertainty can prevent a forecast shortcut, never reverse a ranking.
        differences = [a[0] - b[0] for a, b in zip(evidence[best], evidence[o])]
        se = stdev(differences) / sqrt(len(differences)) if len(differences) > 1 else 1.
        # Paired comparisons can contain only a few worlds on a short input.
        # 95% Student t cutoffs for the first ten degrees of freedom.
        df=len(differences)-1
        critical=(float("inf"),12.71,4.30,3.18,2.78,2.57,2.45,2.36,2.31,2.26,2.23)
        cutoff=critical[df] if df<len(critical) else 2.09 if df<30 else 1.96
        return fmean(differences) <= max(.005, cutoff * se)

    # Replaying just this RNG reproduces each hidden team and battle seed.
    # Keep the main RNG moving forward for any additional target rounds.
    replay = Random(0)
    replay.setstate(rng.getstate())
    if len(groups) > 1:
        # Keep the target sample floor of the old 1/2 (extended: 3/4)
        # split, paying only for targets missing from each shared round.
        # A self-only skill needs no separate target-selection budget.
        share = 4 if extended else 2
        remaining = budget - completed
        largest = max(map(len, by_skill.values()))
        target_floor = remaining * (share - 1) // (share * largest)
        reserve = max(0, largest - width) * target_floor
        rounds = (remaining - reserve) // len(contenders)
        for _ in range(rounds):
            if selection_stop and selection_stop():
                break
            if not matched_round(contenders, comparison):
                break
            for o in contenders:
                evidence[o].append(comparison[o][-1])
            if agrees and len(comparison[predicted]) >= 12:
                best = max(contenders, key=lambda o: rank(o, evidence))
                if best != predicted:
                    agrees = False
                elif not any(competitive(o) for o in contenders if o != best):
                    break

    # Reduce to one command per skill only AFTER the matched comparison.
    reps = [max(group, key=lambda o: rank(o, evidence)) for group in groups]
    best = max(reps, key=lambda o: rank(o, evidence))
    skill = best.skill_name
    confirmed = (agrees and best == predicted and
                 (len(groups) == 1 or (len(comparison[best]) >= 12 and
                  not any(competitive(o) for o in contenders if o != best))))
    targets = by_skill[skill]
    samples = {o: list(pilot[o]) for o in targets}
    missing = [o for o in targets if o not in comparison]
    # Complete only the winning skill's missing columns. Never mix unmatched
    # draws into the target scores, including when the deadline interrupts.
    for i in range(len(comparison[best])):
        if missing and not matched_round(missing, samples, replay):
            break
        for o in targets:
            if o in comparison:
                samples[o].append(comparison[o][i])
    target_limit = 128 if extended and len(targets) == 1 else budget
    while len(samples[targets[0]]) < target_limit:
        if confirmed and len(samples[targets[0]])>=16 and forecast_stop and forecast_stop():
            if predicted == max(targets, key=lambda o: rank(o, samples)):
                break
            confirmed=False
        if not matched_round(targets, samples):
            break
    estimates = [_estimate(o, samples[o], tactical[o]) for o in targets]
    estimates.sort(key=lambda item: (-item.win_rate, -item.tactical_value, item.target_key not in known_targets))
    best_rate = estimates[0].win_rate
    ranked = tuple(replace(item, delta_vs_best=item.win_rate - best_rate) for item in estimates)
    # Save the paired selection evidence separately from the later, deeper
    # target-only pass. A finished report otherwise loses all rejected skills.
    comparison_log=tuple((o.skill_name,o.target_key,round(mean(o,evidence),5),len(evidence[o]))
                         for o in reps)
    report = EvaluationReport(actor, side, mode, ranked, completed, depth,skill_comparison=comparison_log)
    if confirmed and report.recommendation and (ranked[0].skill_name,ranked[0].target_key) in forecast_moves:
        return replace(report, forecast_confirmed=True)
    return report


def evaluate_actions(battle: Battle, inference: SoulInference | None = None, *,
                     total_rollouts: int = 128, max_turns: int = 40, seed: int = 0, weights: PolicyWeights | None = None,
                     stop=None, paired=False, live_targets=None, selection_stop=None,
                     forecast_moves=(),forecast_stop=None) -> EvaluationReport:
    """Rank legal commands by expected win value. Budget is total across commands, depth includes root.

    The live sidebar selects a skill and compares its targets on matched draws.
    Offline equal allocation has at most one trajectory difference between commands. A fresh RNG
    drives each rollout. Standard errors are sample errors of terminal/cutoff values and
    are undefined for one observation. They do not measure simulator or heuristic bias.
    """
    if type(total_rollouts) is not int or total_rollouts < 1 or type(max_turns) is not int or max_turns < 1:
        raise ValueError("Rollout budget and depth must be positive integers")
    weights = weights or load_weights()
    rng = Random(seed)
    root = battle.clone(seed=rng.getrandbits(128))
    options = legal_actions(root)
    actor = root.next_actor
    side = root._units[actor].side if actor is not None else None
    mode = "belief" if inference is not None else "known"
    if not options:
        return EvaluationReport(actor, side, mode, (), 0, max_turns)
    if total_rollouts < len(options):
        raise ValueError(f"Budget must cover all {len(options)} root actions")
    if live_targets is not None:
        return _live_decision(root, options, inference, rng, total_rollouts, max_turns, weights, stop,
                              live_targets, selection_stop,forecast_moves,forecast_stop)
    samples = {option: [] for option in options}
    order = list(options)
    rng.shuffle(order)
    for i in range(total_rollouts):
        if stop is not None and stop():
            break
        option = order[i % len(order)]
        if paired and i % len(order) == 0:
            pair_seed = rng.getrandbits(128)
        world_rng = Random(pair_seed) if paired else rng
        sim_seed = world_rng.getrandbits(128)
        world = (root.clone(seed=sim_seed) if inference is None else
                 sample_battle(root, inference, world_rng, seed=sim_seed))
        result = _rollout(world, option, side, max_turns, weights, stop)
        if result is None:
            break
        samples[option].append(result)
    completed = sum(map(len, samples.values()))
    if not all(samples.values()):
        return EvaluationReport(actor, side, mode, (), completed, max_turns)
    estimates = [_estimate(option, results) for option, results in samples.items()]
    estimates.sort(key=lambda item: -item.win_rate)
    best = estimates[0].win_rate
    ranked = tuple(replace(item, delta_vs_best=item.win_rate - best) for item in estimates)
    return EvaluationReport(actor, side, mode, ranked, completed, max_turns)

