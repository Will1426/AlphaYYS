"""Four-piece hooks. Wheel, Oil and Bell use soul rows 9, 66 and 12, verified 2026-12-09
against https://yys.huijiwiki.com/wiki/御魂检索器 . See also duel-primitives.md.
"""

from combat_effects import Status


SOUL_IDS = {"火灵": 14, "招财猫": 7, "蚌精": 25, "薙魂": 29, "共潜": 44, "破势": 21,
            "狂骨": 31, "青女房": 40, "魅妖": 26, "地藏像": 1, "隐念": 50, "伤魂鸟": 20,
            "轮入道": 9, "油赤子": 66, "钟灵": 12, "骰子鬼": 24, "返魂香": 30, "日女巳时": 10, "应声虫": 52,
            "木魅": 28, "海月火玉": 47, "针女": 27}
FIRE_SPIRIT_ORBS = 3
FORTUNE_ORBS = 2
FORTUNE_CHANCE = 0.50
CLAM_MAX_HP_RATIO = 0.10
GUARD_CHANCE = 0.50
GUARD_REDUCTION = 0.20
GUARD_SHARE = 0.50
SHADOW_HP_THRESHOLD = 0.70
SHADOW_BONUS = 0.40
BONUS_PER_REMAINING_ORB = 0.08  # 狂骨
ICE = Status("青女房·冰封", "buff", turns=1, dispellable=False, blocks_action=True,
             defense_factor=2, immune_negative=True)


class SoulHooks:
    def __init__(self, field, pools, rng):
        self.field = field
        self.pools = pools
        self.rng = rng
        self.lethal_save_used = set()
        self.hidden_hits = {}
        self.death_stacks = {}
        self.spell_bonus = None
        self.proc_owners = set()
        self.wood_attack = None

    def open_battle(self, reserves):
        for side, pool in self.pools.items():
            team = [unit for unit in self.field.units.values() if unit.side == side]
            if any(unit.soul == "火灵" for unit in team):
                pool.balance = min(pool.cap, pool.balance + FIRE_SPIRIT_ORBS)
            oil = next((u for u in team if u.soul == "油赤子"), None)
            if oil:
                reserves[(oil.key, "灵元")] = 2
                self.field.oil_owners[side] = oil.key
            clams = [unit for unit in team if unit.soul == "蚌精"]
            for recipient in team:
                # The fixture retains the strongest same-name shield on each recipient.
                shield = max((self._clam_shield(unit) for unit in clams), default=0)
                self.field.add_shield(recipient.key, shield, turns=1, dispellable=False, name="蚌精")

    def _clam_shield(self, wearer):
        critical = wearer.crit == 1 or (wearer.crit > 0 and self.rng.random() < wearer.crit)
        return self.field.max_hp[wearer.key] * CLAM_MAX_HP_RATIO * (wearer.crit_damage if critical else 1)

    def maximum_start_balance(self, actor):
        """Upper bound before rolling any start effects, for rejecting impossible casts."""
        pool = self.pools[actor.side]
        if self.field.has_soul(actor.key, "招财猫"):
            return min(pool.cap, pool.balance + FORTUNE_ORBS)
        return pool.balance

    def roll(self,key,chance):
        if key in self.field.ready_dream and self.field.units[key].soul==self.field.soul_of(key):
            self.field.ready_dream.discard(key)
            self.proc_owners.add(key)
            return True
        success = self.rng.random()<chance
        if success:
            self.proc_owners.add(key)
        return success

    def start_turn(self, actor):
        if self.field.has_soul(actor.key, "招财猫") and self.roll(actor.key,FORTUNE_CHANCE):
            pool = self.pools[actor.side]
            pool.balance = min(pool.cap, pool.balance + FORTUNE_ORBS)

    def wheel_turn(self, actor):
        return (self.field.living(actor.key) and self.field.has_soul(actor.key, "轮入道")
                and self.roll(actor.key, .20))

    def control_hit(self, actor, name=None):
        name = name or self.field.soul_of(actor.key)
        if name == "魅妖":
            effect, chance = Status("混乱", "control", 1, confuses=True), .25
        elif name == "钟灵":
            stunned = any(u.side != actor.side and self.field.living(k) and "眩晕" in self.field.states[k]
                          for k, u in self.field.units.items())
            effect, chance = Status("眩晕", "control", 1, blocks_action=True, dispellable=False), .10 if stunned else .20
        else:
            return None
        if actor.key in self.field.ready_dream and actor.soul == name:
            self.field.ready_dream.discard(actor.key)
            chance = 1.
        return effect, chance

    def guardian(self, target):
        # Unique effect, one roll per attack, shared by all its segments.
        eligible = [unit.key for unit in self.field.units.values()
                    if unit.side == target.side and unit.key != target.key
                    and self.field.has_soul(unit.key, "薙魂") and self.field.living(unit.key)]
        if not eligible:return None
        certain = [key for key in eligible if key in self.field.ready_dream and self.field.units[key].soul == "薙魂"]
        if certain:
            self.field.ready_dream.discard(certain[0])
            return certain[0]
        if self.rng.random() >= GUARD_CHANCE:
            return None
        return eligible[0] if len(eligible) == 1 else self.rng.choice(eligible)

    def outgoing(self, actor, target, paid_balance):
        factor = 1.
        if self.field.has_soul(actor.key, "破势"):
            hp_ratio = self.field.hp[target] / self.field.max_hp[target]
            factor += SHADOW_BONUS if hp_ratio > SHADOW_HP_THRESHOLD else 0.
        if self.field.has_soul(actor.key, "狂骨"):
            factor += BONUS_PER_REMAINING_ORB * paid_balance
        return factor

    def after_contact(self, battle, source, target, hit, wood, *, offensive=True, defensive=True):
        """Extra damage cannot recursively proc a set. Wood shares one success per attack."""
        f = self.field
        if hit.damage <= 0 or source.side == f.units[target].side:
            return None
        living = f.living(target)
        taunted = .4 if any("嘲讽" in name for name in f.states[source.key]) else 1.
        if defensive:
            if living and f.has_soul(target, "返魂香") and f.living(source.key):
                if battle.apply_status(target, source.key, Status("眩晕", "control", 1, blocks_action=True,
                                      dispellable=False), base_chance=.25*taunted) == "applied":
                    self.proc_owners.add(target)
            if not wood and self.pools[source.side].balance:
                for wearer in f.units.values():
                    if wearer.side != source.side and f.living(wearer.key) and f.has_soul(wearer.key, "木魅"):
                        if self.roll(wearer.key, .25*taunted):
                            self.pools[source.side].balance -= 1
                            wood.add(wearer.key)
                            break
        if living and offensive and f.living(source.key) and f.has_soul(source.key, "日女巳时"):
            buff = any(s.effect.kind == "buff" or (s.effect.mark and not s.effect.negative) for s in f.states[target].values())
            if self.roll(source.key, .30 if buff else .20):
                battle.delay_gauge(target, .30)
        if living and offensive and hit.critical and f.living(source.key) and f.has_soul(source.key, "针女") and self.roll(source.key, .40):
            value = min(.10*f.max_hp[target], 1.20*f.effective_attack(source))
            return battle._take_damage(target,value,0.,False,hit.segment,False,1.,source=source.key,
                                       fixed=True,ignore_souls=False)
        return None

    def assist(self, battle, actor, skill, primary):
        assisted = set()
        if (not primary or not battle._basic(skill) or self.field.units[primary].side == actor.side
                or not self.field.living(primary)):
            return assisted
        for u in tuple(self.field.units.values()):
            if (u.side == actor.side and u.key != actor.key and self.field.living(u.key)
                    and not self.field.blocked(u.key) and self.field.has_soul(u.key, "应声虫")
                    and self.field.living(primary) and self.roll(u.key,.2)):
                if battle._turns.extra_basic(u.key, primary, label="应声虫"):
                    assisted.add(u.key)
        return assisted

    def end_bout_hits(self, source):
        for pair in tuple(self.hidden_hits):
            if pair[0] == source:
                del self.hidden_hits[pair]

    def record_hp_hit(self, source, target):
        # Only an actual enemy HP decrease advances this target's cycle.
        if self.field.units[source].side != self.field.units[target].side and self.field.has_soul(source, "隐念"):
            pair = (source, target)
            self.hidden_hits[pair] = (self.hidden_hits.get(pair, 0) + 1) % 3

    def hit_factor(self, source, target):
        factor = 1.
        if self.field.has_soul(source, "伤魂鸟"):
            factor += .20 * self.death_stacks.get(source, 0)
        if self.field.units[source].side != self.field.units[target].side and self.field.has_soul(source, "隐念"):
            pair = (source, target)
            step = self.hidden_hits.get(pair, 0)
            factor += .2 + .2 * step
        return factor

    def death(self, target):
        if self.field.units[target].unit_kind in {"summon", "monster"}:
            return
        for key in self.field.units:
            if self.field.living(key) and self.field.has_soul(key, "伤魂鸟"):
                self.death_stacks[key] = min(6, self.death_stacks.get(key, 0) + 1)
                self.field.heal(key, self.field.max_hp[key] * .20)

    def reactive_shield(self, target, source):
        if not self.field.has_soul(target, "地藏像"):
            return
        wearer = self.field.units[target]
        taunted = any("嘲讽" in name for name in self.field.states[source])
        factor = .4 if taunted else 1.
        for key, unit in self.field.units.items():
            if unit.side != wearer.side or not self.field.living(key):
                continue
            chance = (1. if key == target else .30) * factor
            if chance < 1 and not self.roll(target,chance):
                continue
            value = self._clam_shield(wearer)
            # A same-name proc refreshes the barrier instead of stacking its full value.
            shields = self.field.shields[key]
            shields[:] = [s for s in shields if s.name != "地藏像"]
            self.field.add_shield(key, value, turns=1, name="地藏像")

    def save_from_lethal(self, key):
        if not self.field.has_soul(key, "青女房") or key in self.lethal_save_used:
            return 0.0
        self.lethal_save_used.add(key)
        self.field.states[key].clear()
        self.field.shields[key].clear()
        self.field.hp[key] = self.field.max_hp[key]
        self.field.put_status(key, ICE, 1.0)
        return self.field.hp[key]

    def end_turn(self, actor, dealt_damage):
        if not self.field.has_soul(actor.key, "共潜") or not self.field.living(actor.key):
            return ()
        choices = [(key, name) for key, states in self.field.states.items()
                   if self.field.living(key) and self.field.units[key].side == actor.side
                   for name, active in states.items()
                   if active.effect.negative and active.effect.dispellable and not active.effect.mark]
        limit = 1 if dealt_damage else 3
        chosen = self.rng.sample(choices, min(limit, len(choices)))
        for key, name in chosen:
            self.field.dispel(key, name)
        return tuple(chosen)

    def expired(self, key, effects):
        if self.field.living(key) and any(effect is ICE for effect in effects):
            self.field.hp[key] = self.field.max_hp[key]
