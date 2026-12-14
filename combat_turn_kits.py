"""时之隙 and dreams. Rules from the 2026-11-03 CN catalog and the 2025-12-17 maintenance."""
from collections import deque
from dataclasses import dataclass

from combat_effects import Status


@dataclass
class Meal:
    cook: str
    damage: float = 0.
    remaining: int | None = None


class TurnKits:
    def __init__(self, battle):
        self.b = battle
        self.field = battle._field
        self.by_name = {}
        for unit in battle._units.values():
            for skill in unit.skills:
                self.by_name.setdefault(skill.name, {})[unit.key] = skill
        self.rifts = deque()
        self.glory = {}
        self.delayed = {}
        self.meals = {}
        self.mastery = {}
        self.rewind_loss = {}
        self.rewind_used = {}
        self.dice_counter = None
        self.outside = 0
        self.mirror_owners = {}
        # The mirror records recipients at cast time, independently of shield survival.
        self.mirror_targets = {}
        self.mirror_bouts = {}

    def holders(self, name, side=None):
        for key, skill in self.by_name.get(name, {}).items():
            if (self.field.living(key) and key not in self.field.apparitions and key not in self.field.tombs
                    and not self.field.flag(key, "seals_passive") and
                    (side is None or self.field.units[key].side == side)):
                yield key, skill

    def opening(self):
        for side in self.b._orbs:
            zen = next(self.holders('心净明', side), None)
            if zen:
                for unit in self.field.units.values():
                    if unit.side == side and unit.unit_kind != 'summon':
                        self.field.starting_resist_bonus[unit.key] = .25
            mirror = next(self.holders('万法皆空', side), None)
            if mirror:
                self.mirror_owners[side] = mirror[0]
                self.field.mirror_resist[mirror[0]] = .60 if mirror[1].max_level else .30
            owner = next(self.holders("溯回时隙", side), None)
            if owner and owner[1].max_level:
                team = [u for u in self.field.units.values() if u.side == side and u.unit_kind == "shikigami"]
                if team:
                    target = max(team, key=lambda u: u.attack)
                    self.glory[side] = (target.key, 1, owner[0])

    def queue(self, key, owner):
        if self.field.living(key) and key not in self.field.tombs and "时之缝" not in self.field.states[key]:
            self.rifts.append((key, owner))

    def pending(self):
        while self.rifts and (self.rifts[0][0] not in self.b._gauges
                              or self.rifts[0][0] in self.field.tombs
                              or "时之缝" in self.field.states[self.rifts[0][0]]):
            self.rifts.popleft()
        return self.rifts[0] if self.rifts else None

    def consume_glory(self, side, *, target=None):
        item = self.glory.get(side)
        if not item or target is not None and item[0] != target:
            return None
        key, charges, owner = item
        if charges == 1:
            del self.glory[side]
        else:
            self.glory[side] = (key, charges - 1, owner)
        return key, owner

    def mirror_quickens(self, key):
        unit = self.field.units[key]
        owner = self.mirror_owners.get(unit.side)
        return (owner is not None and unit.unit_kind != "summon" and self.field.living(owner)
                and owner not in self.field.tombs and owner not in self.field.apparitions
                and self.field.visible_to(self.field.units[owner], key)
                and (owner, "万法皆空") in self.b._kit.cooldowns)

    def finish_mirror(self, actor):
        # The mirror counts the casting turn as one, and flips when count > 2.
        # A cooldown reset ends the speed aura, not the black state.
        if actor.key not in self.mirror_bouts or not self.field.living(actor.key):
            return
        self.mirror_bouts[actor.key] += 1
        if self.mirror_bouts[actor.key] <= 2:
            return
        maxed = self.by_name["万法皆空"][actor.key].max_level
        for key in self.mirror_targets.pop(actor.key, ()):
            if not self.field.living(key) or key in self.field.apparitions or key in self.field.tombs:
                continue
            maximum = self.field.max_hp[key]
            current = self.field.hp[key]
            flipped = min(maximum, max(1., maximum * .2 if maxed else 0., maximum - current))
            # On inversion, a zero
            # delta is changed to +1 before writing HP, unlike shared life changes.
            delta = flipped - current
            self.field.shift_life(key, 1. if delta == 0. else delta)
        self.release_mirror(actor.key)

    def release_mirror(self, owner):
        # Expiry flips first. Defeat of the caster only removes the remaining wards.
        self.mirror_targets.pop(owner, None)
        self.mirror_bouts.pop(owner, None)
        for key, layers in self.field.shields.items():
            for layer in tuple(layers):
                if layer.name == "神镜庇佑" and layer.clock_owner == owner:
                    layers.remove(layer)
                    self.shield_ended(key, layer)

    def shield_ended(self, key, layer):
        if layer.name != "神镜庇佑":
            return
        owner = layer.clock_owner
        skill = self.by_name.get("万法皆空", {}).get(owner)
        if not skill:
            return
        if layer.amount and self.field.living(key) and key not in self.field.apparitions:
            self.field.restore(key, layer.amount * (.75 if skill.max_level else .25))
        if self.field.living(owner) and owner not in self.field.apparitions:
            old = self.field.states[owner].get("神镜·加速")
            bonus = min(60, 10 + (old.effect.speed_delta if old else 0))
            self.b.apply_status(owner, owner, Status("神镜·加速", "buff", 1,
                                                     dispellable=False, speed_delta=bonus))

    def open_rift(self, actor, key, skill):
        if actor.side != self.field.units[key].side:
            state = Status("时之缝", "debuff", 2 if skill.max_level else 1,
                           gauge_locked=True, dispellable=False, mark=True)
            self.b.apply_status(actor.key, key, state, base_chance=1.)
            return
        self.queue(key, actor.key)
        self.glory[actor.side] = (key, 1 if actor.key == key else 2, actor.key)
        if actor.key == key:
            from combat_kits import TimedValue
            self.b._kit.cooldowns[(key, skill.name)] = TimedValue(skill.name, 1)

    def before(self, key):
        debt = self.delayed.pop(key, 0.)
        if debt and self.field.living(key):
            self.field.shift_life(key, -min(debt, max(0., self.field.hp[key] - 1.)))
        if key in self.by_name.get("心净明", {}) and self._effective_owner(key, "心净明"):
            group = [k for k in self.field.targets(self.field.units[key], "all_allies", None)
                     if self.field.units[k].unit_kind != "summon" and k not in self.field.apparitions]
            if group:
                ratio = sum(self.field.hp[k] / self.field.max_hp[k] for k in group) / len(group)
                for k in group:
                    self.field.shift_life(k, self.field.max_hp[k] * ratio - self.field.hp[k])

    def _effective_owner(self, key, name):
        owner = next(self.holders(name, self.field.units[key].side), None)
        return owner is not None and owner[0] == key

    def defer(self, key, damage):
        if damage > 0 and key in self.by_name.get("溯回时隙", {}) and self._effective_owner(key, "溯回时隙"):
            self.delayed[key] = self.delayed.get(key, 0.) + damage * .4
            return damage * .6
        return damage

    def out_of_turn(self, key):
        opened = self.b._open
        return self.outside or opened is not None and (opened.rift or opened.key != key)

    def damage_factor(self, actor, skill):
        result = 1.50 if self.dice_counter == actor.key else 1.
        if self.out_of_turn(actor.key):
            cook = next(self.holders("热浪", actor.side), None)
            time_stopped = (skill.name == '烬时之斩' and self.by_name.get(skill.name, {}).get(actor.key)
                            and self.by_name[skill.name][actor.key].max_level
                            and self.b._open and self.b._open.rift)
            if cook and not time_stopped:
                result *= 1.50 if cook[1].max_level else 1.30
            opened = self.b._open
            if opened and opened.rift and opened.key == actor.key:
                owner = self.by_name.get("溯回时隙", {}).get(opened.rift_owner)
                if owner and owner.max_level:
                    result *= 1.40
                if skill.name == "烬时之斩" and self.by_name[skill.name][actor.key].max_level:
                    result *= 1.45
        elif actor.key in self.meals and self.meals[actor.key].remaining is None:
            result *= .70
        return result

    def hit(self, actor, hit):
        meal = self.meals.get(actor.key)
        if (meal and meal.remaining is None and not self.out_of_turn(actor.key) and
                hit.redirected_from is None and self.field.units[hit.target].side != actor.side):
            if not hit.recovered:
                meal.damage += hit.hp_loss
        key = hit.target
        if key not in self.by_name.get("曜时之旅", {}) or not self._effective_owner(key, "曜时之旅"):
            return
        self.rewind_loss[key] = self.rewind_loss.get(key, 0.) + hit.hp_loss / self.field.max_hp[key]
        counter = (key, "回溯")
        while self.rewind_loss[key] >= .25 and self.b._kit.counters[counter] > 0 and self.field.living(key):
            self.rewind_loss[key] -= .25
            self.b._kit.counters[counter] -= 1
            self.spend_rewind(key)

    def spend_rewind(self, key):
        used = self.rewind_used.get(key, 0) + 1
        self.rewind_used[key] = used % 3
        if used == 3 and self.field.living(key):
            self.field.restore(key, self.field.max_hp[key])
        maxed = self.by_name["曜时之旅"][key].max_level
        states = self.field.states[key]
        count = min(3, 1 + sum(n.startswith("回溯·") for n in states))
        self.field.put_status(key, Status(f"回溯·{count}", "buff", 1, dispellable=False,
                                        speed_delta=25 if maxed else 15, taken_factor=.75 if maxed else .85), 1.)

    def on_cast(self, actor, skill, selected):
        if skill.name == "日耀时辉":
            extra = self.consume_glory(actor.side)
            if extra:
                self.queue(*extra)
        if skill.name == "曜时之旅":
            self.queue(actor.key, actor.key)
        if skill.name == "梦想料理":
            self.meals[selected] = Meal(actor.key)

    def assists(self, actor, skill, selected, assisted=()):
        if not selected or not self.field.living(selected) or self.out_of_turn(actor.key):
            return
        if self.field.units[selected].side == actor.side or selected in self.field.tombs:
            return
        cook = next(self.holders("热浪", actor.side), None)
        if (cook and cook[1].max_level and cook[0] != actor.key
                and cook[0] not in assisted and skill.scope == "enemy"):
            allies = [u for u in self.field.units.values() if u.side == actor.side and u.unit_kind != "summon"]
            if max(allies, key=lambda u: u.crit_damage).key == actor.key and not self.field.blocked(cook[0]):
                self.extra_basic(cook[0], selected)
        if not self.b._basic(skill):
            return
        host = next((k for k, s in self.holders("星火满天", actor.side)
                     if "星火" in self.b.fields_for(k)), None)
        if host and self.field.living(selected):
            maxed = self.by_name["星火满天"][host].max_level
            if maxed or self.b._rng.random() < .5:
                self.extra_basic(actor.key, selected, starfire=True)

    def extra_basic(self, key, selected, *, starfire=False, label=None):
        if (any(name in self.field.states[key] for name in ('影切', '心剑', '时之缝')) or not self.field.living(key)
                or not self.field.living(selected) or self.field.blocked(key)):
            return
        actor = self.field.units[key]
        stance = self.b.stance_of(key) or "neutral"
        kit = self.b._classic.by_key.get(key) if self.b._classic else None
        basic = next((s for s in actor.skills if self.b._basic(s)
                      and getattr(s, 'scope', 'enemy') == 'enemy'
                      and getattr(s, 'slot', 1) == 1
                      and (not kit or not hasattr(kit, 'allowed') or kit.allowed(s.name, selected))
                      and getattr(s, "requires_stance", None) in (None, stance)
                      and getattr(s,"forbidden_stance",None) != stance), None)
        if basic is None:
            return
        rows = getattr(basic, "effects", ()) or (dict(type="basic", multipliers=basic.multipliers),)
        self.outside += 1
        try:
            hits = []
            for row in rows:
                if row['type'] == 'classic_action' and basic.name == '叶刃':
                    hits.extend(kit.blades(selected, starfire=starfire))
                    continue
                if row["type"] != "basic":
                    continue
                shot = {**row, "ignore_target_souls": starfire, "extra_starfire": starfire}
                from combat_sim import MultiHit
                shape = MultiHit(basic.name, tuple(row["multipliers"]), 0)
                hits.extend(self.b._direct_hits(actor, shape, (selected,), self.b.orbs_for(actor.side), shot, selected))
            if starfire:
                self.field.heal(key, .3 * sum(h.hp_loss for h in hits))
            self.b._kit.log.append(("reaction", key, label or ("星火追加" if starfire else "热浪助战"), (selected,),tuple(hits), ()))
            return True
        finally:
            self.outside -= 1

    def finish_meals(self, key):
        for diner, meal in list(self.meals.items()):
            if not self.field.living(diner) or not self.field.living(meal.cook):
                del self.meals[diner]
                continue
            cook = self.field.units[meal.cook]
            maxed = self.by_name["梦想料理"][cook.key].max_level
            if meal.remaining is None:
                if diner != key:
                    continue
                meal.remaining = 3
                self.field.states[diner].pop("用餐", None)
                stacks = min(5, self.mastery.get(cook.key, 0) + 1)
                self.mastery[cook.key] = stacks
                self.field.attack_growth[cook.key] = .3 * stacks
                if maxed:
                    self.field.put_status(diner, Status("庇护", "buff", 1), 1.)
                    for ally in self.field.targets(cook, "all_allies", None):
                        self.field.heal(ally, self.field.effective_attack(cook) * .78)
                continue
            meal.remaining -= 1
            if meal.remaining:
                continue
            del self.meals[diner]
            if self.field.blocked(diner) or "时之缝" in self.field.states[diner]:
                continue
            enemies = self.field.targets(cook, "all_enemies", None)
            if not enemies:
                continue
            cap = 30 * sum(self.field.units[k].attack for k in self.b._original_keys
                           if self.field.units[k].side == cook.side and self.field.units[k].unit_kind == "shikigami")
            # 158% of HP actually lost; the stored pool is split between living targets.
            base = min(cap, meal.damage * 1.58 / len(enemies))
            extra = self.field.effective_attack(cook) * .66 if maxed else 0.
            heat = next(self.holders("热浪", cook.side), None)
            bonus = (1.5 if heat[1].max_level else 1.3) if heat else 1.
            hits = tuple(self.b._take_damage(k, (base + extra) * bonus, 1, False, 1,
                                             False, 1, ignore_souls=True, source=diner) for k in enemies)
            self.b._kit.log.append(("post_turn", diner, "飨食", enemies, hits, ()))
