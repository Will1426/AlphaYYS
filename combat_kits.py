"""Resolve ordered declaration effects through the duel field, gauges, orbs and hit pipeline."""
from collections import defaultdict
from dataclasses import dataclass, replace

from combat_declarations import DeclaredSkill
from combat_effects import Status, SupportResult


@dataclass
class TimedValue:
    name: str
    turns: int | None
    shared_barrier: bool = False
    taken_factor: float = 1
    uses: int | None = None
    hits_used: int = 0
    expiry_pull: float = 0.


class KitState:
    def __init__(self, battle):
        self.battle = battle
        self.board = battle._field
        self.counters = defaultdict(int)
        self.stances = {}
        self.fields = {}
        self.reserves = {}
        self.cooldowns = {}
        self.log = []
        self.hooks = defaultdict(list)
        self.unique_owners = defaultdict(list)
        for owner in self.board.units.values():
            for skill in owner.skills:
                if isinstance(skill, DeclaredSkill):
                    if skill.unique_effect:
                        self.unique_owners[(owner.side, owner.species, skill.unique_effect)].append(owner.key)
                    for hook in skill.triggers:
                        self.hooks[hook["phase"]].append((owner.key, skill, hook))

    def snapshot(self, key):
        return [(table, k, value) for table in (self.fields,self.stances,self.cooldowns)
                for k,value in table.items() if k[0] == key and value.turns is not None]

    def expire(self, snapshot):
        for table,key,value in snapshot:
            if table.get(key) is value:
                value.turns -= 1
                if not value.turns:
                    del table[key]
                    if table is self.fields:
                        self.board.barriers.pop(key,None)

    def stance(self, key):
        value = self.stances.get((key,))
        return value.name if value else None

    def stance_taken_factor(self, key):
        stance = self.stances.get((key,))
        return stance.taken_factor if stance else 1

    def check(self, actor, skill, selected):
        if not skill.castable or not any(effect.get("mode", self.battle.mode) == self.battle.mode
                                        for effect in skill.effects):
            raise ValueError(f"{skill.name} 无法主动施放。{skill.unmodeled_notes}")
        classic = self.battle._classic
        owner = classic.by_key.get(actor.key) if classic else None
        if owner and hasattr(owner, "allowed") and not owner.allowed(skill.name, selected):
            raise ValueError("当前形态、印记或指定目标不满足技能条件")
        if (actor.key,skill.name) in self.cooldowns:
            raise ValueError("Skill is on cooldown")
        if skill.name == "万法皆空" and actor.key in self.battle._turns.mirror_bouts:
            raise ValueError("神镜尚未翻转")
        if skill.name=="神鸟惊弦" and self.counters[actor.key,"律音"]<3:
            raise ValueError("神鸟惊弦需要三层律音")
        if skill.name=="秘术·影分身" and skill.name in self.board.states[actor.key]:
            raise ValueError("影分身仍在场")
        stance = self.stance(actor.key)
        if (skill.requires_stance and skill.requires_stance != (stance or "neutral") or
                skill.forbidden_stance and skill.forbidden_stance == stance):
            raise ValueError("Unavailable in the current stance")
        fate = self.battle._fate
        blades = fate.sword_blades.get(actor.key,0)
        if actor.key in fate.fate_stance and skill.name != '逆魂尽断':
            raise ValueError("归骸只能施放逆魂尽断")
        if (skill.name == '神堕之力' and blades >= 5 or skill.name == '蛇神之噬' and (blades != 5 or actor.key in fate.saved_body) or
                skill.name == '审判仪式' and blades >= 5 or skill.name == '终焉裁决' and blades != 6 or
                blades == 6 and skill.name not in {'灵魂惩戒','终焉裁决'}):
            raise ValueError("神剑封印数量与技能不符")
        if skill.name == '归源术' and (selected is not None and not self.battle._teams.can_merge(actor.key,selected)):
            raise ValueError("需要可幻化或解除幻化的同伴以及足够的九尾之力")
        if skill.name == '合守' and (not self.battle._teams.one('渡灵',actor.side) or actor.key in self.battle._teams.abilities.get('渡灵',{})):
            raise ValueError("友方葛叶未能授予合守")
        if skill.name in {'终式·破空','狐影阵'} and (skill.name=='终式·破空') != bool(self.battle._teams.fusion.get(actor.key)):
            raise ValueError("需要对应葛叶形态")
        if skill.name == "离影" and self.board.hp[actor.key] >= .5 * self.board.max_hp[actor.key]:
            raise ValueError("离影主动切换要求低于半血")
        if skill.name == "梦想料理" and selected in self.battle._turns.meals and self.battle._turns.meals[selected].remaining is None:
            raise ValueError("目标已在用餐")
        if skill.name == "曜时之旅" and self.battle._open and self.battle._open.rift:
            raise ValueError("时之隙内不能重复进入")
        if selected in self.board.units and self.board.units[selected].unit_kind in skill.exclude_selected_kinds:
            raise ValueError("This kind of unit cannot be selected")
        if skill.other_only and selected == actor.key:
            raise ValueError("Select another ally")
        if not self.battle._automatic(actor.key) and skill.kind != "basic" and self.board.flag(actor.key, "silences"):
            raise ValueError("Silence permits only a basic attack")
        if skill.scope=="self" and selected==actor.key:
            return
        if skill.scope not in {"enemy","ally"} and not skill.selection_scope and selected is not None:
            raise ValueError("This skill does not accept a selected unit")

    def pre_turn_can_fund(self, actor):
        for owner_key, skill, hook in self.hooks.get("pre_turn", ()):
            owner = self.board.units[owner_key]
            if not self.board.living(owner.key) or self.board.flag(owner.key,"seals_passive"):
                continue
            who = hook["who"]
            matches = {"self":owner.key==actor.key, "ally":owner.side==actor.side, "enemy":owner.side!=actor.side}
            if matches[who] and any(e["type"] in {"reserve","orbs"} and e["amount"]>0 for e in hook["effects"]):
                return True
        return False

    def payment(self, actor, skill):
        # Select a discount without mutating it; invalid commands can be retried.
        if skill.name == "寂灭现前":
            skill = self.battle.current_skill(actor, skill)
        discounts = (st for st in self.board.states[actor.key].values() if st.effect.charges)
        magic = skill.kind == "active" if isinstance(skill,DeclaredSkill) else skill.cost > 0
        discount = max(discounts,key=lambda st:st.effect.orb_discount,default=None) if magic and skill.cost else None
        cost = max(0,skill.cost - (discount.effect.orb_discount if discount else 0))
        if magic and skill.cost and "虚妄迷障" in self.board.states[actor.key]:
            cost += 3
        if "心净明" in self.battle._turns.by_name and actor.key in self.battle._turns.by_name["心净明"]:
            cost = max(0, cost - int((1 - self.board.hp[actor.key]/self.board.max_hp[actor.key] + 1e-10)/.3))
        if skill.name=="骄阳长明" and self.battle._open and self.battle._open.rift and getattr(self.battle._masakado.kits.get(actor.key),"max_level",False):
            cost = max(0,cost-2)
        if self.battle._classic and magic and cost:
            cost = max(0, cost - self.battle._classic.total("discount", actor.key))
        if skill.name == '神堕之力':
            cost += self.battle._fate.recast[actor.key]
        if skill.name == '断末无铭':
            cost = max(0,cost-self.battle._fate.soul_dew[actor.key])
        if skill.name == '愿满夜' and actor.key in self.battle._teams.wish_discount:
            cost=max(0,cost-1)
        if skill.name == '黄泉战旗' and skill.max_level and self.battle._open and self.battle._open.rift:
            cost = max(0, cost-2)
        if skill.name == '天剑·断恶斩' and skill.max_level and self.battle._rail.sword_state(actor.key):
            cost = max(0, cost-2)
        eligible = [key for key in self.reserves if self.board.units[key[0]].side == actor.side
                    and self.board.living(key[0]) and (key[1] != '灵元' or magic)]
        return cost, discount, eligible

    def spend(self, actor, cost, discount, eligible):
        pool = self.battle._orbs[actor.side]
        deficit = max(0,cost-pool.balance)
        pool.balance -= cost-deficit
        for key in eligible:
            taken = min(deficit,self.reserves[key])
            self.reserves[key] -= taken
            if key[1] == "愿力":
                self.battle._teams.wish_use(key[0], taken)
            deficit -= taken
            if not deficit:
                break
        if discount:
            old = discount.effect
            if old.charges == 1:
                del self.board.states[actor.key][old.name]
            else:
                discount.effect = replace(old,charges=old.charges-1)

    def trigger(self, phase, acting_key, attacked=(), primary=None):
        seen = set()
        for owner_key, skill, hook in self.hooks.get(phase, ()):
            owner = self.board.units[owner_key]
            if not self.board.living(owner.key) or self.board.flag(owner.key,"seals_passive"):
                continue
            actor = self.board.units[acting_key]
            if actor.unit_kind in hook.get("exclude_actor_kinds", ()):
                continue
            if hook["who"] == "self" and owner.key != actor.key:
                continue
            if hook["who"] == "ally" and actor.side != owner.side or hook["who"] == "enemy" and actor.side == owner.side:
                continue
            token = (owner.side,owner.species,skill.name)
            if hook.get("unique") and token in seen:
                continue
            if skill.unique_effect:
                owners = self.unique_owners[(owner.side, owner.species, skill.unique_effect)]
                # Individual counters, stances and auras stay available if the first holder
                # falls or is sealed. The field reads one eligible party aura per recipient.
                local = all(e["type"] in {"counter", "stance", "aura"} for e in hook["effects"])
                if len(owners)>1 and not local and owner.key != next(
                        (k for k in owners if self.board.living(k) and not self.board.flag(k,"seals_passive")), None):
                    continue
            seen.add(token)
            targets = attacked if phase in {"after_attack","after_hit"} else (acting_key,)
            if hook.get("primary_only"):
                if primary not in targets:
                    continue
                targets = (primary,)
            effects = hook["effects"]
            if "use_field" in hook:
                field_key = (owner.key,hook["use_field"])
                active = self.fields.get(field_key)
                if active is None or not active.uses:
                    continue
                factor = 1 + min(hook.get("growth_cap",0), active.hits_used * hook.get("growth",0))
                effects = [{**e,"multipliers":[m*factor for m in e["multipliers"]]}
                           if e["type"]=="damage" else e for e in effects]
                active.hits_used += 1
                active.uses -= 1
                if not active.uses:
                    del self.fields[field_key]
                    if active.expiry_pull:
                        self.battle.advance_gauge(owner.key,active.expiry_pull)
            hits,support,affected = self.resolve(owner,skill,effects,targets,None,acting_key)
            self.log.append((phase,owner.key,skill.name,tuple(affected),tuple(hits),tuple(support)))

    def recipients(self, actor, selector, targets, selected, acting):
        if selector == "targets":
            keys = targets
        elif selector == "self":
            keys = (actor.key,)
        elif selector == "selected":
            keys = (selected,)
        elif selector == "turn_actor":
            keys = (acting,)
        elif selector == "self_and_lowest_shikigami":
            allies = [k for k in self.board.targets(actor, "all_allies", None)
                      if self.board.units[k].unit_kind == "shikigami"]
            lowest = min(allies, key=lambda k: self.board.hp[k] / self.board.max_hp[k], default=actor.key)
            keys = tuple(dict.fromkeys((actor.key, lowest)))
        else:
            keys = self.board.targets(actor,selector,None)
        return tuple(k for k in keys if k is not None and self.board.living(k))

    def basis(self, basis, actor, key):
        if basis == "caster_attack":
            return self.board.effective_attack(actor)
        if basis == "caster_defense":
            return self.board.effective_defense(actor)
        if basis == "caster_initial_defense":
            return actor.defense
        if basis == "target_attack":
            return self.board.effective_attack(self.board.units[key])
        unit = actor.key if basis.startswith("caster_") else key
        value = self.board.max_hp[unit]
        return value - self.board.hp[unit] if basis.endswith("lost_hp") else value

    def resolve(self, actor, skill, effects, targets, selected, acting):
        hits, support, affected = [], [], {}
        for row in effects:
            if not self.board.living(actor.key):
                break
            if row.get("mode", self.battle.mode) != self.battle.mode:
                continue
            kind = row["type"]
            if row.get("passive_link") and self.board.flag(actor.key,"seals_passive"):
                continue
            # Orbs belong to a team. A field-only grant defaults to its owner's pool.
            default_recipient = "self" if kind == "orbs" and skill.scope == "field" else "targets"
            selector = row.get("recipient", default_recipient)
            keys = self.recipients(actor,selector,targets,selected,acting)
            if "exclude_kinds" in row:
                keys = tuple(k for k in keys if self.board.units[k].unit_kind not in row["exclude_kinds"])
            if skill.name == "万法皆空":
                keys = tuple(k for k in keys if k not in self.board.apparitions and k not in self.board.tombs)
                if kind == "lose_hp":
                    self.battle._turns.mirror_targets[actor.key] = keys
                    self.battle._turns.mirror_bouts[actor.key] = 0
            if "below_hp" in row:
                keys = tuple(k for k in keys if self.board.hp[k] < self.board.max_hp[k]*row["below_hp"])
            if kind == "classic_action":
                if skill.name == "花烬":
                    from combat_bonds import burn_seeds
                    burn_seeds(self.battle, actor.key, selected)
                    affected.update(dict.fromkeys((actor.key, selected)))
                    continue
                kit = self.battle._classic.by_key[actor.key]
                if selected is not None and skill.name not in {'息吹','醒时花'} and not self.board.living(selected):
                    continue
                outcomes = kit.active(skill.name, selected) or ()
                hits.extend(outcomes)
                affected.update(dict.fromkeys(h.target for h in outcomes))
                affected.update(dict.fromkeys(keys))
                continue
            if kind == "heal" and skill.name == "携芳意":
                kit = self.battle._classic.by_key[actor.key]
                for key in keys:
                    amount = self.basis(row["basis"], actor, key) * row["ratio"]
                    for heal in kit.fragrance(key, amount, skill.max_level):
                        support.append(heal)
                        affected[heal.target] = None
                continue
            if kind == "aura":
                self.board.auras[(actor.key,skill.name,row["stat"])] = row
                continue
            if kind == "paint_heal":
                recovered = self.battle._summons.paint_heal(actor, selected, row)
                support.extend(recovered)
                affected.update(dict.fromkeys(r.target for r in recovered))
                continue
            if kind == "summon":
                self.battle._summons.cast(actor, row["name"], skill.max_level, selected)
                if selected is not None and skill.scope == "enemy":
                    affected[selected] = None
                continue
            if kind == "recall":
                obj = self.battle._summons.owned(actor.key, row["name"])
                if obj:
                    self.battle._summons.release(obj)
                continue
            if kind == "field":
                token = (actor.key,row["name"])
                if skill.unique_effect:
                    for owner in self.unique_owners[(actor.side, actor.species, skill.unique_effect)]:
                        if owner != actor.key:
                            old = (owner, row["name"])
                            self.fields.pop(old, None)
                            self.board.barriers.pop(old, None)
                if row['name']=='愿满夜':
                    self.board.put_status(actor.key,Status('愿满夜·抵抗','buff',row.get('turns',1),dispellable=False,mark=True),1.)
                self.fields[token] = TimedValue(row["name"], row.get("turns"), "shield_ratio" in row,
                                                uses=row.get("uses"), expiry_pull=row.get("expiry_pull",0))
                if "shield_ratio" in row:
                    self.board.barriers[token] = self.board.max_hp[actor.key]*row["shield_ratio"]*self.board.modifiers.shield
                continue
            if kind == "stance":
                key = (actor.key,)
                if row["name"] == "neutral":
                    self.stances.pop(key,None)
                else:
                    self.stances[key] = TimedValue(row["name"], row.get("turns"), taken_factor=row.get("taken_factor", 1))
                continue
            if kind == "reserve":
                key = (actor.key,row["name"])
                if skill.unique_effect:
                    for owner in self.unique_owners[(actor.side, actor.species, skill.unique_effect)]:
                        if owner != actor.key:
                            old = self.reserves.pop((owner,row["name"]), 0)
                            if old and self.board.living(owner):
                                self.reserves[key] = self.reserves.get(key,0) + old
                self.reserves[key] = min(row["maximum"],self.reserves.get(key,0)+row["amount"])
                continue
            if kind == "counter":
                if "below_hp" in row and not keys:
                    continue
                key = (actor.key,row["name"])
                self.counters[key] = self.counter_value(actor, row, self.counters[key])
                continue
            if kind == "random_hits":
                seen = {h.target for h in hits}
                repeats = defaultdict(int)
                for segment in range(row["count"]):
                    living = [k for k in keys if self.board.living(k)]
                    if not living:
                        break
                    fresh = [k for k in living if k not in seen]
                    target = self.battle._rng.choice(living if row.get("independent") else fresh or living)
                    repeats[target] += target in seen
                    ratio = row["ratio"] * row["repeat_factor"]**repeats[target]
                    shot = dict(multipliers=(ratio,),type="damage",recipient="selected")
                    hits.extend(self.battle._declared_hits(actor,skill,shot,(target,),target))
                    affected[target] = None
                    seen.add(target)
                continue
            if kind == "damage_share":
                main_damage = sum(h.hp_loss for h in hits if h.target==selected and h.redirected_from is None)
                keys = tuple(k for k in keys if k!=selected and main_damage>0)
                splash = main_damage * row["fraction"]
                if skill.name == "烈焰焚天" and main_damage > 0:
                    splash = max(1, int(splash))
                for k in keys:
                    hits.append(self.battle._take_damage(k,splash,row["fraction"],False,
                                                       1,True,1))
                affected.update(dict.fromkeys(keys))
                continue
            if not keys:
                continue
            if kind == "orbs":
                for side in dict.fromkeys(self.board.units[k].side for k in keys):
                    pool = self.battle._orbs[side]
                    pool.balance = max(0, min(pool.cap, pool.balance + row["amount"]))
                continue
            if kind in {"damage", "basic"}:
                if counter := row.get("repeat_counter"):
                    repeats = self.counters.pop((actor.key,counter),0)
                    if not repeats:
                        continue
                    row = {**row,"multipliers":list(row["multipliers"])*repeats}
                if counter := row.get("spend_counter"):
                    token = (actor.key, counter)
                    if self.counters[token] < 1:
                        continue
                    self.counters[token] -= 1
                    if counter == "回溯":
                        self.battle._turns.spend_rewind(actor.key)
                direct = self.battle.resolve_kit_attack(actor, skill, row, keys, selected)
                hits.extend(direct)
                affected.update(dict.fromkeys(hit.target for hit in direct if hit.redirected_from is None))
            else:
                for k in keys:
                    if not self.board.living(actor.key):
                        break
                    if not self.board.living(k):
                        continue
                    if kind in {'pull','push','grant_turn','swap_gauge'} and k not in self.battle._gauges:
                        continue
                    affected[k] = None
                    result = self.apply(actor,skill,row,k,selected)
                    if result is not None:
                        support.append(result)
        return hits,support,tuple(affected)

    def counter_value(self, actor, row, current):
        value = row["amount"] + (0 if row.get("set") else current)
        limit = row["maximum"]
        if row.get("hp_caps"):
            hp = self.board.hp[actor.key] / self.board.max_hp[actor.key]
            limit = max((cap for fraction, cap in row["hp_caps"] if hp <= fraction), default=limit)
        return max(row["minimum"], min(limit, value))

    def apply(self, actor, skill, row, key, selected):
        kind = row["type"]
        if skill.name=="秘术·豹眼" and kind=="pull" and "秘术·影分身" not in self.board.states[actor.key]:
            return
        if skill.name=="星之咒" and key==selected and kind=="seal":
            row=dict(row,base_chance=1.)
        fate = self.battle._fate
        if kind == 'switch_masakado':
            self.battle._masakado.stance(actor.key,self.stance(actor.key)!="攻击架势")
            return
        if kind == 'serpent_form':
            fate.enter_shell(actor.key,skill)
            return
        if kind == 'usurp':
            fate.usurp(actor.key)
            return
        if kind == 'sword_tick':
            owner=fate.swords[actor.key]
            if owner in self.battle._gauges and self.board.living(owner):
                self.board.restore(actor.key, self.board.max_hp[actor.key]*.20)
                self.battle.advance_gauge(owner,.15)
                pool=self.battle._orbs[actor.side]
                pool.balance=min(pool.cap,pool.balance+1)
            return
        if kind == 'destroy_mark':
            fate.kiss(actor.key,key)
            return
        if kind == 'wither':
            fate.withering(actor,skill,key)
            return
        if 'proc_chance' in row and self.battle._rng.random() >= row['proc_chance']:
            return
        if kind == 'merge_fox':
            self.battle._teams.merge(actor.key,key)
            return
        if kind == 'fox_guard':
            owner=self.battle._teams.one('渡灵',actor.side)
            if owner:self.battle._teams.add_ward(owner[0],key,3)
            return
        if kind == 'cleanse_black_hp':
            self.battle._life.purify(key,skill)
            return
        if kind == 'blood_flower':
            self.battle._life.set_flower(actor,key)
            return
        if kind == 'blood_price':
            self.battle._life.pay(key,self.board.max_hp[key]*row['fraction'])
            return
        if kind == 'shadow_lock':
            self.battle._rail.lock(actor.key,key)
            return
        if kind == "sword_mark":
            self.battle._forms.sword_marks[key] = actor.key, 2 if skill.max_level else 1
            return
        if kind == "armor_bond":
            self.battle._forms.attachments[actor.key] = key
            return
        if kind == "transform":
            self.battle._forms.transform(key)
            attack = self.battle._turns.by_name["烬染不夜"][key]
            self.resolve(actor, attack, attack.effects, self.board.targets(actor,"all_enemies",None), None, key)
            return
        if kind == "time_rift":
            self.battle._turns.open_rift(actor, key, skill)
            return
        if kind == "tide_mark":
            self.battle._summons.mark_dream(actor, key, skill.max_level)
            return
        if kind in {"heal","shield"}:
            amount = row.get("amount")
            if amount is None:
                ratio = row.get("selected_ratio",row["ratio"]) if key == selected else row["ratio"]
                amount = self.basis(row["basis"],actor,key) * ratio
            if kind == "heal":
                return SupportResult(key,self.board.heal(key,amount),0,None)
            size = self.board.add_shield(key, amount, turns=row.get("turns"),
                                         dispellable=row.get("dispellable", True), name=row.get("name", skill.name),
                                         clock_owner=actor.key if row.get("source_timed") else None)
            return SupportResult(key,0,size,None)
        if kind in {"status","seal"}:
            if kind == "seal":
                if row.get("except_species") and self.board.units[key].species == row["except_species"]:
                    return SupportResult(key,0,0,"immune")
                if row.get("release_if_last") and len(self.board.targets(actor,"all_enemies",None))<2:
                    return SupportResult(key,0,0,"not_applied")
                effect = Status(row["name"],"debuff",row["turns"],dispellable=row.get("dispellable",True),
                                seals_soul=True,seals_passive=row.get("passives",False),release_if_last=row.get("release_if_last",False))
            else:
                effect = Status(**row["status"])
            state = self.battle.apply_status(actor.key,key,effect,base_chance=row.get("base_chance"))
            if state == "applied":
                if effect.name=='心锁':self.board.lock_casters[key]=actor.key
                if row.get("source_timed"):
                    self.board.states[key][effect.name].clock_owner = actor.key
                if row.get("unique_side"):
                    for other,unit in self.board.units.items():
                        if unit.side==self.board.units[key].side and other!=key:
                            self.board.states[other].pop(effect.name,None)
            return SupportResult(key, 0, 0, state, effect.name)
        if kind == "pull":
            self.battle.advance_gauge(key,row["fraction"])
        elif kind == "push":
            self.battle.delay_gauge(key,row["fraction"])
        elif kind == "swap_gauge":
            self.battle.exchange_gauge(actor.key,key)
        elif kind == "grant_turn":
            if len({self.board.units[k].side for k in self.battle._gauges}) == 2:
                self.battle.grant_turn(key)
        elif kind == "lose_hp":
            loss = -self.board.shift_life(key, -self.board.hp[key] * row["fraction"])
            self.battle._guardians.loss(key, loss)
            self.battle._guardians.resolve()
        elif kind == "shorten_debuff":
            had_control = self.battle._rail.control(key)
            shortened = False
            for name,state in list(self.board.states[key].items()):
                if state.effect.negative:
                    shortened = True
                    state.turns -= row["turns"]
                    if state.turns <= 0:
                        del self.board.states[key][name]
            self.battle._rail.removed_control(key, had_control)
            if skill.name == "心净明" and skill.max_level and actor.effect_resist:
                # The shared bonus uses the original panel. Each grant has its own recipient clock.
                name = "心净明·抵抗"
                if name in self.board.states[key]:
                    name = next((name+str(i) for i in range(2, 100)
                                 if name+str(i) not in self.board.states[key]), name)
                self.battle.apply_status(actor.key, key, Status(
                    name, "buff", 2, dispellable=False,
                    resist_delta=actor.effect_resist * .30))
            pull = row.get("pull_if_shortened" if shortened else "pull_if_none", 0.)
            if pull:
                self.battle.advance_gauge(key, pull)
        elif kind == "dispel_buff":
            choices = self.board.dispellable_buffs(key)
            for name in self.battle._rng.sample(choices,min(len(choices),row["count"])):
                self.board.dispel(key,name)

