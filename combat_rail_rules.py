"""Species-specific conditions using the shared gauge, status, and damage primitives."""
from collections import Counter
from combat_effects import Status


class RailRules:
    def __init__(self, battle):
        self.b = battle
        self.f = battle._field
        self.deer = Counter()
        self.spent = set()
        self.spirits = {}
        self.hearts = {}
        self.f.forest_hearts = self.hearts
        self.spirit_uses = Counter()
        self.stolen = {}
        self.f.forest_attack = Counter()
        self.shadow = {}                  # owner -> (marked enemy, unlock counter)
        self.ever_sword = set()
        self.sword_rescue = set()
        self.blocks = Counter()
        self.danger = {}
        self.shadow_reacting = False
        self.wind_low = set()
        self.tears = {}

    def skill(self, key, name):
        return self.b._life.ability(key,name)

    def control(self, key):
        return any(v.effect.kind=="control" for v in self.f.states[key].values())

    def wind(self, key):
        skill = self.skill(key,"烈")
        if not self.f.living(key) or not skill or key not in self.b._gauges:
            return
        ally_control = any(u.side==self.f.units[key].side and k!=key and self.f.living(k) and self.control(k)
                           for k,u in self.f.units.items())
        self.f.put_status(key,Status("困兽","buff",1,dispellable=False,mark=True,
                                    taken_factor=.60 if skill.max_level else .75),1.)
        self.f.restore(key,self.f.units[key].attack*1.75)
        self.b.advance_gauge(key,.60 if skill.max_level and ally_control else .35)

    def removed_control(self, key, had_control):
        if had_control and not self.control(key) and not self.f.blocked(key):
            self.wind(key)

    def after_hit(self, target):
        if self.f.units[target].unit_kind != "shikigami" or not self.f.living(target):
            return
        if self.f.hp[target] >= self.f.max_hp[target]*.35:
            return
        for key,skill in self.b._turns.holders("斩"):
            if (not skill.max_level or key in self.wind_low or self.f.units[key].side==self.f.units[target].side):
                continue
            self.wind_low.add(key)
            for name,state in tuple(self.f.states[key].items()):
                if state.effect.kind=="control":
                    del self.f.states[key][name]
            self.wind(key)

    def heart(self, key):
        current = self.hearts.setdefault(key,[])
        if len(current) < 3:
            current.append(2)

    def resist_status(self, source, target, state):
        sp = self.skill(target,"寻鹿迹")
        if state.negative and sp and sp.max_level and self.b._rng.random()<.30:
            self.heart(target)
            return True
        if state.kind=="control" and target in self.ever_sword and self.sword_state(target):
            return True
        return False

    def reflected(self, target, state):
        ssr = self.skill(target,"生生不息")
        if not self.f.living(target) or state.kind!="control" or not ssr or self.b._rng.random() >= (.20 if ssr.max_level else .10):
            return
        targets = self.f.targets(self.f.units[target],"all_enemies",None)
        if targets:
            other = self.b._rng.choice(targets)
            chance = self.f.application_chance(target,other,state,None)
            self.f.put_status(other,state,chance)
            self.f.states[target].pop(state.name,None)

    def sword_state(self, owner):
        return "心剑" in self.f.states[owner]

    def lock(self, owner, target):
        if not self.f.living(target):
            return
        self.unlock(owner)
        self.ever_sword.add(owner)
        self.shadow[owner] = (target,0)
        self.f.put_status(target,Status("影切","debuff",1,mark=True,dispellable=False,
                                       gauge_locked=True,until_action=True),1.)
        self.f.put_status(owner,Status("心剑","buff",1,mark=True,dispellable=False,until_action=True),1.)
        self.b.advance_gauge(owner,.4)

    def unlock(self, owner):
        old=self.shadow.pop(owner,None)
        if old and not any(mark==old[0] for mark,_ in self.shadow.values()):
            self.f.states[old[0]].pop("影切",None)

    def save_sword(self, key, source):
        skill=self.skill(key,"真剑·韧心")
        if not skill or not skill.max_level or key in self.sword_rescue or not source:
            return 0.
        self.sword_rescue.add(key)
        self.f.hp[key]=self.f.max_hp[key]*.5
        self.lock(key,source)
        self.f.put_status(key,Status("真剑·暴抗","buff",1,dispellable=False),1.)
        self.b.advance_gauge(key,.30)
        return self.f.hp[key]

    def prevent_basic(self, owner, source):
        skill=self.skill(owner,"真剑·韧心")
        if not skill or self.f.blocked(owner):
            return False
        if self.b._rng.random() >= (.80 if skill.max_level else .60):
            return False
        if skill.max_level:
            self.blocks[owner]=min(5,self.blocks[owner]+1)
        self.b.apply_status(owner,source,Status("沉默","control",1,silences=True))
        self.b.advance_gauge(owner,.10)
        return True

    def before(self, key):
        self.wind_low.discard(key)
        if key in self.ever_sword and key not in self.shadow:
            self.f.states[key].pop("心剑",None)
        if self.skill(key,"寻鹿迹"):
            hearts=self.hearts.setdefault(key,[])
            hearts[:]=[n-1 for n in hearts if n>1]
            for target,owner in tuple(self.spirits.items()):
                if owner==key:
                    active = self.f.states[target].pop("森之灵", None)
                    del self.spirits[target]
                    if active:
                        self.heart(key)
            if self.skill(key,"寻鹿迹").max_level:
                self.f.restore(key,self.f.max_hp[key]*.13*len(hearts))

    def after(self, key):
        for owner, entries in self.stolen.items():
            taken = [entry for entry in entries if entry[0] == key][:2]
            for target, amount in taken:
                self.f.forest_attack[owner] -= amount
                self.f.forest_attack[target] += amount
                entries.remove((target, amount))
        if self.f.living(key) and self.skill(key,"生生不息") and key not in self.spent:
            self.deer[key]=min(3,self.deer[key]+1)
        self.spent.discard(key)
        if key in self.shadow:
            target,count=self.shadow[key]
            if count+3>=5 or not self.f.living(target):
                self.unlock(key)
            else:
                self.shadow[key]=(target,count+3)
        for k,skill in self.b._turns.holders("真剑·韧心"):
            if self.f.units[k].side != self.f.units[key].side and k not in self.ever_sword:
                self.b.advance_gauge(k,.10)
        if self.f.units[key].unit_kind!="summon":
            for k,skill in self.b._turns.holders("寻鹿迹"):
                if (skill.max_level and self.f.units[k].side!=self.f.units[key].side
                        and not any(owner==k and "森之灵" in self.f.states[t] for t,owner in self.spirits.items())):
                    self.b.advance_gauge(k,.1)
        source=self.tears.get(key)
        if source and self.f.living(source) and self.f.living(key) and "撕裂" in self.f.states[key]:
            attack=self.f.effective_attack(self.f.units[source])
            raw=min(attack*3.2,(self.f.max_hp[key]-self.f.hp[key])*.5+attack)
            if attack:
                skill=self.b._turns.by_name["风"][source]
                hits=self.b._declared_hits(self.f.units[source],skill,dict(type="damage",multipliers=[raw/attack],
                                          indirect=True),(key,),key)
                self.b._kit.log.append(("post_turn",source,"撕裂",(key,),hits,()))

    def mark_sp(self, owner, target):
        if self.skill(owner,"寻鹿迹") and self.f.living(target):
            self.spirits[target]=owner
            self.spirit_uses[target]=0
            self.f.put_status(target,Status("森之灵","debuff",1,dispellable=False,mark=True),1.)

    def before_attack(self, actor, skill):
        owner=self.spirits.get(actor.key)
        if not self.f.living(actor.key) or owner is None or "森之灵" not in self.f.states[actor.key] or not self.f.living(owner):
            return
        spirit = self.skill(owner, "寻鹿迹")
        if not spirit or self.spirit_uses[actor.key] >= 3:
            return
        self.spirit_uses[actor.key] += 1
        entries = self.stolen.setdefault(owner, [])
        if len(entries) < 3:
            remaining = max(0., self.f.units[owner].attack * 2.8 - sum(v for _, v in entries))
            amount = min(remaining, actor.attack * .20)
            entries.append((actor.key, amount))
            self.f.forest_attack[owner] += amount
            self.f.forest_attack[actor.key] -= amount
        self.b.delay_gauge(actor.key,.15)
        if spirit.max_level:
            self.f.put_status(owner,Status("森之灵·加速","buff",1,speed_delta=60),1.)

    def charge(self, actor, skill, row, target):
        is_sp=skill.name=="森之契"
        count=len(self.hearts.get(actor.key,())) if is_sp else self.deer[actor.key]
        ratio=row["multipliers"][0]+(.25*count if is_sp and skill.max_level else 0.)
        extra=(min(2,count) if is_sp else max(0,count-1)) if skill.max_level else 0
        hits=[]
        repeats=Counter()
        victim=target
        for index in range(1+extra):
            enemies=self.f.targets(actor,"all_enemies",None)
            if not enemies or not self.f.living(actor.key):break
            if index:
                victim=self.b._rng.choice(enemies)
            factor=1. if is_sp else .6**repeats[victim]
            repeats[victim]+=1
            hits.extend(self.b._declared_hits(actor,skill,{**row,"multipliers":[ratio*factor]},(victim,),victim))
            if not self.f.living(victim) or victim not in self.b._gauges:continue
            if is_sp:self.mark_sp(actor.key,victim)
            if not (count if is_sp else self.deer[actor.key]) or self.f.flag(victim,"gauge_locked"):continue
            self.b.delay_gauge(victim,.4)
            if self.b.gauge_of(victim)>0:continue
            state=(Status("牵缠","control",1,dispellable=False,damage_factor=0)
                   if is_sp else Status("眩晕","control",1,blocks_action=True,dispellable=False))
            chance=None if is_sp and count==3 and skill.max_level else 1.
            if self.b.apply_status(actor.key,victim,state,base_chance=chance)=="applied" and not is_sp:
                self.deer[actor.key]-=1
                self.spent.add(actor.key)
        return tuple(hits)

    def after_cast(self, actor, skill, selected, hits):
        if self.b._basic(skill):
            for unit,target in list(self.shadow.items()):
                if any(h.target==unit and h.redirected_from is None for h in hits):
                    marked,cnt=target
                    if marked==actor.key or cnt+1>=5:self.unlock(unit)
                    else:self.shadow[unit]=(marked,cnt+1)
        if skill.name in {"风","斩"} and self.skill(actor.key,"烈"):
            for h in hits:
                if self.f.living(h.target):
                    self.tears[h.target]=actor.key
                    self.f.put_status(h.target,Status("撕裂","debuff",1,dispellable=False,
                                      mark=True,healing_received=.10),1.)
        if skill.name=="天剑·断恶斩" and selected and self.f.living(selected):
            self.mark_danger(actor,selected,skill.max_level)
            if skill.max_level and self.f.living(actor.key) and self.sword_state(actor.key):self.b.advance_gauge(actor.key,.4)
        if self.shadow_reacting:return
        for owner,(marked,count) in list(self.shadow.items()):
            source=self.b._turns.by_name.get("天剑·断恶斩",{}).get(owner)
            if marked==actor.key and source and source.max_level and self.f.living(owner) and self.f.living(marked):
                self.shadow_reacting=True
                try:
                    shot=self.b._declared_hits(self.f.units[owner],source,
                         dict(type="damage",multipliers=[source.effects[0]["multipliers"][0]*.70]),(marked,),marked)
                    self.mark_danger(self.f.units[owner],marked,True)
                    self.b._kit.log.append(("after_action",owner,"影切·断恶斩",(marked,),shot,()))
                finally:self.shadow_reacting=False

    def mark_danger(self, actor, target, maxed):
        if target in self.danger or not self.f.living(target):return
        for k,(owner,remaining) in tuple(self.danger.items()):
            if owner==actor.key:
                del self.danger[k]
                self.f.states[k].pop("危",None)
        self.danger[target]=(actor.key,3)
        self.f.put_status(target,Status("危","debuff",1,until_action=True,mark=True,dispellable=False,
                          healing_received=.25,speed_delta=-20,defense_factor=.8),1.)
