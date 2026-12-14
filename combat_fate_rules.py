"""Life replacement, corpse transformations and their turn clocks. See individual kit sources."""
from collections import Counter
from dataclasses import dataclass, replace

from combat_effects import Status
from combat_kits import TimedValue


@dataclass
class Destruction:
    bearer: str
    rank: int = 0
    saves: int = 3
    used_this_turn: bool = False


class FateRules:
    def __init__(self, battle):
        self.b = battle
        self.f = battle._field
        self.field_skills = battle._turns.by_name
        self.destroy = {}
        self.one_hp_awards = {}
        self.wither = {}
        self.sword_blades = Counter()
        self.saved_body = {}
        self.shell_broken = set()
        self.sealed_attack = {}
        self.borrowed = {}
        self.harvest = Counter()
        self.f.fate_attack = Counter()
        self.corrupted = {}
        self.swords = {}
        self.sacrificed = set()
        self.recast = Counter()
        self.pursued = set()
        self.intent = {}
        self.ride_resist = self.f.ride_resist = set()
        self.has_pursuit = bool(self.field_skills.get('天下布武'))
        self.soul_dew = Counter()
        self.fate_stance = set()

    def opening(self):
        self.ride_resist.update(k for k in self.field_skills.get('铭海之主',{}) if self.b.stance_of(k)=='驭魂')
        for side in self.b._orbs:
            for owner, skill in self.b._turns.holders('神赐之吻',side):
                allies = [u for u in self.f.units.values() if u.side==side and u.key!=owner and u.unit_kind=='shikigami']
                if allies and skill.max_level:
                    self.kiss(owner,max(allies,key=lambda u:u.attack).key)
                break
            for key, skill in self.b._turns.holders('神堕之力',side):
                if skill.max_level:
                    self.enter_shell(key,skill)
                    self.recast[key] = 0
                break

    def kiss(self, owner, key):
        for other,mark in tuple(self.destroy.items()):
            if other!=owner and self.f.units[other].side==self.f.units[owner].side:
                self.f.states[mark.bearer].pop('毁灭',None)
                del self.destroy[other]
        old = self.destroy.get(owner)
        if old and old.bearer==key:
            self.f.shift_life(key, -min(max(0., self.f.hp[key] - 1.), self.f.max_hp[key]*.5))
            old.saves = 3
        else:
            if old:
                self.f.states[old.bearer].pop('毁灭',None)
            self.destroy[owner] = Destruction(key)
            self.f.put_status(key,Status('毁灭','buff',1,mark=True,dispellable=False,until_action=True),1.)
        self.award_at_one(key)

    def award_at_one(self, key):
        if self.f.hp[key]!=1 or self.f.units[key].unit_kind=='summon':
            return
        for owner,skill in self.b._turns.holders('神赐之吻',self.f.units[key].side):
            awarded=self.one_hp_awards.setdefault(owner,set())
            if skill.max_level and key not in awarded and len(awarded)<3:
                awarded.add(key)
                self.f.put_status(key,Status('毁灭·加护','buff',2),1.)
            break

    def ignore_defense(self, key):
        for owner,mark in self.destroy.items():
            if key in (mark.bearer,owner) and '毁灭' in self.f.states[mark.bearer] and self.f.living(owner):
                skill=self.field_skills['神赐之吻'][owner]
                return 100+40*mark.rank if skill.max_level else 100
        return 0.

    def enter_shell(self, key, skill):
        if key not in self.saved_body:
            self.saved_body[key] = self.f.body_life(key)
        self.shell_broken.discard(key)
        shell_hp = self.f.units[key].attack * (3.8 if skill.max_level else 2.)
        self.f.set_body_life(key, shell_hp, shell_hp)
        self.f.debuff_immune.add(key)
        self.b._kit.stances[(key,)]=TimedValue('蛇神姿态',None)
        if self.sword_blades[key] < 5 and not self.sealed_attack.get(key):
            stock = {k:u.attack*.06 for k,u in self.f.units.items() if k!=key and u.side==self.f.units[key].side
                     and u.unit_kind=='shikigami' and self.f.living(k) and k not in self.f.tombs}
            self.sealed_attack[key] = stock
            ledger=self.borrowed.setdefault(key,Counter())
            for ally, amount in stock.items():
                ledger[ally] += amount
                self.f.fate_attack[ally] -= amount

    def leave_shell(self, key, *, defeated=False):
        if key not in self.saved_body:
            return
        self.f.set_body_life(key, *self.saved_body.pop(key))
        self.b._kit.stances.pop((key,),None)
        self.f.debuff_immune.discard(key)
        self.shell_broken.discard(key)
        if defeated and self.field_skills['神堕之力'][key].max_level:
            self.f.put_status(key,Status('蛇神·加速','buff',1,speed_delta=100),1.)

    def judgement(self, actor, skill):
        key=actor.key
        rank = int(5*self.f.hp[key]/self.f.max_hp[key]+1e-9)
        if skill.max_level:
            room = max(0., actor.attack-self.harvest[key])
            added = min(sum(self.sealed_attack.pop(key,{}).values()),room)
            self.harvest[key] += added
            self.f.fate_attack[key] += added
        self.leave_shell(key)
        self.sword_blades[key]=min(5,self.sword_blades[key]+1)
        if skill.max_level:
            self.f.restore(key,self.f.max_hp[key]*rank*.12)
            self.b.advance_gauge(key,rank*.08)
        return 1.88 + (rank*.25 if skill.max_level else 0.)

    def sword(self, owner, victim, position):
        from combat_declarations import DeclaredSkill
        action=DeclaredSkill('堕落之剑·献祭',1,'active','self',0,(dict(type='sword_tick'),),(),
                             'https://yys.huijiwiki.com/wiki/神堕八岐大蛇')
        tag=f'@堕落之剑/{owner}/{victim}'
        panel=self.f.units[victim]
        self.b.add_summoned_unit(replace(panel,key=tag,species='堕落之剑',unit_kind='summon',
                                 hp=self.f.units[owner].attack*3.1,skills=(action,),shield=0.,soul=None),
                                 mobile=True,position=position)
        self.swords[tag]=owner

    def usurp(self, key):
        owner=self.f.units[key]
        self.sword_blades[key]=6
        self.b._kit.stances[(key,)]=TimedValue('终焉审判',None)
        self.f.debuff_immune.add(key)
        self.sword(key,key,self.b.gauge_of(key))
        candidates=[u for u in self.f.units.values() if u.side==owner.side and u.key!=key
                    and u.key in self.b._original_keys and self.f.living(u.key)]
        for ally in candidates:
            pos=self.b.gauge_of(ally.key)
            self.sacrificed.add(ally.key)
            self.corrupted.pop(ally.key,None)
            self.f.shift_life(ally.key, -self.f.hp[ally.key])
            self.b._gauges.pop(ally.key,None)
            self.b._souls.death(ally.key)
            if ally.unit_kind=='shikigami':
                self.f.fate_attack[key]+=ally.attack*.06
                self.sword(key,ally.key,pos)
        if self.b.terminal_score(owner.side) is None:
            self.b.grant_turn(key)

    def rescue(self, key):
        if key in self.saved_body:
            self.shell_broken.add(key)
            self.f.hp[key]=1.
            return 1.
        for owner,mark in self.destroy.items():
            if (mark.bearer==key and mark.saves and not mark.used_this_turn and
                    self.f.living(owner) and '毁灭' in self.f.states[key]):
                mark.used_this_turn=True
                mark.saves-=1
                self.f.hp[key]=1.
                self.award_at_one(key)
                return 1.
        return 0.

    def update_return(self, key):
        if self.b.stance_of(key)!='驭魂':
            return
        fallen=sum(self.f.hp[k]<=0 and k not in self.f.apparitions for k in self.b._original_keys)
        if fallen>=3:
            self.f.states[key].clear()
            self.b._kit.stances[(key,)]=TimedValue('归骸',None)
            self.f.debuff_immune.add(key)
            self.fate_stance.add(key)
            self.ride_resist.discard(key)

    def death(self, key, position):
        for owner,skill in self.b._turns.holders('无畏'):
            if self.f.units[owner].side != self.f.units[key].side and owner in self.b._gauges:
                self.b.advance_gauge(owner,.3)
        if self.f.units[key].unit_kind=='summon':
            self.swords.pop(key,None)
            return
        for owner,skill in self.b._turns.holders('铭海之主'):
            if skill.max_level and self.b.stance_of(owner)=='驭魂':
                self.f.restore(owner,self.f.max_hp[owner]*.3)
            self.update_return(owner)
        master=self.corrupted.pop(key,None)
        if master and self.f.living(master) and master in self.b._gauges:
            self.b.advance_gauge(master,.4)
            self.sword_blades[master]=min(5,self.sword_blades[master]+1)
            self.sacrificed.add(key)
            self.sword(master,key,position)
        self.ride_resist.discard(key)
        self.sealed_attack.pop(key,None)
        for ally, amount in self.borrowed.pop(key,{}).items():
            self.f.fate_attack[ally] += amount

    def debuff(self,target):
        for owner,skill in self.b._turns.holders('无畏'):
            if self.f.units[owner].side != self.f.units[target].side:
                stacks=self.intent.setdefault(owner,[])
                stacks.append(3)
                del stacks[:max(0,len(stacks)-(24 if skill.max_level else 12))]

    def offense(self, key, target):
        factor = 1 + .01*len(self.intent.get(key,()))
        if '沉沦' in self.f.states[target] and self.b._open and self.b._open.key==key:
            if any(key in (owner,m.bearer) and '毁灭' in self.f.states[m.bearer]
                   for owner,m in self.destroy.items()) or key in self.field_skills.get('灭世之舞',{}):
                factor *= 1.10 if self.field_skills.get('灭世之舞',{}).get(self.wither.get(target)) and self.field_skills['灭世之舞'][self.wither[target]].max_level else 1.05
        return factor

    def before(self,key):
        self.pursued.discard(key)
        if key in self.intent:
            self.intent[key] = [n-1 for n in self.intent[key] if n>1]
        for mark in self.destroy.values():
            if mark.bearer==key and '毁灭' in self.f.states[key]:
                mark.rank=min(5,mark.rank+1)
                mark.used_this_turn=False
                self.f.states[key]['毁灭'].effect=replace(self.f.states[key]['毁灭'].effect, defense_delta=-100*mark.rank)
        if key in self.corrupted:
            self.f.shift_life(key, -self.f.hp[key] * .24)
            for n,st in list(self.f.states[key].items()):
                if st.effect.wake_on_hit:self.f.states[key].pop(n,None)
        self.f.states[key].pop('麓压',None)
        self.update_return(key)

    def after(self,key):
        for owner in tuple(self.shell_broken):
            self.leave_shell(owner,defeated=True)
        source=self.wither.get(key)
        if source and '凋零' in self.f.states[key] and self.f.living(source) and self.f.living(key):
            self.b._declared_hits(self.f.units[source],self.field_skills['灭世之舞'][source],
                                  dict(type='damage',multipliers=[1.2],indirect=True),(key,),key)
        if '麓蚀' in self.f.states[key] and self.f.living(key):
            self.f.states[key].pop('麓蚀')
            self.f.put_status(key,Status('麓压','control',1,blocks_action=True,mark=True,dispellable=False,
                              until_action=True),1.)

    def speed(self, key):
        factor = 1.4 if key in self.corrupted else 1.
        if key in self.intent and self.field_skills['无畏'][key].max_level:
            factor *= 1 + .02*len(self.intent[key])
        if '毁灭·加护' in self.f.states[key]:
            factor *= 1.5
        if '麓压' in self.f.states[key]:
            factor *= .7
        return factor

    def taken(self,key,area):
        if key in self.shell_broken:
            return 0.
        if key in self.saved_body and area and self.field_skills['神堕之力'][key].max_level:
            return .7
        if self.sword_blades.get(key)==6:
            return max(0.,1-.2*sum(owner==key for owner in self.swords.values()))
        if key in self.fate_stance:
            return .5
        if not area and self.b.stance_of(key)=='驭魂' and self.field_skills['铭海之主'][key].max_level:
            return .5
        return 1.

    def wither_effect(self, skill, target):
        if skill.name == '湮灭' and not skill.max_level:
            return
        turns = 2 if skill.name=='灭世之舞' and skill.max_level else 1
        chance = .8 if skill.max_level and self.f.units[target].unit_kind=='monster' and skill.name=='灭世之舞' else .25
        return Status('凋零','debuff',turns,defense_delta=-100, mark=True), chance

    def withering(self, actor, skill, target):
        spec = self.wither_effect(skill, target)
        if not spec:
            return
        effect, chance = spec
        if self.b.apply_status(actor.key,target,effect,base_chance=chance)=='applied':
            self.wither[target]=actor.key
            dance=self.field_skills.get('灭世之舞',{}).get(actor.key)
            if dance and dance.max_level:
                self.b.apply_status(actor.key,target,Status('沉沦','control',1,blocks_action=True,dispellable=False))
    
    def after_cast(self, actor, skill, selected, hits):
        key=actor.key
        if key in self.field_skills.get('神堕之力',{}):
            self.recast[key] = self.recast[key]+1 if skill.name=='神堕之力' else 0
        if skill.name=='铭海之主':
            self.ride_resist.add(key)
            self.update_return(key)
        if skill.name=='审判仪式' and selected and self.f.living(selected):
            self.corrupted[selected]=key
        if getattr(skill,'kind',None)=='active':
            for owner,_ in self.b._turns.holders('铭海之主',actor.side):
                if key!=owner and self.b.stance_of(owner)=='驭魂':
                    self.soul_dew[owner]=min(4,self.soul_dew[owner]+1)
        if skill.name=='麓影·蚀' or skill.name=='断末无铭' and self.b.stance_of(key)=='驭魂':
            for target in dict.fromkeys(h.target for h in hits if h.redirected_from is None):
                if self.f.living(target):
                    self.b.apply_status(key,target,Status('麓蚀','debuff',1,attack_factor=.85,healing_received=.7))
        if skill.name=='断末无铭':
            self.soul_dew[key]=0
        if key in self.fate_stance:
            self.f.heal(key,.12*sum(h.damage for h in hits))
        if skill.name=='灭世之舞' and selected and self.f.living(selected) and selected in self.b._gauges:
            self.f.put_status(selected,Status('恍惚','control',1,blocks_action=True,mark=True,dispellable=False),1.)
            self.b.grant_turn(selected)

    def pursue(self, key, before):
        if self.f.units[key].unit_kind=='monster' or not self.f.living(key) or key in self.f.tombs:
            return
        if not (self.f.hp[key] < .30*self.f.max_hp[key] and self.f.hp[key] < before):
            return
        for owner,skill in self.b._turns.holders('天下布武'):
            if not skill.max_level or owner in self.pursued or self.f.units[owner].side==self.f.units[key].side:
                continue
            if self.f.blocked(owner) or self.b._turns.outside:
                continue
            self.pursued.add(owner)
            self.b._turns.outside+=1
            try:
                hits,_,_=self.b._kit.resolve(self.f.units[owner],skill,skill.effects,(key,),key,owner)
                self.b._kit.log.append(('after_hit',owner,'天下布武·追击',(key,),tuple(hits),()))
            finally:
                self.b._turns.outside-=1
