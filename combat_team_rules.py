"""Shared team fields, consumable protections and controlled turns for the CN duel roster."""
from collections import Counter
from fractions import Fraction
from math import ceil, floor
from dataclasses import replace

from combat_effects import Status


class TeamRules:
    def __init__(self,battle):
        self.b=battle
        self.f=battle._field
        self.abilities=battle._turns.by_name
        self.fox_guards={}
        self.lotus={}
        self.banquets=set()
        self.stance_used=set()
        self.burn_owner=None
        self.burn_damage=Counter()
        self.dream=Counter()
        self.ready_dream=self.f.ready_dream
        self.wish_spent=Counter()
        self.wish_discount=set()
        self.ghosts={}
        self.serial=0
        self.native={}
        self.held_gauges={}
        self.normal_life={}
        self.fusion = {}

        self.locks_used=set()
        self.boon={}
        self.f.wish_stats = self.boon
        self.f.lotus_damage = {}
        for k in self.abilities.get("龙韬豹略",{}):
            self.shelter(k)
        for k,skill in self.b._turns.holders("渡灵"):
            if skill.max_level:self.add_ward(k,k,1)
            from combat_declarations import DeclaredSkill
            guard=DeclaredSkill('合守',4,'active','self',0,(dict(type='fox_guard'),),(),
                                'https://yys.huijiwiki.com/wiki/葛叶')
            for ak,a in list(self.f.units.items()):
                if a.side==self.f.units[k].side and a.unit_kind!='summon' and k!=ak and not any(s.name=='合守' for s in a.skills):
                    self.b._units[ak]=replace(a,skills=(*a.skills,guard))
        for k,skill in self.b._turns.holders("织梦曲"):
            self.dream[k]=int(skill.max_level)
            self.ready_dream.add(k)

    def one(self,name,side):
        return next(self.b._turns.holders(name,side),None)

    def field_owner(self,name,side):
        return next((k for k,field in self.b._kit.fields if field==name and self.f.units[k].side==side
                    and self.f.living(k) and k not in self.f.tombs),None)

    def shelter(self,key):
        skill=self.abilities.get('龙韬豹略',{}).get(key)
        if skill and skill.max_level:
            self.f.put_status(key,Status("庇护","buff",1),1.)

    def add_ward(self,owner,key,layers):
        if not self.f.living(owner) or not self.f.living(key):return
        existing=[k for k,v in self.fox_guards.items() if v[0]==owner and k!=owner and k!=key
                  and "狐族庇佑" in self.f.states[k]]
        if key!=owner and len(existing)>=2:
            self.fox_guards.pop(existing[0],None)
            self.f.states[existing[0]].pop("狐族庇佑",None)
        old = self.fox_guards.get(key)
        count = min(3,layers+(old[1] if old and '狐族庇佑' in self.f.states[key] else 0))
        self.fox_guards[key]=(owner,count,self.f.units[owner].attack*2.25)
        self.f.put_status(key,Status("狐族庇佑","buff",1,mark=True,dispellable=False),1.)
        if key!=owner and self.abilities['渡灵'][owner].max_level:
            n=min(3,1+int(self.f.states[owner].get('渡灵·加速').effect.speed_delta/65)
                  if '渡灵·加速' in self.f.states[owner] else 1)
            self.f.put_status(owner,Status('渡灵·加速','buff',1,speed_delta=65*n),1.)

    def use_ward(self,key,damage=None):
        if key not in self.fox_guards or '狐族庇佑' not in self.f.states[key]:
            return 0.
        owner,n,cap=self.fox_guards[key]
        shielded=1. if damage is None else min(damage,cap)
        left=cap if damage is None else max(0.,cap-shielded)
        if n<=1 or left<=0:
            self.fox_guards.pop(key)
            self.f.states[key].pop('狐族庇佑',None)
        else:self.fox_guards[key]=(owner,n-1,left)
        return shielded

    def receive(self,target,attacker,basic,amount):
        if not amount:return 0.
        unit=self.f.units[target]
        if self.burn_owner==target:return 0.
        star=self.field_owner("命运星河",unit.side)
        if star:
            if basic:amount*=.80
            if star==target and self.abilities["星罗云布"][star].max_level:amount*=.60
        swallow=self.one("红莲",unit.side)
        if swallow and swallow[1].max_level:
            lost=self.f.red_lotus_loss(target)
            amount/=1+lost*(2 if swallow[0]==target else 1)
        if target in self.abilities.get("夺魂",{}) and self.has_ghost(target):amount*=.5
        return amount

    def outgoing(self,key):
        unit=self.f.units[key]
        n=1.
        star=self.field_owner('美梦赐予',unit.side)
        if star:n*=1+self.dream[star]*(.18 if self.abilities["织梦曲"][star].max_level else .12)
        sw=self.one("红莲",unit.side)
        if sw and sw[0]==key and sw[1].max_level:
            lost=self.f.red_lotus_loss(key)
            n*=(1+2*lost)/(1+lost)
        if key in self.abilities.get('夺魂',{}) and not self.has_ghost(key):n*=1.5
        if '心锁' in self.f.states[key]:
            owner = self.f.lock_casters.get(key)
            if owner in self.abilities.get('心界',{}) and self.abilities['心界'][owner].max_level:
                n *= .60
        return n

    def start(self,key):
        unit=self.f.units[key]
        self.burn_owner=None
        self.f.lotus_damage.clear()
        if key in self.lotus and '金莲' in self.f.states[key]:
            self.f.lotus_damage[key]=self.f.units[key].attack*.8
        if key in self.abilities.get('无垢莲华',{}):
            self.banquets.discard(key)
            if not self.f.blocked(key) and not self.f.flag(key,'seals_passive'):
                self.banquets.add(key)
        for owner in tuple(self.banquets):
            if self.f.units[owner].side!=unit.side and self.f.living(owner):
                allies=[k for k in self.b._gauges if self.f.units[k].side==self.f.units[owner].side
                        and k not in self.f.tombs]
                if allies:self.b.advance_gauge(max(allies,key=self.b.gauge_of),.3)
        dream=self.field_owner("美梦赐予",unit.side)
        if dream and self.abilities["美梦赐予"][dream].max_level and (dream==key or "入梦" in self.f.states[key]):
            self.add_orbs(unit.side,1)
        if key in self.abilities.get("愿满夜",{}) and (key,"愿满夜") in self.b._kit.fields:
            if self.abilities["愿满夜"][key].max_level:
                t=(key,"愿力")
                self.b._kit.reserves[t]=min(8,self.b._kit.reserves.get(t,0)+3)
        if self.b._kit.counters[(key,"星辰之力")]>=3 and self.b._rail.control(key):
            self.b._kit.counters[(key,"星辰之力")]-=3
            self.clear_controls(key)
        if self.fusion.get(key):self.add_orbs(unit.side,len(self.fusion[key]))

    def after_start_damage(self,key):
        actor=self.f.units[key]
        sw=self.one("天火怒焱",actor.side)
        if sw and self.b.stance_of(sw[0])=="鬼王姿态" and self.f.living(key) and key not in self.f.apparitions:
            # Round down the periodic cost before deducting current HP.
            loss=floor(self.f.hp[key]*.24)
            self.burn_owner=key
            if not loss:
                return
            self.f.shift_life(key, -loss)
            self.b._guardians.loss(key,loss)
            if sw[1].max_level and self.f.hp[key] < .3*self.f.max_hp[key]:
                self.clear_controls(key)
            else:
                for name,s in tuple(self.f.states[key].items()):
                    if s.effect.wake_on_hit:del self.f.states[key][name]

    def add_orbs(self,side,amount):
        pool=self.b._orbs[side]
        pool.balance=min(pool.cap,pool.balance+amount)

    def clear_controls(self,key):
        had=self.b._rail.control(key)
        removed = [name for name,s in self.f.states[key].items() if s.effect.kind=='control']
        for name in removed:
            del self.f.states[key][name]
        self.thaw(key, removed)
        self.b._rail.removed_control(key,had)

    def team_speed(self,key):
        side=self.f.units[key].side
        if not any(self.f.units[o].side==side and self.f.living(o) for o in self.banquets):
            return 1
        count=sum(1 for k in self.b._original_keys if self.f.living(k) and self.f.units[k].side!=side
                  and k not in self.f.tombs and k not in self.f.untargetable)
        return Fraction(100-3*count,100)

    def wish_use(self,owner,n):
        if n<=0:return
        self.wish_spent[owner]+=n
        skill=self.abilities.get('寂光映月',{}).get(owner)
        if skill and skill.max_level:
            layers=self.f.shields[owner]
            for _ in range(min(n,8)):
                old=[x for x in layers if x.name=='愿力·护盾']
                if len(old)>=8:layers.remove(old[0])
                self.f.add_shield(owner,self.f.max_hp[owner]*.12,turns=2,name='愿力·护盾')

    def before_cast(self,actor,skill):
        owner=self.field_owner('愿满夜',actor.side)
        if owner and owner!=actor.key and actor.unit_kind=='shikigami':
            host=self.f.units[owner]
            self.boon[actor.key]=(min(200.,host.defense*.30), min(1.20,host.crit_damage*.30))
            self.f.put_status(actor.key,Status('愿佑','buff',1,mark=True,dispellable=False),1.)

    def after_cast(self,actor,skill,selected,hits):
        key=actor.key
        if key in self.abilities.get("天火怒焱",{}) and self.b.stance_of(key)=="鬼王姿态":
            self.burn_damage[key]+=sum(h.hp_loss for h in hits)
        if skill.name in {"封阳刀法","望月星河"}:
            self.shelter(key)
            if key not in self.stance_used and self.abilities.get('龙韬豹略',{}).get(key) and self.abilities['龙韬豹略'][key].max_level:
                self.stance_used.add(key)
                self.b.advance_gauge(key,1.)
        if skill.name in {'陨星','星流霆击'} and skill.max_level:
            field=self.b._kit.fields.get((key,'命运星河'))
            if field and field.uses is not None:field.uses=min(6,field.uses+(1 if skill.name=='陨星' else 3))
        if skill.name=='美梦赐予':
            self.dream[key]=min(5,self.dream[key]+1)
            if skill.max_level and selected:
                self.ready_dream.difference_update(k for k in tuple(self.ready_dream)
                    if self.f.units[k].side==actor.side and k!=key)
                self.ready_dream.add(selected)
        if skill.name=='渡灵' and selected:
            self.add_ward(key,selected,3 if skill.max_level else 2)
            if skill.max_level:self.add_ward(key,key,1)
        if key in self.abilities.get('渡灵',{}) and getattr(skill,'kind',None)=='active' and skill.name!='归源术':
            self.b._kit.counters[(key,'九尾之力')]=min(3,self.b._kit.counters[(key,'九尾之力')]+1)
        if skill.name=='无垢莲华' and selected and '金莲' in self.f.states[selected]:
            self.lotus={k:v for k,v in self.lotus.items() if v!=key}
            self.lotus[selected]=key
        if self.b._basic(skill) and key in self.lotus and '金莲' in self.f.states[key]:
            master=self.lotus[key]
            if self.abilities["无垢莲华"][master].max_level:self.add_orbs(self.f.units[master].side,1)
        if skill.name=='寂光映月':
            self.wish_discount.add(key)
            for ally in self.f.targets(actor,'all_allies',None):
                if ally!=key and '愿佑' in self.f.states[ally]:
                    enemies=self.f.targets(actor,'all_enemies',None)
                    if enemies:self.b._turns.extra_basic(ally,self.b._rng.choice(enemies))
        if skill.name=='愿满夜':self.wish_discount.discard(key)
        if skill.name=='鬼火·牺牲':
            self.f.shift_life(key, -self.f.hp[key])
            self.b._gauges.pop(key,None)
            self.ghosts.pop(key,None)
        if key in self.fox_guards and skill.name not in {'合守','渡灵'}:
            self.fox_guards.pop(key,None)
            self.f.states[key].pop('狐族庇佑',None)

    def thaw(self, key, removed):
        count = sum('冰冻' in name for name in removed)
        if not count:
            return
        side = self.f.units[key].side
        for owner, skill in self.b._turns.holders('望月星河'):
            if not skill.max_level or self.f.units[owner].side == side:
                continue
            active = self.f.states[owner].get('雪影·提速')
            speed = min(80, 40*count + (active.effect.speed_delta if active else 0))
            self.f.put_status(owner, Status('雪影·提速','buff',1,speed_delta=speed),1.)

    def check_lotus(self):
        for marked,owner in tuple(self.lotus.items()):
            if '金莲' in self.f.states[marked] and self.f.living(marked):continue
            del self.lotus[marked]
            skill=self.abilities.get('刹那莲华绽放',{}).get(owner)
            if not skill or not skill.max_level or not self.f.living(owner) or owner in self.f.tombs:continue
            self.clear_controls(owner)
            actor=self.f.units[owner]
            enemies=self.f.targets(actor,'all_enemies',None)
            if enemies:
                row=dict(type='damage',multipliers=[1.59*.60],ignore_target_souls=True,ignore_passive=True)
                hits=self.b._declared_hits(actor,skill,row,enemies,None)
                self.b._kit.log.append(('after_mark',owner,'金莲·绽放',enemies,hits,()))
            for k in self.b._kit.recipients(actor,'self_and_lowest_shikigami',(),None,owner):
                self.f.heal(k,self.f.effective_attack(actor)*.60)

    def rescue(self,key):
        if self.fusion.get(key):
            self.unmerge_all(key)
            return self.f.hp[key]
        for marked,owner in tuple(self.lotus.items()):
            if owner==key and '金莲' in self.f.states[marked]:
                del self.f.states[marked]['金莲']
                self.f.hp[key]=self.f.max_hp[key]*.05
                return self.f.hp[key]
        return 0.

    def before_control(self,key):
        if self.use_ward(key):return True
        if self.fusion.get(key) and self.f.hp[key] > self.f.max_hp[key]*.5:
            return True
        for marked,owner in self.lotus.items():
            if owner==key and (lotus:=self.f.states[marked].get('金莲')):
                lotus.turns-=1
                if lotus.turns<=0:del self.f.states[marked]['金莲']
                return True
        return False

    def crossed_hp(self,key,before):
        flower=self.abilities.get('赤团华',{}).get(key)
        if not flower or not self.f.living(key) or self.f.flag(key,'seals_passive'):return
        new=self.f.hp[key]/self.f.max_hp[key]
        lost=sum(new<=threshold<before/self.f.max_hp[key] for threshold in (.25,.50,.75))
        if lost:
            token=(key,'花海')
            self.b._kit.counters[token]=min(6,self.b._kit.counters[token]+lost)
            layers=self.f.shields[key]
            layers[:]=[s for s in layers if s.name!='血之花海']
            self.f.add_shield(key,(self.f.max_hp[key]-self.f.hp[key])*(.28 if flower.max_level else .2),
                              turns=2,dispellable=False,name='血之花海')

    def end(self,key,old_stance):
        if key not in self.abilities.get('织梦曲', {}):
            self.ready_dream.discard(key)
        if old_stance=="鬼王姿态" and self.b.stance_of(key)!=old_stance:
            damage=self.burn_damage.pop(key,0.)
            if self.abilities['天火怒焱'][key].max_level:
                for k in self.f.targets(self.f.units[key],'all_allies',None):
                    self.f.restore(k,ceil(damage*.2))
        if key in self.abilities.get('无垢莲华',{}) and key not in self.banquets and self.f.living(key):
            if self.abilities['无垢莲华'][key].max_level and key in self.b._gauges:self.b.advance_gauge(key,.5)
        self.f.lotus_damage.clear()
        self.check_lotus()

    def lethal_lock(self, victim, killer):
        if self.f.units[victim].unit_kind in ('summon','monster') or not killer or self.f.units[killer].unit_kind in {'summon','monster'} or self.f.units[killer].species=='刻世命':
            return
        for owner,skill in self.b._turns.holders('心界'):
            if (not skill.max_level or self.f.units[owner].side != self.f.units[victim].side
                    or self.f.units[owner].side==self.f.units[killer].side or owner in self.locks_used
                    or any('心锁' in states and self.f.lock_casters.get(k)==owner for k,states in self.f.states.items())):
                continue
            self.locks_used.add(owner)
            allies=[k for k in self.b._original_keys if k!=killer and self.f.living(k)
                    and self.f.units[k].side==self.f.units[killer].side and k not in self.f.tombs]
            if allies:
                row=skill.effects[0]
                self.b._kit.apply(self.f.units[owner],skill,row,killer,killer)

    def corpse_occupied(self, key):
        return any(body == key and self.f.living(ghost) for ghost, (_, body) in self.ghosts.items())

    def has_ghost(self,key):
        return any(v[0]==key and self.f.living(k) for k,v in self.ghosts.items())

    def death(self,key,position):
        self.unmerge_all(key)
        if key in self.ghosts:
            self.ghosts.pop(key)
            return
        body=self.f.units[key]
        if body.unit_kind=='summon' or self.b._classic and self.b._classic.occupied(key):return
        for owner, _ in self.b._turns.holders('夺魂'):
            unit=self.f.units[owner]
            if unit.side==body.side:continue
            from combat_declarations import DeclaredSkill
            self.serial+=1
            tag=f'@小鬼/{owner}/{self.serial}'
            ability=DeclaredSkill('鬼火·牺牲',1,'active','all_enemies',0,
                    (dict(type='damage',multipliers=[1.],ignore_target_souls=True,ignore_passive=True),),(),
                    'https://yys.huijiwiki.com/wiki/阎魔')
            ghost=replace(unit,key=tag,species='白色小鬼',unit_kind='summon',hp=self.f.max_hp[owner]*.10,
                    attack=unit.attack*.50,soul=None,skills=(ability,),shield=0.)
            self.b.add_summoned_unit(ghost,mobile=True,position=position)
            self.ghosts[tag]=(owner,key)
            break

    def unmerge_all(self,key):
        for ally in tuple(self.fusion.get(key,())):self.release(key,ally,fallen=True)

    def release(self,owner,key,*,fallen=False):
        self.fusion[owner].remove(key)
        self.f.untargetable.discard(key)
        self.b._gauges[key]=self.held_gauges.pop(key)
        if fallen:
            # A forced return is a fixed 10% bar. Charge reductions to the same
            # ledger as other direct HP losses, including the held unit's black HP.
            remaining = self.f.max_hp[key] * .10
            if self.f.hp[key] > remaining:
                self.f.shift_life(key, remaining - self.f.hp[key])
            else:
                self.f.set_body_life(key, self.f.max_hp[key], remaining, self.f.black_amount(key))
        self.scale_fox(owner)

    def scale_fox(self,owner):
        u=self.native[owner]
        count=len(self.fusion[owner])
        ratio=self.f.hp[owner]/self.f.max_hp[owner]
        self.b._units[owner]=replace(u,attack=u.attack*(1+.20*count),defense=u.defense*(1+.20*count),
                                    crit_damage=u.crit_damage+.10*count)
        if count:
            maximum = u.attack * 2.25 * (1 + .20 * count)
            black_ratio = self.f.black_amount(owner) / self.f.max_hp[owner]
            self.f.set_body_life(owner, maximum, maximum * ratio, maximum * black_ratio)
        else:
            self.f.set_body_life(owner, *self.normal_life.pop(owner))

    def can_merge(self,owner,key):
        group=self.fusion.get(owner,())
        return (key in group or key in self.b._gauges and key!=owner and self.f.units[key].unit_kind=='shikigami'
                and self.f.units[key].side==self.f.units[owner].side and key not in self.f.tombs
                and len(group)<self.b._kit.counters[(owner,'九尾之力')])

    def merge(self,owner,key):
        group=self.fusion.setdefault(owner,[])
        if key in group:
            self.release(owner,key)
            return
        if not group:
            self.native[owner]=self.f.units[owner]
            self.normal_life[owner] = self.f.body_life(owner)
            self.f.states[owner].clear()
            maximum = self.f.max_hp[owner]
            self.f.set_body_life(owner, maximum, maximum)
        self.held_gauges[key]=self.b._gauges.pop(key)
        self.f.untargetable.add(key)
        self.clear_controls(key)
        for n,s in list(self.f.states[key].items()):
            if s.effect.negative:self.f.states[key].pop(n,None)
        group.append(key)
        self.scale_fox(owner)
        self.b.grant_turn(owner)
