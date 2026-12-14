"""Control, orb economy and stance interactions from the registered public duel kits."""
from collections import Counter
from combat_classic_base import ClassicKit
from combat_effects import Status


class BoneSnake(ClassicKit):
    def opening(self):
        self.bound=None
        self.used=False
        self.corrosion=Counter()

    def allowed(self,name,target):
        return name!='蚀骨' or not self.used

    def active(self,name,target):
        if name=='蚀骨':
            self.used=True
            self.bound=target
            self.mark(target,'怨',99,kind='debuff',attack_factor=.7,dispellable=False)
            if self.maxed:self.pull(self.k,.30)
        if name=='降蛊之瞳':
            self.mark(target,'瞳蛊',2,kind='debuff')

    def flat_defense(self,key):
        return -self.corrosion[key]

    def hit(self,source,hit,single,indirect):
        if source==self.k and hit.damage and self.f.living(hit.target):
            amount=50 if self.maxed else 20
            self.corrosion[hit.target]=min(10*amount,self.corrosion[hit.target]+amount)
            self.mark(hit.target,'中毒',5,kind='debuff',speed_delta=-.1*self.f.units[hit.target].speed)

    def incoming(self,key,source,amount,single,indirect):
        if self.bound is not None and self.f.living(self.bound):
            if key==self.k and self.maxed:return .6*amount
            if key==self.bound:return amount*(2.-self.hp_fraction(key))
        return amount

    def after(self,actor,magic):
        if self.maxed and self.live() and actor.key==self.bound and self.f.living(actor.key):
            self.pull(self.k,.3)


class AsuraHunter(ClassicKit):
    def opening(self):
        self.web=0
        self.victim=None

    def active(self,name,target):
        if name=='骨锁拥魂':
            if not self.web:self.pull(self.k,.4)
            self.web=3 if self.maxed else 2
            self.victim=target
        elif name=='迷迹鬼城':
            keys=self.allies(enemy=True) if self.web else (target,)
            hits=self.strike(name,keys,.95 if self.maxed else .77,segments=3,single=not self.web)
            self.f.heal(self.k,sum(h.damage for h in hits)*.5)
            for k in keys:self.mark(k,'迷迹锁条',2,kind='debuff',gauge_locked=True)
            return hits

    def immune(self,key,status):
        if key==self.k and self.web and status.kind=='control':
            self.web-=1
            return True
        return False

    def before(self,key):
        if key==self.victim and self.web and self.unique():
            self.inflict(self.k,key,Status('失魂','control',1,confuses=True),base_chance=.8 if self.maxed else .6)

    def incoming(self,key,source,amount,single,indirect):
        return amount*(1-(.30 if self.maxed else 0)*self.web) if key==self.k else amount

    def after(self,actor,magic):
        if actor.key==self.k:self.web=max(0,self.web-1)


class Brew(ClassicKit):
    def opening(self):
        self.remaining=2 if self.maxed else 0
        if self.remaining and self.unique():
            self.mark(self.k,'神饮之宴',2,clock=self.k,dispellable=False)

    def active(self,name,target):
        if name=='宾主尽欢':
            for ally in self.allies():self.cleanse(ally,one=True)
            key=self.strongest(others=True)
            if key and self.f.living(target):self.b._turns.extra_basic(key,target,label=name)
            if self.maxed and self.f.living(target):
                self.inflict(self.k,target,Status('封印','debuff',2,seals_passive=True),base_chance=1.)
                removable = [n for n,s in self.f.states[target].items() if s.effect.kind=='buff' and s.effect.dispellable]
                for n in removable[:2]:self.f.states[target].pop(n,None)

    def cast(self,actor,skill,target,hits,cost):
        if actor.key==self.k and skill.name=='饮过三巡':
            self.remaining=2
        if actor.key==self.k and self.maxed and skill.name=='小醉怡情' and target and self.f.living(target):
            self.inflict(self.k,target,Status('混乱','control',1,confuses=True),base_chance=.4)

    def after(self,actor,magic):
        if self.remaining and self.unique() and self.f.living(actor.key) and actor.unit_kind!='summon':
            if actor.key==self.k:self.remaining-=1
            else:self.inflict(self.k,actor.key,Status('混乱','control',1,confuses=True),base_chance=.4)


class GoldSheep(ClassicKit):
    def opening(self):
        self.shadows=5 if self.maxed else 0
        self.victim=None
        self.free=False

    def active(self,name,target):
        if name=='宿影暗渡':
            side=next(s for s in self.b._orbs if s!=self.side)
            if self.maxed and self.b.orbs_for(side):
                self.change_orbs(-1,side)
                self.change_orbs(1)
        elif name=='鬼宿奇惊·长星':
            if self.victim in self.f.states:self.f.states[self.victim].pop('长星锁',None)
            if self.f.units[target].species!='鬼金羊':
                result=self.inflict(self.k,target,Status('长星锁','control',1,blocks_action=True,
                                           defense_delta=-100 if self.maxed else 0,dispellable=False),
                                           base_chance=.75 if self.maxed else .65)
                self.victim=target if result=='applied' else None
            for k in self.allies(enemy=True):self.mark(k,'长星·降命',1,kind='debuff')
            self.free=self.maxed

    def discount(self,key):
        return 3 if self.free and key!=self.k and self.f.units[key].side==self.side else 0

    def after(self,actor,magic):
        if actor.side==self.side and actor.key!=self.k and actor.unit_kind!='summon':self.free=False


class Lamp(ClassicKit):
    def opening(self):
        self.fire=0
        self.balance=self.b.orbs_for(self.side)

    def add_fire(self,n):
        old=self.fire
        self.fire=min(100,self.fire+max(0,n))
        if old//30 < self.fire//30 and self.able():
            enemies=self.allies(enemy=True)
            if enemies:
                target=self.b._rng.choice(enemies)
                self.strike('告死暝灯',(target,),2.31 if self.maxed else 2.11,single=True)
                self.strike('告死暝灯',(k for k in enemies if k!=target),1.25 if self.maxed else 1.05)

    def burn(self,key):
        if self.unique('茕灯焕夜') and self.linked(key,'掠火'):
            side=self.f.units[key].side
            taken=min(2,self.b.orbs_for(side))
            self.change_orbs(-taken,side)
            self.add_fire(taken)
        self.mark(key,'掠火',2,kind='debuff',clock=key)

    def active(self,name,target):
        if self.f.living(target):self.burn(target)
        other=[k for k in self.allies(enemy=True) if k!=target]
        self.b._rng.shuffle(other)
        for k in sorted(other,key=lambda k:'掠火' in self.f.states[k])[:2]:self.burn(k)

    def cast(self,actor,skill,target,hits,cost):
        if not self.unique("茕灯焕夜"):return
        if actor.key==self.k and skill.name=='浮光' and target and self.f.living(target):
            self.burn(target)
        elif actor.side==self.side and actor.key!=self.k and not self.b._basic(skill) and self.maxed:
            self.add_fire(1)
        elif actor.side!=self.side and not self.b._basic(skill) and '掠火' in self.f.states[actor.key]:
            self.f.states[actor.key].pop('掠火',None)
            charge=min(1,self.b.orbs_for(actor.side))
            self.change_orbs(-charge,actor.side)
            self.add_fire(cost+charge if self.maxed else charge)

    def after(self,actor,magic):
        now=self.b.orbs_for(self.side)
        if self.unique("茕灯焕夜"):self.add_fire(max(0,now-self.balance))
        self.balance=now


class Mirror(ClassicKit):
    def opening(self):
        self.white=self.u.attack<=5*self.u.defense
        self.switches=0
        self.protected=[]
        self.f.hp[self.k]=.5*self.f.max_hp[self.k]

    def allowed(self,name,target):
        if name=='苦海浮生':return self.white
        if name=='云岸净空':return not self.white
        if name=='斗转':return self.b.orbs_for(self.side)>=2*self.switches
        return True

    def active(self,name,target):
        if name=='斗转':
            self.change_orbs(-2*self.switches)
            self.switches+=1
            self.white=not self.white
            current = self.f.hp[self.k]
            self.f.shift_life(self.k, max(1., self.f.max_hp[self.k] - current) - current)
            self.mark(self.k,'斗转',1,speed_delta=100)
        elif name=='苦海浮生':
            self.cleanse(target,one=True)
            self.mark(target,'镜佑',99)
            self.protected=[k for k in self.protected if k!=target]+[target]
            if len(self.protected)>2:self.f.states[self.protected.pop(0)].pop('镜佑',None)
            low=min(self.allies(),key=self.hp_fraction)
            self.f.heal(low,(3.6 if self.maxed else 2.4)*self.f.effective_defense(self.u))

    def negative(self,source,key):
        if self.white and self.able() and '镜佑' in self.f.states[key]:
            effects=self.f.states[key]
            removable=[n for n,s in effects.items() if s.effect.negative and s.effect.dispellable]
            if removable:
                effects.pop(removable[-1],None)
                effects.pop('镜佑',None)
