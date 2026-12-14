"""Hit, shield and defensive retaliation hooks for PvP characters."""
from collections import Counter
from combat_classic_base import ClassicKit


class TrueFox(ClassicKit):
    def opening(self):
        if self.maxed and self.unique("灵合"):self.guard()

    def guard(self):
        self.shield(self.k,'灵狐守护',self.u.attack*(1.4 if self.maxed else .9),1)
        self.mark(self.k,'心焰',1,defense_factor=1.45,dispellable=False)

    def immune(self,key,status):
        return key==self.k and status.kind=='control' and any(s.name=='灵狐守护' for s in self.f.shields[key])

    def after(self,actor,magic):
        if actor.key==self.k and self.unique("灵合"):self.guard()

    def active(self,name,target):
        if not self.f.living(target):return
        count=int((1-self.hp_fraction(target))/.25)
        if count:self.strike(name,(target,),1.45 if self.maxed else 1.05,segments=count,single=True)
        if self.maxed and self.f.living(target):
            self.strike('狐印',(target,),.5,basis='target_lost_hp',cap=10,indirect=True,single=True)

    def cast(self,actor,skill,target,hits,cost):
        if actor.key==self.k and target and hits:
            self.f.heal(self.k,.2*sum(h.damage for h in hits if h.target==target))
            if self.f.living(target):self.mark(target,'狐印',1,kind='debuff',dispellable=False)

    def before(self,key):
        # Remove the temporary effect at the owner's turn start, before attacks.
        if key == self.k and '灵合' in self.skills:
            layers = self.f.shields[key]
            for layer in tuple(layers):
                if layer.name == '灵狐守护':
                    layers.remove(layer)
                    if self.maxed and layer.amount > 0:
                        self.f.restore(key, .80 * layer.amount)
        if self.able() and '狐印' in self.f.states[key] and self.f.units[key].side!=self.side:
            self.f.states[key].pop('狐印',None)
            self.strike('狐印',(key,),.5,basis='target_lost_hp',cap=10,indirect=True,single=True)


class DragonSuzuka(ClassicKit):
    def opening(self):
        self.charges=Counter()
        if self.maxed and self.unique("麓魂·共赴"):self.arm()

    def arm(self):
        for k in self.allies():
            if k!=self.k:
                self.charges[k]=3
                self.mark(k,'麓魂',99,dispellable=False)

    def attack_floor(self,key):
        return self.f.units[key].attack*(1.55 if self.maxed else 1.25) if self.charges[key] and self.unique("麓魂·共赴") else 0.

    def end_attack(self,key):
        if self.charges[key]>0:
            self.charges[key]-=1
            if not self.charges[key]:self.f.states[key].pop('麓魂',None)

    def before(self,key):
        if key==self.k and self.unique("麓魂·共赴"):self.arm()

    def incoming(self,key,source,amount,single,indirect):
        protected=self.maxed and self.unique('麓魂·共赴') and key==self.k and any(self.f.shields[k] for k in self.allies(enemy=True))
        return amount*.5 if protected else amount

    def hit(self,source,h,single,indirect):
        if source==self.k and h.absorbed and self.f.living(h.target) and self.unique("麓魂·共赴"):
            self.b._take_damage(h.target,min(.1*self.f.max_hp[h.target],1.2*self.u.attack),0.,False,h.segment,True,1.,source=self.k,fixed=True)

    def crit_bonus(self,source,target):
        return 1. if source==self.k and '远征' in self.f.states[self.k] and self.maxed else 0

    def before_cast(self,actor,skill):
        if actor.key==self.k and skill.name=='麓魂·远征' and self.maxed:self.mark(self.k,'远征',1)


class Phoenix(ClassicKit):
    def opening(self):
        self.embers=0
        self.f.ember_forms.discard(self.k)
        self.fire=Counter()
        self.mark(self.k,'未熄之羽',99,healing_received=0,dispellable=False)

    def kindle(self,k,n):
        if self.f.living(k):
            self.fire[k]=min(10,self.fire[k]+n)
            if self.fire[k]==10 and self.able():
                self.fire[k]-=3
                self.strike('淬火',(k,),8,no_souls=True)

    def hit(self,source,h,single,indirect):
        if self.maxed and self.live():
            if source==self.k:self.kindle(h.target,1)
            elif h.target==self.k and source:self.kindle(source,1)

    def speed(self,key):
        return 100 if key==self.k and key in self.f.ember_forms else 0

    def absorb(self,key,amount,source):
        return amount if key==self.k and key in self.f.ember_forms else 0.

    def immune(self,key,status):
        return key==self.k and key in self.f.ember_forms and status.negative

    def before(self,key):
        if key==self.k and key in self.f.ember_forms:
            self.f.ember_forms.remove(key)
            self.change_orbs(2)
            for enemy in self.allies(enemy=True):self.kindle(enemy,2)
        if self.fire[key] and self.live():
            stacks=self.fire[key]
            self.fire[key]-=1
            self.strike('淬火',(key,),stacks*.4,no_souls=True)

    def can_pay_hp(self):
        return self.embers < (3 if self.maxed else 1) and any(
            k != self.k and self.f.living(k) and self.f.units[k].side == self.side for k in self.b._original_keys)

    def pay_hp(self,fraction):
        if not self.can_pay_hp():return
        amount=fraction*self.f.max_hp[self.k]
        if amount<self.f.hp[self.k]:self.f.shift_life(self.k, -amount)
        else:self.b._take_damage(self.k,amount,0.,False,1,True,1.,source=self.k,fixed=True)

    def cast(self,actor,skill,target,hits,cost):
        if actor.key==self.k and skill.kind=='basic':self.pay_hp(.1)

    def active(self,name,target):
        self.pay_hp(.25 if name=='未熄羽' else .5)

    def rescue(self,key):
        if key!=self.k or self.embers>=(3 if self.maxed else 1) or self.f.flag(key,'seals_passive'):return 0
        self.embers+=1
        self.f.ember_forms.add(key)
        for enemy in self.allies(enemy=True):self.fire[enemy]=min(10,self.fire[enemy]+2)
        self.f.hp[key]=1.
        return 1.


class Bishamon(ClassicKit):
    def opening(self):
        self.drum=3 if self.maxed else 0
        self.fortune=0

    def active(self,name,target):
        if name=='戒·定·慧':
            if self.drum:
                self.change_orbs(1)
                self.fortune=min(5,self.fortune+2)
                for k in self.allies():self.pull(k,.10)
                if self.maxed:
                    for k in sorted(self.allies(enemy=True),key=self.hp_fraction)[:2]:
                        self.lose_life(k,min(.1*self.f.max_hp[k],self.u.attack))
            else:self.drum=3
        else:
            ratio=(3.6 if self.maxed else 3.)+self.fortune*(.4 if self.maxed else .3)
            self.fortune=0
            hits=self.strike(name,(target,),ratio,single=True)
            if self.maxed and any(h.absorbed or h.redirected_from for h in hits) and self.f.living(target):
                self.fortune=3
                self.strike(name,(target,),ratio,single=True)
            return hits

    def after(self,actor,magic):
        if actor.key==self.k:self.drum=max(0,self.drum-1)

    def cast(self,actor,skill,target,hits,cost):
        if self.maxed and actor.key==self.k and skill.kind=='basic':self.fortune=min(5,self.fortune+1)

    def resist(self,key):
        return .3*self.fortune if key==self.k else 0


class MoonRead(ClassicKit):
    def opening(self):
        self.used=False
        self.planets=Counter()

    def moon(self):
        return self.b._summons.owned(self.k,'虚假之月')

    def active(self,name,target):
        if name=='虚诞月落':
            if self.b.summon_for(self.side) and not self.moon():return
            self.b._summons.cast(self.u,'虚假之月',self.maxed)
            self.used=True
            for k in self.allies(enemy=True):self.planets[k]=min(5,self.planets[k]+2)
        elif target:self.planets[target]=min(5,self.planets[target]+(2 if self.maxed else 1))

    def allowed(self,name,target):
        return name!='虚诞月落' or not self.b.summon_for(self.side)

    def after(self,actor,magic):
        if self.maxed and self.unique() and not self.used and actor.side!=self.side and actor.unit_kind!='summon':
            self.pull(self.k,.1)

    def redirect(self,key):
        moon=self.moon()
        if moon and key!=moon.key and self.f.units[key].side==self.side and self.live():
            chance=(.70+.10*int(self.hp_fraction(moon.key)/.30)) if self.maxed else .4
            if self.b._rng.random()<chance:return moon.key

    def incoming(self,key,source,amount,single,indirect):
        moon=self.moon()
        return .5*amount if moon and key==moon.key else amount

    def cast(self,actor,skill,target,hits,cost):
        if not self.able():return
        for k in dict.fromkeys(h.target for h in hits if h.damage):
            if self.planets[k] and self.f.living(k):
                n=min(self.planets[k],3 if actor.key==self.k else 1)
                self.planets[k]-=n
                self.strike('惑星',(k,),.55,segments=n,ignore_target=True)
                m=self.moon()
                if m:self.f.heal(m.key,.05*self.f.max_hp[m.key]*n)


class YoungWind(ClassicKit):
    def opening(self):
        self.falcon=20 if self.maxed and '令' in self.skills else 0
        self.last=None
        if self.falcon:self.pull(self.k,.20)

    def incoming(self,key,source,amount,single,indirect):
        return amount*.5 if self.maxed and self.unique('令') and key==self.k and not single else amount

    def hit(self,source,hit,single,indirect):
        group=self.b._classic.hit_group
        if self.maxed and self.unique("令") and hit.critical and self.f.units[hit.target].side==self.side and self.last is not group:
            self.last=group
            self.pull(self.k,.1)

    def after_expire(self,key,expired):
        if key==self.k and self.unique('令') and self.able() and any(n in {'冰冻','眩晕','变形','混乱','沉默','睡眠','深度冰冻','挑衅','禁锢','沉睡'} for n in expired):
            self.pull(key,.3+min(60,self.falcon)/100.)
            self.falcon=max(0,self.falcon-60)

    def crit_bonus(self,source,target):
        return self.falcon/100 if source==self.k and self.maxed else 0


class Karuta(ClassicKit):
    """Follow-up counters are per target, per action and per owner's turn."""

    def opening(self):
        self.memory = Counter()
        self.carrier = None
        self.used = self.indirect_count = self.counters = 0
        self.seen = set()
        self.last = self.retaliate = None

    def before(self, key):
        if key == self.k:
            self.used = self.counters = 0
            self.seen.clear()

    def transfer(self, target):
        if self.carrier == target or not self.f.living(target):
            return
        if self.carrier:
            self.f.states[self.carrier].pop("猪鹿蝶", None)
        self.carrier = None
        self.indirect_count = 0
        self.mark(target, "猪鹿蝶", 999, kind="debuff", dispellable=False, mark=True)
        if "猪鹿蝶" in self.f.states[target]:
            self.carrier = target

    def active(self, name, target):
        if target and self.f.living(target):
            self.memory[target] = min(6, self.memory[target] + 2)
            if self.unique("猪鹿蝶"):
                self.transfer(target)

    def target_ignore(self, source, target):
        if source == self.k and self.maxed and self.unique("猪鹿蝶") and self.memory[target] >= 6:
            return 180
        return 0

    def body_factor(self, source, target, indirect):
        if not self.unique("猪鹿蝶"):
            return 1.
        if source == self.k and indirect:
            return 1.5
        return .60 if self.carrier and source == self.carrier else 1.

    def incoming(self, key, source, amount, single, indirect):
        if (self.maxed and self.carrier and self.unique("猪鹿蝶")
                and self.f.units[key].side == self.side):
            return amount / (1.6 if key == self.k else 1.35)
        return amount

    def hit(self, source, h, single, indirect):
        if not source or self.f.units[source].side == self.f.units[h.target].side:
            return
        if h.target == self.k and h.hp_loss and self.live():
            if self.maxed and "五光斩" in self.skills:
                self.memory[source] = min(6, self.memory[source] + 2)
            if self.unique("猪鹿蝶") and self.counters < 3:
                self.retaliate = source
        if not (indirect and self.f.units[source].side == self.side
                and self.f.living(h.target) and self.unique("猪鹿蝶")):
            return
        if not self.carrier:
            if self.maxed:
                self.transfer(h.target)
            return
        if self.carrier != h.target or self.last is self.b._open:
            return
        self.last = self.b._open
        if self.used < 3:
            self.used += 1
            if self.f.units[h.target].unit_kind != "monster":
                self.change_orbs(-1, self.f.units[h.target].side)
            for k in self.allies(enemy=True):
                self.memory[k] = min(6, self.memory[k] + 1)
        self.indirect_count += 1
        if self.maxed and self.indirect_count == 3:
            self.indirect_count = 0
            self.mark(h.target, "封札", 2, kind="debuff")

    def death(self, key):
        self.memory.pop(key, None)
        if key == self.carrier:
            self.f.states[key].pop("猪鹿蝶", None)
            self.carrier = None
            self.pull(self.k, .50)

    def rain(self, targets, counter):
        hits = self.strike("雨四光", targets, 1.5 if counter else 3., indirect=True, single=True)
        for h in hits:
            if not self.f.living(h.target):
                self.death(h.target)
        if hits and self.live():
            heal = .40 * self.f.effective_attack(self.u)
            self.f.heal(self.k, heal)
            others = [k for k in self.allies() if k != self.k]
            if others:
                self.f.heal(min(others, key=self.hp_fraction), heal)

    def after(self, actor, magic):
        source, self.retaliate = self.retaliate, None
        if not self.able() or not self.unique("猪鹿蝶"):
            return
        if source and self.counters < 3:
            target = self.carrier or source
            if self.f.living(target):
                self.counters += 1
                self.rain([target], True)
        ready = [k for k in self.allies(enemy=True) if self.memory[k] >= 6 and k not in self.seen]
        if ready:
            self.seen.update(ready)
            self.rain(ready, False)
        if self.memory[actor.key] >= 6:
            self.memory.pop(actor.key, None)
