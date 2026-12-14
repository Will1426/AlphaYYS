"""Life, reserves and resurrection on shared duel settlement hooks."""
from combat_classic_base import ClassicKit
from combat_effects import SupportResult


class Peach(ClassicKit):
    def second_target(self, primary, gain=0.):
        eligible = (k for k in self.allies() if self.f.units[k].unit_kind != "summon"
                    and k not in self.f.tombs and k not in self.f.apparitions)
        return min(eligible, key=lambda k: ((self.f.hp[k] + (gain if k == primary else 0.))
                                           / self.f.max_hp[k], k), default=None)

    def fragrance(self, target, amount, max_level):
        """Resolve 携芳意 now. Only the selected ally gets 新蕊 in active()."""
        crit = self.b._rng.random() < self.u.crit
        if crit:
            amount *= self.u.crit_damage
        yield SupportResult(target, self.f.heal(target, amount), 0, None)
        if not (crit and max_level):
            return
        # Lv.4 uses remaining HP fraction after the primary heal, unlike the
        # opener's absolute HP. The text does not exclude the primary or caster.
        second = self.second_target(target)
        if second is not None:
            yield SupportResult(second, self.f.heal(second, amount), 0, None)

    def opening(self):
        self.buds={}
        self.pending=[]
        self.uses=0
        if self.maxed and self.unique():
            self.bud(min(self.allies(),key=self.f.hp.get))

    def bud(self,key):
        self.buds[key]=3
        self.mark(key,'新蕊',99,dispellable=False)

    def bloom(self,key):
        self.mark(key,'盛放',3 if self.maxed else 2,attack_factor=1.5,defense_factor=1.5,
                  speed_delta=self.f.units[key].speed*.5,dispellable=False)

    def before(self,key):
        if key not in self.buds or not self.unique():return
        crit=self.b._rng.random()<self.u.crit
        amount=.1*self.f.max_hp[self.k]*(self.u.crit_damage if crit else 1)
        for ally in self.allies() if crit else (key,):self.f.heal(ally,amount)
        self.buds[key]-=1
        if not self.buds[key]:
            del self.buds[key]
            self.f.states[key].pop('新蕊',None)
            self.bloom(key)
            if self.maxed:self.pull(self.k,.30)

    def allowed(self,name,target):
        return name!='醒时花' or target is not None and self.b.can_revive(target)

    def active(self,name,target):
        if name=='醒时花':
            if not self.b.can_revive(target):return
            self.b.revive_classic(target)
            # The active text specifies resurrection and a separate owner-scaled heal.
            self.f.hp[target]=1.
            if self.maxed:
                self.f.heal(target,.1*self.f.max_hp[self.k])
                self.pull(target,.5)
            self.bloom(target)
        self.bud(target)

    def death(self,key):
        if self.f.units[key].side==self.side and self.f.units[key].unit_kind!='summon':
            self.pending.append(key)

    def rescue(self,key):
        if key==self.k and self.maxed and self.buds and not self.f.flag(key,'seals_passive'):
            for k in self.buds:self.f.states[k].pop('新蕊',None)
            self.buds.clear()
            self.f.hp[key]=1.
            return 1.

    def after(self,actor,magic):
        if self.maxed and actor.side!=self.side and self.uses<3 and self.able() and self.unique():
            key=next((k for k in self.pending if self.b.can_revive(k)),None)
            if key is not None:
                self.uses+=1
                self.active('醒时花',key)
        self.pending.clear()

    def incoming(self,key,source,amount,single,indirect):
        return .65*amount if key==self.k and self.u.crit>=1. and self.unique() else amount


class Sunshine(ClassicKit):
    def opening(self):
        self.energy=0.
        self.holder=None
        self.count=0
        target=self.strongest(others=True)
        if target and self.maxed and self.unique():self.active('晴日华光',target)

    def active(self,name,target):
        self.holder=target
        self.mark(target,'霹雳娃娃',1,dispellable=False)
        self.energy+=(7.2 if self.maxed else 6.)*self.u.attack

    def before(self,key):
        if key==self.k and self.unique("澄空彩虹"):
            self.count=0
            price=self.u.attack*1.2
            for ally in sorted((a for a in self.allies() if self.f.units[a].unit_kind != 'summon'), key=self.hp_fraction)[:3]:
                if self.hp_fraction(ally)<.7 and self.energy>=price:
                    self.energy-=price
                    self.f.heal(ally,price)

    def hit(self,source,h,single,indirect):
        if not self.unique():return
        if '澄空彩虹' in self.skills and source and source!=self.k and self.f.units[source].side==self.side:self.energy+=h.damage*(.30 if self.maxed else .2)
        if (self.maxed and self.count<4 and self.holder is not None and self.holder in (source,h.target)
                and '霹雳娃娃' in self.f.states[self.holder]):
            self.count+=1
            for k in sorted(self.allies(),key=self.hp_fraction)[:3]:self.f.heal(k,1.2*self.u.attack)

    def absorb(self,key,amount,source):
        if not self.maxed or not self.unique("澄空彩虹") or key not in (self.k,self.strongest(others=True)):return 0
        absorbed=min(amount,self.energy,(.9 if key==self.k else .6)*self.u.attack)
        self.energy-=absorbed
        return absorbed


class Fortune(ClassicKit):
    def opening(self):
        self.luck=0

    def active(self,name,target):
        spent=min(3,self.b.orbs_for(self.side))
        self.change_orbs(-spent)
        self.luck=min(75,self.luck+spent*2)
        for key in self.allies():
            self.mark(key,'福运·守',1,resist_delta=.3 if self.maxed else 0)
        if self.maxed and self.able():self.change_orbs(3)

    def cast(self,actor,skill,target,hits,cost):
        if not self.unique("福运积存"):return
        if actor.key!=self.k and actor.side==self.side:self.luck=min(75,self.luck+max(0,cost))
        if actor.key==self.k and self.maxed and skill.kind=='basic':self.luck=min(75,self.luck+2)

    def incoming(self,key,source,amount,single,indirect):
        if self.unique() and '福运·守' in self.f.states[key] and amount>.3*self.f.max_hp[key]:
            self.f.states[key].pop('福运·守',None)
            if self.maxed:self.pull(key,.30)
            return amount*(.65 if self.maxed else .75)
        return amount
