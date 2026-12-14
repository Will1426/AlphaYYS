"""Fields and paid marks. Numeric declarations and dated sources live in the owner's kit."""
from combat_classic_base import ClassicKit
from combat_effects import Status


class DreamMagatsu(ClassicKit):
    def opening(self):
        self.stacks = 0
        self.holder = None
        self.left = 0
        self.last_counter = None
        self.replied = False
        target = self.strongest(others=True)
        if self.maxed and target and self.unique() and self.b.orbs_for(self.side) >= 3:
            self.change_orbs(-3)
            self.cocoon(target)

    def cocoon(self, key):
        if self.holder in self.f.states:
            self.f.states[self.holder].pop('茧化', None)
        self.holder, self.left = key, 2
        self.mark(key, '茧化', 3, damage_factor=1.4, dispellable=False)
        if self.maxed:
            for ally in (self.k, key):
                self.shield(ally, '祸花之佑', .15*self.f.max_hp[self.k], 2)

    def speed(self, key):
        return 20*self.stacks if key == self.k else 0

    def flat_defense(self, key):
        if self.live() and self.f.units[key].side == self.side:
            return (60 if key == self.k else 30)*self.stacks
        return 0

    def active(self, name, target):
        if name == '祸茧结成':
            self.cocoon(target)
        elif name == '祸身示现':
            self.stacks = min(7, self.stacks+1)
            extra = min(self.stacks//3, self.b.orbs_for(self.side))
            self.change_orbs(-extra)
            self.strike(name, self.allies(enemy=True), .10, basis='caster_max_hp', cap=9)
            for i in range(extra):
                self.strike(name, self.allies(enemy=True), (.10,.15)[i] if self.maxed else .06, basis='caster_max_hp', cap=9)

    def before(self, key):
        if key == self.k and self.unique():
            self.replied = False
            self.cleanse(key, controls=True)
        if key == self.holder and '茧化' in self.f.states[key]:
            self.lose_life(key, self.f.hp[key]*.5)

    def hit(self, source, hit, single, indirect):
        if (hit.target != self.holder or not hit.damage or not self.left or not self.able()
                or not self.f.living(hit.target) or '茧化' not in self.f.states[hit.target]
                or self.last_counter is self.b._classic.hit_group):
            return
        self.last_counter = self.b._classic.hit_group
        # Only a damage spell with verified multipliers can be replayed from an out-of-turn hit.
        holder = self.f.units[hit.target]
        skills = [s for s in holder.skills if getattr(s,'kind',None)=='active' and s.scope in ('enemy','all_enemies')
                  and any(e['type']=='damage' for e in s.effects)]
        if not skills or not self.f.living(source):
            return
        self.left -= 1
        self.stacks = min(7, self.stacks+2)
        skill = max(skills, key=lambda s:s.slot)
        for effect in skill.effects:
            if effect['type'] != 'damage':
                continue
            row = dict(effect,multipliers=[.55*m for m in effect['multipliers']])
            targets = (source,) if skill.scope == 'enemy' else self.f.targets(holder,'all_enemies',None)
            self.busy = True
            try:
                self.b._declared_hits(holder,skill,row,targets,source)
            finally:
                self.busy = False
        if self.maxed and self.live() and self.allies():
            self.shield(min(self.allies(),key=self.hp_fraction),'祸花之佑',.15*self.f.max_hp[self.k],2)
        if not self.replied and self.able() and self.b.orbs_for(self.side)>=1:
            self.replied=True
            self.change_orbs(-1)
            self.active('祸身示现',None)


class FireSuzuka(ClassicKit):
    def opening(self):
        self.flames = set(self.allies()) if self.unique() else set()
        self.gathered = int(self.k in self.flames)
        self.unlocked = False
        self.fresh = True
        if self.flames:
            self.renew()

    def renew(self):
        self.shield(self.k,'火幕',self.u.attack*(2.8 if self.maxed else 2.2))

    def outgoing(self, key):
        return 1+self.layers(key)*.12

    def layers(self, key):
        return self.gathered if key == self.k else int(key in self.flames)

    def incoming(self, key, source, amount, single, indirect):
        return amount*max(0.,1-.12*self.layers(key))

    def collect(self, target):
        if target != self.k and target in self.flames:
            self.flames.remove(target)
            self.gathered += 1
            if self.flames == {self.k} and not self.unlocked and self.live():
                self.unlocked = True
                self.cleanse(self.k,controls=True)
                self.pull(self.k,1.)

    def allowed(self, name, target):
        return self.unlocked if name=='天火破妄' else not self.unlocked if name=='与我燎原' else True

    def active(self, name, target):
        if name=='焚心照夜':
            self.cleanse(target,controls=True)
        elif name=='与我燎原':
            self.collect(target)

    def after(self, actor, magic):
        if actor.key==self.k and self.able():
            others = sorted(self.flames-{self.k})
            ready = [k for k in others if not self.f.blocked(k)]
            if others:
                self.collect(self.b._rng.choice(ready or others))
            if magic:
                self.renew()
                self.fresh = False

    def before(self,key):
        if key==self.k:
            for shield in tuple(self.f.shields[key]):
                if shield.name=='火幕':
                    self.f.shields[key].remove(shield)
                    if not self.fresh and self.able():
                        self.strike('火幕',self.allies(enemy=True),1.,fixed=shield.amount*.65)
            self.fresh=False

    def death(self,key):
        self.collect(key)


class Mikami(ClassicKit):
    def opening(self):
        self.flowers = 3 if self.maxed else 0
        self.phantoms = 0
        self.marked = None

    def resist(self,key):
        return .6 if key==self.k else 0

    def crit_delta(self,source,target):
        return .50 if source==self.k and self.phantoms>=5 and self.unique() else 0.

    def defense_ignore(self,source):
        return 350 if source==self.k and self.phantoms>=5 and self.maxed and self.unique() else 0.

    def flat_defense(self,key):
        return 450 if key==self.k and self.maxed and self.phantoms<5 else 0

    def active(self,name,target):
        if name=='爱见舍离':
            if self.marked in self.f.states:
                self.f.states[self.marked].pop('邪执',None)
            self.marked=target
            self.mark(target,'邪执',1,kind='debuff',damage_factor=.65,dispellable=False)
            self.flowers=min(5,self.flowers+(3 if self.maxed else 2))
            self.phantoms+=1
            self.mark(self.k,'爱见舍离',2,speed_delta=100)
        elif name=='寂灭现前':
            # Lock the sword on cast. Grant two flowers when the skill ends.
            magic = self.phantoms >= 5
            friends = self.allies()
            for k in friends:
                self.mark(k,'垂悯',2,resist_delta=.3,dispellable=False)
            for k in sorted(friends, key=self.f.hp.get)[:3]:
                self.f.restore(k, 1.3*self.u.attack)
            hits = []
            if magic:
                struck = set()
                for index in range(3):
                    enemies = self.allies(enemy=True)
                    if not enemies or not self.live():
                        break
                    # Prefer a new opponent. A lone survivor can be hit again.
                    k = target if not index else min(enemies, key=lambda x: (
                        self.f.units[x].unit_kind == 'summon', x in struck, self.f.hp[x]))
                    struck.add(k)
                    enhanced = self.maxed and '虚妄迷障' in self.f.states[k]
                    hits.extend(self.strike('断罪之刃', (k,), 3.39 * (1.3 if enhanced else 1.),
                                            single=True, ignore_defense=100 if enhanced else 0))
            if self.live():
                self.phantoms = min(5, self.phantoms + 2)
                if self.maxed:
                    self.flowers = min(5, self.flowers + 1)
            return hits

    def after(self,actor,magic):
        if self.marked==actor.key:
            if magic and self.live():
                self.mark(actor.key,'虚妄迷障',2,kind='debuff',damage_factor=.15,dispellable=False)
            self.marked=None


class Kinnara(ClassicKit):
    def opening(self):
        self.performances = 0
        self.holder = None
        if self.unique("与世同奏"):
            self.wake()

    def wake(self, *, transfer=False):
        if self.holder and self.f.living(self.holder) and "玄象" in self.f.states[self.holder]:
            return
        friends = [k for k in self.allies() if self.f.units[k].unit_kind != "summon"]
        self.holder = max(friends, key=lambda k: self.f.units[k].attack, default=None)
        if self.holder:
            self.mark(self.holder, '玄象', 1, dispellable=False, mark=True)
        if not self.maxed or transfer:
            return
        for k in self.allies():
            self.mark(k,'玄象·守',2,defense_delta=160)
        self.mark(self.k,'玄象·律',2,resist_delta=1)

    def after(self,actor,magic):
        if actor.key == self.k and self.unique("与世同奏"):
            self.wake()

    def death(self, key):
        if key == self.holder and self.unique("与世同奏"):
            self.holder = None
            self.wake(transfer=True)

    def cast(self, actor, skill, selected, hits, cost):
        if actor.key != self.holder or not self.unique("与世同奏"):
            return
        self.holder = None
        self.f.states[actor.key].pop("玄象", None)
        enemies = self.allies(enemy=True)
        target = selected if selected in enemies else min(enemies, key=self.hp_fraction, default=None)
        if target:
            self.strike("玄象", [target], .62, single=True, segments=3)
            self.performances = min(2, self.performances + 1)

    def ratio(self, key, name):
        if self.maxed and key == self.k and name == "世间之曲":
            return .12 * self.performances
        return 0.

    def crit_delta(self,source,target):
        return -1. if target==self.k and '玄象·律' in self.f.states[target] else 0.


class Season(ClassicKit):
    def opening(self):
        self.seasons=0
        self.sheltered=False
        if self.maxed and self.unique():
            self.active('华落四时生',None)

    def outgoing(self,key):
        return 1+max(0.,self.u.crit_damage-1.5) if key==self.k else 1.

    def active(self,name,target):
        if name=='华落四时生':
            self.lose_life(self.k,.24*self.f.max_hp[self.k])
            self.seasons=min(4,self.seasons+1)
            self.sheltered=True
            self.mark(self.k,'四季流转',99,attack_factor=1+.05*self.seasons,dispellable=False)
        elif name=='弥天叶唳':
            for _ in range(int((1-self.hp_fraction(self.k)+1e-8)/.24)):
                enemies=self.allies(enemy=True)
                if enemies:
                    self.strike('叶唳追击',(min(enemies,key=self.hp_fraction),),1.2 if self.maxed else .6,single=True)

    def rescue(self,key):
        if key==self.k and self.sheltered and not self.f.flag(key,'seals_passive'):
            self.sheltered=False
            self.f.hp[key]=1.
            return 1.


class Hannya(ClassicKit):
    def opening(self):
        self.hate=6 if self.maxed else 0
        self.masks=0
        self.sealed=[]
        if any(u.side!=self.side and u.soul in ('火灵','蚌精','油赤子') for u in self.f.units.values()):
            self.gain(1)

    def gain(self,n):
        if not self.masks and self.unique():
            old=self.hate
            self.hate=min(9,self.hate+n)
            if old<9==self.hate:
                self.cleanse(self.k,controls=True)
                self.pull(self.k,.45)

    def allowed(self,name,target):
        return name!='积重难返' or (self.hate==9 and not self.masks)

    def incoming(self,key,source,amount,single,indirect):
        return amount*(1-.05*self.hate) if key==self.k else amount

    def active(self,name,target):
        if name=='积重难返':
            self.masks=9
            self.sealed=list(self.allies(enemy=True))
            for k in self.sealed:
                self.mark(k,'封印结界',99,kind='debuff',clock=self.k,dispellable=False,seals_soul=True,
                          seals_passive=True,speed_delta=-.2*self.f.units[k].speed)
        elif name=='予愿必还':
            if self.masks:
                self.strike(name,self.allies(enemy=True),.07 if self.maxed else .05,basis='caster_max_hp',cap=2)
                if self.maxed:self.masks=min(9,self.masks+2)
            self.gain(3)

    def after(self,actor,magic):
        if any(self.f.units[k].side!=self.side for k in self.b._souls.proc_owners if k in self.f.units):
            self.gain(1)
        if self.masks and actor.side!=self.side and actor.unit_kind!='summon':
            self.masks-=1
            if not self.masks:
                self.hate=0
                for k in self.sealed:
                    self.f.states[k].pop('封印结界',None)
                    self.mark(k,'仇恨蔓延',2,kind='debuff',damage_factor=.65)

    def death(self,key):
        if self.f.units[key].side==self.side and key!=self.k and self.f.units[key].unit_kind!='summon' and self.maxed:
            self.gain(3)
