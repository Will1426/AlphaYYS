"""Turn snapshots, equipment observation memory, command paths and high-confidence target presentation."""
from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
from math import isfinite
from random import Random
from time import monotonic
import re

from action_evaluator import evaluate_actions, gust_risk, legal_actions
from coach_commanders import PRESETS, commander_unit, equipped_panel, live_paths
from combat_sim import Battle, SingleHit, Unit
from combat_kits import TimedValue
from combat_souls import SOUL_IDS
from draft_advisor import best_template
from ladder_profiles import PROFILES
from match_learner import speed_observation
from match_loadouts import COMMAND_SKILLS, EnemySeat, combatant
from match_sim import RANK_PROFILES, seed_for
from match_tracker import FLOOR_PICK, PICK_SEAT
from shikigami_registry import registry
from soul_inference import BarHit, IncompatibleEvidence, SCATTER, SoulInference

SIDES = ("ally","enemy")
KEYS = tuple(f"{s}-{i}" for s in SIDES for i in range(1,7))


def skill_paths(unit, overrides=None):
    """Map actual equipped skills to button paths. Alternate forms are not submenu choices."""
    commander = unit.unit_kind in ("onmyoji","hero")
    count = 4 if commander else 3
    mapping = {}
    if commander:
        equipped = [s for s in unit.skills if s.kind=="basic"]
        equipped += [s for n in COMMAND_SKILLS.get(unit.species,()) for s in unit.skills if s.name==n]
        mapping = {s.name:str(i) for i,s in enumerate(equipped[:count],1)}
    else:
        for s in unit.skills:
            if 1 <= s.slot <= count:
                mapping[s.name]=str(s.slot)
    for name,path in (overrides or {}).get(unit.species,{}).items():
        if not re.fullmatch(r"[1-4](?:-[1-9])?",str(path)) or int(str(path)[0])>count:
            raise ValueError(f"{unit.species} 的技能路径无效")
        if name in mapping or any(s.name==name for s in unit.skills):
            mapping[name]=str(path)
    locked = []
    for i in range(1,count+1):
        present = [s for s in unit.skills if mapping.get(s.name,"").split("-")[0]==str(i)]
        if not present or all(s.kind=="passive" or not s.castable for s in present):
            locked.append(i)
    return mapping,count,locked


class GearMemory:
    """A change replaces the previous set observation. A seal masks it without forgetting it."""
    def __init__(self):
        self.values={}
        self.version=0

    def update(self, key, name=None, sealed=None):
        if key not in KEYS or not key.startswith("enemy-") or key.endswith("-4"):
            return False
        previous=self.values.get(key,(None,None))
        if name=="无生效套装":
            name,sealed=None,True
        elif name and sealed is None:
            sealed=False
        state=(name if name else previous[0], sealed if sealed is not None else previous[1])
        if state==previous:
            return False
        self.values[key]=state
        self.version+=1
        return True

    @staticmethod
    def apply(inference, evidence):
        for key,(soul,sealed) in evidence.items():
            if key in inference.keys:
                if soul:
                    inference.observe_equipped_soul(key,soul)
                if sealed is not None:
                    inference.observe_soul_sealed(key,sealed)


def vital(seat, field):
    if seat.get("conflict") or seat.get("life") == "dead":
        return None, None
    if seat.get("registered") and seat.get(field) is not None:
        return seat[field], "当前读条"
    if seat.get("last_" + field) is not None:
        return seat["last_" + field], "估算"
    if field=="shield" and seat.get("mirror_source"):
        return .5, "估算"
    return None, None


def rail_order(rail, slots):
    """Assign synthetic progress by rank only. Spacing and pixels never imply speed."""
    points = [p for p in rail if p.get("side") in SIDES and p.get("unit")
              and isinstance(p.get("y"), (int, float)) and isfinite(p["y"])]
    counts = Counter((p["side"], p["unit"]) for p in points)
    positions = {}
    for point in points:
        side, name = point["side"], point["unit"]
        if counts[side, name] != 1:
            continue
        matches = [key for key, seat in slots.items() if key.startswith(side+"-")
                   and seat.get("unit") == name and not seat.get("conflict") and seat.get("life") != "dead"]
        if len(matches) == 1:
            positions[matches[0]] = point["y"]
    levels = sorted(set(positions.values()))
    return {key: .8 * (levels.index(value) + 1) / len(levels) for key, value in positions.items()}


def merge_speeds(slots, readings, known):
    """Combine only identified opening-window or direct panel measurements."""
    for reading in readings:
        method, name = reading.get("method"), reading.get("unit")
        if reading.get("side") != "enemy" or method not in ("opening_gauge","opening_order","direct_panel"):
            continue
        seats = [k for k,s in slots.items() if k.startswith("enemy-") and k!="enemy-4"
                 and name and s.get("identity") and s.get("unit")==name and not s.get("conflict")]
        if len(seats) != 1:
            continue
        try:
            bounds = speed_observation(reading.get("lower"), reading.get("upper"))
        except (TypeError, ValueError):
            continue
        if not bounds:
            continue
        key = seats[0], name
        exact = method == "direct_panel" and bounds[0] == bounds[1]
        if key in known and not exact:
            previous, was_exact = known[key]
            if was_exact:
                continue
            lower = max((n for n in (previous[0],bounds[0]) if n is not None),default=None)
            upper = min((n for n in (previous[1],bounds[1]) if n is not None),default=None)
            bounds = speed_observation(lower,upper)
        if bounds:
            known[key] = tuple(bounds), exact


def accepted_target(row):
    return bool(row.get("unit") and row.get("identity") and row.get("registered")
                and not row.get("conflict") and row.get("life")!="dead" and row.get("hp")!=0)


def seat_name(row):
    if row.get("roster_unit"):
        return row["roster_unit"]
    if row.get("identity") and not row.get("conflict"):
        return row.get("unit")


def target_label(choice, slots):
    if choice.get("tied_targets"):
        return f"{len(choice['tied_targets'])} 个目标并列，任选其一"
    if choice.get("target_self"):
        return "自身"
    key = choice.get("target_key")
    if key is None:
        return {"all_enemies":"敌方全体", "all_allies":"我方全体", "self":"自身",
                "field":"场地"}.get(choice.get("effect_scope"), "无需选目标")
    if key not in KEYS:
        return choice.get("extra_target") or "召唤物"
    side, floor = key.split("-")
    number = FLOOR_PICK.get(int(floor))
    place = ("敌方" if side == "enemy" else "我方") + (f"{number}号位" if number else "阴阳师")
    # A recommendation belongs to the roster at the moment the decision was opened.
    name = choice.get("observed_target") if "observed_target" in choice else seat_name(slots.get(key, {}))
    label=f"{place}·{name}" if name else place
    return "拉条 "+label if choice.get("skill")=="息吹" else label


def highlight(choice, slots, *, camera_known=True):
    key=choice.get("target_key")
    if choice.get("target_self") and not camera_known:
        return {"area":None,"target":None,"name":"自身","warning":None}
    if key is None:
        return {"area":{"all_allies":"ally","all_enemies":"enemy","field":"field"}.get(choice.get("effect_scope")),
                "target":None, "name":None, "warning":None}
    if key not in KEYS:
        return {"area":None,"target":None,"name":target_label(choice,slots),"warning":None}
    row=slots.get(key,{})
    name = choice.get("observed_target", seat_name(row))
    changed = name and row.get("unit") and name != row["unit"]
    wrong_life = row.get("life") == ("alive" if choice.get("target_fallen") else "dead")
    # These circles are a formation diagram. The logical slot survives a covered HP bar.
    warning = None
    if not camera_known:
        warning = "画面朝向未确认，目标见席位列表"
    elif changed or row.get("conflict") or wrong_life:
        warning = "当前画面与回合快照不一致"
    return {"area":None,"target":None if warning else key,"name":name or target_label(choice,slots),"warning":warning}


def battle_choices(report, slots, paths):
    """Publish the chosen skill's legal targets from this one frozen comparison."""
    if not report.options:
        return []
    def estimate(o):
        # One neutral pseudo-observation regularizes the mean of terminal and cutoff scores.
        return (.5 + o.rollouts * o.win_rate) / (o.rollouts + 1)
    ordered = [o for o in report.options if o.skill_name == report.options[0].skill_name]
    ordered.sort(key=lambda o: (-estimate(o), -o.tactical_value,
                                not bool(seat_name(slots.get(o.target_key, {})))))
    percents = Counter(display_percent(estimate(o), o.rollouts) for o in ordered)
    choices = []
    previous = None
    for index,o in enumerate(ordered, 1):
        seat = slots.get(o.target_key,{})
        score = estimate(o)
        percent = display_percent(score, o.rollouts)
        if percent != previous:
            rank = index
        previous = percent
        choices.append(dict(skill=o.skill_name,path=paths.get(o.skill_name),target_key=o.target_key,
                            observed_target=seat_name(seat),target_fallen=seat.get("life")=="dead",effect_scope=o.effect_scope,
                            score=score,delta=o.delta_vs_best,tied=percents[percent]>1,rank=rank,
                            samples=o.rollouts,terminal=o.terminal_rollouts,cutoffs=o.depth_cutoffs,
                            unmodeled=o.unmodeled_cutoffs))
    if report.tied_targets:
        # Leave all per-seat evidence in report.options. A grouped command still
        # requires a click, but has no single seat to highlight or log as best.
        tied = report.tied_targets
        members = {c["target_key"]: c for c in choices if c["target_key"] in tied}
        grouped = dict(choices[0], target_key=None, observed_target=None, target_fallen=False,
                       tied=True, tied_targets=tied, target_status="uncertain",
                       tied_candidates=tuple(members[k] for k in tied),
                       tie_reason="目标并列，当前估值无法区分")
        return [grouped, *(c for c in choices if c["target_key"] not in tied)]
    if choices[0]["tied"]:
        if choices[0]["score"] != choices[1]["score"]:
            reason = "未取整估值更高"
        elif ordered[0].tactical_value != ordered[1].tactical_value:
            reason = "综合省火、出手顺序和输出能力" if choices[0]["skill"]=="美梦赐予" else "即时收益更高"
        elif choices[0]["observed_target"] and not choices[1]["observed_target"]:
            reason = "优先已识别席位"
        else:
            reason = "估值相同，按席位顺序"
        choices[0]["tie_reason"] = reason
    return choices


def ordered_cards(cards):
    """Fixed openers are constraints, not score winners. Keep exact ties stable."""
    def order(c):
        measured=c.get("score") is not None and c.get("samples",0)>0
        return (not measured, not c.get("tag","").startswith("固定底盘"),
                -c["score"] if measured else 0.)
    return sorted(cards,key=order)


def display_percent(score, count):
    edge = max(.006, .5 / (count + 1))
    return round(100 * min(1-edge, max(edge, score)))


def observed_slots(row, draft, advisor):
    slots={s["slot"]:dict(s) for s in row.get("slots",()) if s["slot"] in KEYS}
    for key in KEYS:
        slots.setdefault(key,{"slot":key})
    for side in SIDES:
        master=slots[side+"-4"]
        read={p["unit"] for p in row.get("rail",()) if p.get("side")==side and p.get("unit") in PRESETS}
        if side=="ally" and draft.commander:
            read={draft.commander}
        if len(read)==1 and not master.get("unit") and not master.get("conflict"):
            master.update(unit=next(iter(read)),identity=True)
        for i,token in enumerate(getattr(draft,side),1):
            if token:
                s=slots[f"{side}-{PICK_SEAT[i]}"]
                name=advisor.name(token)
                s["roster_unit"]=name
                if s.get("unit") in (None,name):
                    s.update(unit=name,identity=True)
                else:
                    # A manually or visually locked pick cannot certify a contradictory floor track.
                    s.update(unit=name,identity=True,conflict=True)
    return slots


class BattleAdvisor:
    def __init__(self,draft_advisor,layouts=None,*,fast=False):
        self.fast=fast
        self.draft_advisor=draft_advisor
        self.layouts=layouts or {}
        self.belief_id=None
        self.inference=None
        self.speed_conflicts=()
        self.opening_checks=[]

    @lru_cache(maxsize=256)
    def bank(self, name, model=None, observed=None, bounds=(None, None),
             hp_scale=RANK_PROFILES["duel_celebrity"].max_hp):
        model = model or name
        profile = PROFILES[model]
        base = self.draft_advisor.base_panel(name if name and self.draft_advisor.model_for(name) else model)
        # A read unsupported set must not turn into a different, active
        # four-piece proc. Retain the observation separately for review.
        sets = ((observed if observed in SOUL_IDS else SCATTER,) if observed else
                tuple(s for s in profile.sets if s in SOUL_IDS))
        rng = Random(seed_for(15, str((name, model, observed, bounds))))
        particles = []
        for soul in sets:
            spec = EnemySeat(model, soul, profile.mains, profile.speed, profile.mains[-1] == "crit_rate", ladder=True)
            lo, hi = bounds
            if lo is not None or hi is not None:
                # First condition the ladder band. A measured off-meta band can supersede it.
                low = max(profile.speed[0], lo or 0.)
                high = min(profile.speed[1], hi or float("inf"))
                if low > high:
                    low = lo if lo is not None else min(profile.speed[0], hi)
                    high = hi if hi is not None else max(profile.speed[1], lo)
                alternate = "speed" if profile.mains[0] != "speed" else (
                    "attack_rate" if profile.role == "damage" else "hp_rate")
                for main in (profile.mains[0], alternate):
                    measured = replace(spec, speed=(low, high), mains=(main, *profile.mains[1:]))
                    try:
                        draws = [measured.draw(base, rng) for _ in range(4)]
                    except ValueError:
                        continue
                    particles.extend(draws)
                    break
                else:
                    particles.extend(spec.draw(base, rng) for _ in range(4))
            else:
                particles.extend(spec.draw(base, rng) for _ in range(4))
        return tuple(p.for_duel(hp_scale) for p in particles)

    def beliefs(self, names, ruler, evidence, match, *, models=None, speeds=None,
                hp_scale=RANK_PROFILES["duel_celebrity"].max_hp, hp_hits=(), opening=()):
        models = models or names
        speeds = speeds or {}
        signature = (match, tuple(names.items()), tuple(models.items()), ruler, hp_scale, opening, tuple(map(tuple,hp_hits)),
                     tuple(sorted(evidence.items())), tuple(sorted(speeds.items())))
        if signature != self.belief_id:
            banks = {key: self.bank(name, models[key], evidence.get(key, (None, None))[0],
                                    speeds.get(key, (None, None)), hp_scale) for key, name in names.items()}
            # The first listed ladder build is the default. Other supported sets retain mass.
            priors = {key: {s: 1 / (i+1) for i, s in enumerate(dict.fromkeys(p.soul for p in bank))}
                      for key, bank in banks.items()}
            self.inference = SoulInference(banks, replace(ruler, hp=ruler.hp * hp_scale), roster=models,
                                           soul_priors=priors, shield_scales={1.: 1.})
            GearMemory.apply(self.inference, evidence)
            conflicts = []
            for key, (lo, hi) in speeds.items():
                try:
                    self.inference.observe_speed_bounds(key, lo, hi)
                except IncompatibleEvidence:
                    conflicts.append(key)
            self.opening_checks=[]
            consumed=set()
            for record,panel in opening:
                turn,key,name,own,own_name,outgoing,before,after,mult,paid,number=record
                if names.get(key)!=name or models.get(key)!=name or turn in consumed:
                    continue
                damage=int(str(number).lstrip("-−"))
                hit=BarHit(before,after,True,0,0,sigma=.014)
                if not hit.usable:
                    continue
                # A localized digit must agree with the observed fraction and
                # a plausible pool. Reject bursts, not just white text.
                pool=[panel.hp*hp_scale] if outgoing else [p.panel.hp for p in banks[key]]
                if min(abs(damage/hp-hit.loss) for hp in pool)>.045:
                    self.opening_checks.append(dict(turn=turn,seat=key,skipped="飘字与血条不符"))
                    continue
                self.inference.use_opening_scale()
                stat="crit_power" if outgoing else "bulk"
                prior=self.inference.interval(key,stat)
                if outgoing:
                    self.inference.outgoing(key,hit,replace(panel,hp=panel.hp*hp_scale),
                                            mult,layer=0,paid_orbs=paid)
                else:
                    self.inference.incoming(key,hit,panel,mult,layer=0)
                consumed.add(turn)
                self.opening_checks.append(dict(turn=turn,seat=key,stat=stat,prior=prior,
                                                  posterior=self.inference.interval(key,stat)))
            for key, unit, damage, fraction, *shield_unknown in hp_hits:
                if names.get(key)==unit and unit and not any(
                        entry["seat"]==key and "posterior" in entry for entry in self.opening_checks):
                    self.inference.observe_hp_loss(key, damage, fraction, shield_unknown=any(shield_unknown))
            self.speed_conflicts = tuple(conflicts)
            self.belief_id = signature
        return self.inference

    def enemy_models(self, slots, draft):
        advisor = self.draft_advisor
        known = {f"enemy-{seat}": slots[f"enemy-{seat}"].get("unit") for seat in PICK_SEAT.values()}
        models = {key: advisor.model_for(name) if name else None for key, name in known.items()}
        if any(model not in PROFILES for model in models.values()):
            _, definitions, templates, _ = advisor.context(draft)
            legal = [i for i, (_, team) in enumerate(templates) if not set(team) & draft.excluded]
            legal = legal or list(range(len(templates)))
            best = best_template(models.values(), [templates[i] for i in legal])
            index = max((legal[i] for i in best), key=lambda i: definitions[i]["memory_weight"] if definitions else 1.)
            remaining = list(templates[index][1])
            for model in models.values():
                if model in remaining:
                    remaining.remove(model)
            fillers = iter(n for n in (*remaining, *advisor.base, *PROFILES)
                           if n in PROFILES and n not in draft.excluded)
            for key, model in models.items():
                if model not in PROFILES:
                    models[key] = next(fillers)
        return known, models

    def snapshot(self,row,draft,slots,actor,evidence):
        advisor=self.draft_advisor
        gear={i-1:slots[f"ally-{seat}"].get("equipment") for i,seat in PICK_SEAT.items()}
        resolved=advisor.resolve(draft.ally,gear)
        fixed={PICK_SEAT[i]:w for i,w in zip((i for i,n in enumerate(draft.ally,1) if n),resolved)}
        used={w.key for w in resolved}
        units=[]
        names, models = self.enemy_models(slots, draft)
        readings = {(key,name):(tuple(slots[key]["speed_bounds"]), slots[key].get("speed_exact",False))
                    for key,name in names.items() if slots[key].get("speed_bounds") and not slots[key].get("conflict")}
        merge_speeds(slots, row.get("measured_speeds", ()), readings)
        speeds = {key:bounds for (key,_), (bounds,_) in readings.items()}
        evidence = dict(evidence)
        seen_states = {key:seat.get("observed_states",()) for key,seat in slots.items()
                       if seat.get("registered") and not seat.get("conflict") and seat.get("life")!="dead"}
        for key,labels in seen_states.items():
            if {"双封","缴械"}.intersection(labels):
                soul = evidence.get(key,(slots[key].get("equipment"),None))[0]
                evidence[key]=(None if soul=="无生效套装" else soul, True)
        for key in names:
            seat = slots[key]
            if key not in evidence and seat.get("equipment") and not seat.get("conflict"):
                observed = seat["equipment"]
                evidence[key] = (None, True) if observed == "无生效套装" else (observed, False)
        obs={}
        exact_panels={}
        approximate=False
        rank = "duel_celebrity" if draft.has_ban else "duel_2400"
        hp_scale = RANK_PROFILES[rank].max_hp
        for key in KEYS:
            side,number=key.split("-")
            i=int(number)
            s=slots[key]
            name=s.get("unit")
            if i==4 and not name and side=="ally":
                name=draft.commander
            soul=s.get("equipment")
            if key in models:
                model = models[key]
                seen_soul=evidence.get(key,(None,None))[0]
                approximate |= name != model or not s.get("identity") or seen_soul not in (*SOUL_IDS,SCATTER)
                bank = self.bank(name, model, seen_soul, speeds.get(key, (None, None)), hp_scale)
                # Build the visible root from the same legal loadouts sampled in every rollout.
                default = [particle for particle in bank if particle.soul == bank[0].soul]
                representative = sorted(default, key=lambda particle: particle.panel.speed)[len(default)//2]
                name, p, soul = model, representative.equipment_panel, representative.soul
            else:
                if i == 4 and not name:
                    name = "神乐"
                    approximate = True
                p=advisor.public_panel(name or "三尾狐")
            if side=="ally" and i!=4:
                item=fixed.get(i)
                if not item and name:
                    item=max((w for w in advisor.pool if w.species==name and w.key not in used),
                             key=lambda w:w.panel.speed,default=None)
                if item:
                    used.add(item.key)
                    name,p,soul=item.species,item.panel,item.soul or soul
                    matching=[w for w in advisor.pool if w.species==item.species and
                              (not s.get("equipment") or w.soul==s["equipment"])]
                    if (not item.key.startswith(("seen-","public-")) and not getattr(advisor,"fallback",False)
                            and s.get("identity") and not s.get("conflict") and item.species==s.get("unit")
                            and (len(matching)==1 and matching[0].key==item.key or item.key in draft.ally)):
                        exact_panels[key]=(item.species,item.panel,item.soul)
                    approximate |= (item.key.startswith("seen-") or len(matching)>1 and item.key not in draft.ally)
                else:
                    approximate=True
            if key == "ally-4" and name in PRESETS:
                equipped=None
                if key==actor:
                    equipped,_=live_paths(name,row,self.layouts.get(name,{}))
                p=equipped_panel(name)
                unit=commander_unit(name,side,key,equipped)
                approximate |= name in ("源博雅","八百比丘尼","藤原道长")
            elif name in registry.names:
                unit=combatant(name,p,side,key,soul)
            else:
                # Public base stats when available. Unknown kits contribute only a labeled basic.
                approximate=True
                unit=Unit(key,side,**asdict(p),species=name or "未识别",
                          unit_kind="onmyoji" if i==4 else "shikigami",
                          skills=(SingleHit("近似普攻",1.,0),))
            if key == actor:
                ruler_panel = p
            units.append(unit)
            obs[key]=dict(hp=vital(s, "hp")[0], shield=vital(s, "shield")[0],
                          observed_states=seen_states.get(key,()),
                          mirror_source=s.get("mirror_source"),mirror_turns=s.get("mirror_turns"),
                          dead=s.get("life")=="dead",sealed=evidence.get(key,(None,None))[1],
                          revivable=s.get("revivable",True),spring_spent=s.get("spring_spent",False),
                          dream_source=s.get("dream_source"),dream_charges=s.get("dream_charges"),
                          serpent_source=s.get("serpent_source"),serpent_turns=s.get("serpent_turns",2))
        # Unseen mid-battle seats need a neutral progress prior; starting all of them at
        # zero silently discards every push. A measured order overrides these positions.
        for unit in units:
            if unit.key != actor:
                obs[unit.key]["gauge"] = min(.95, unit.speed / ruler_panel.speed) if row.get("turn")==1 else .5
        order=rail_order(row.get("rail", ()), slots)
        order.pop(actor,None)
        # The nearest disk is observed ahead of even a fast unseen unit.
        # Do not infer that order when an unidentified disk was closer.
        if order:
            first=max(order,key=order.get)
            front=row.get("rail_front")
            if "rail_front" not in row and slots[first].get("unit")=="神乐":
                front=(first.split("-")[0],"神乐")
            if (front and tuple(front)==(first.split("-")[0],slots[first].get("unit"))
                    and list(order.values()).count(order[first])==1):
                order[first]=.985
        for key, progress in order.items():
            obs[key]["gauge"] = progress
        battle=Battle(units,rank=rank,rank_profiles=RANK_PROFILES,rng=Random(23))
        for side in row.get("gust_cooldown",()):
            key=side+"-4"
            if key in battle._units and battle._units[key].species=="神乐":
                battle._kit.cooldowns[key,"通灵·疾风"]=TimedValue("通灵·疾风",1)
        battle.observe_input_phase(actor,obs,row.get("orbs",{}),progress=row.get("orb_progress"),
                                   referee_laps=row.get("referee_laps"))
        for body in row.get("summons",()):
            key=body.get("owner")
            if (key in slots and key.startswith("enemy-") and not slots[key].get("conflict")
                    and slots[key].get("unit")==body.get("unit")==battle._units[key].species):
                battle._summons.observe_body(key,body.get("name"),body.get("hp"))
        # Remove the simulated opening grant, even on a zero or unread balance.
        # A real balance is a distinct reserve. Never rewrite ordinary fire.
        verified_wish = 0
        for key,unit in battle._units.items():
            if unit.side=="ally" and unit.species=="因幡辉夜姬":
                balance=row.get("wish_orbs")
                if (row.get("wish_owner")==key and type(balance) is int and
                        0<=balance<=8-row.get("orbs",{}).get("ally",8)
                        and battle._field.living(key)):
                    verified_wish=balance
                    battle._kit.reserves[key,"愿力"]=balance
                else:
                    battle._kit.reserves.pop((key,"愿力"),None)
        for key,seat in slots.items():
            if (seat.get("hannya_masks") and seat.get("life")!="dead" and not seat.get("conflict")
                    and battle._units[key].species=="御怨般若" and not (key==actor and row.get("hannya_ready"))):
                kit=battle._classic.by_key[key]
                kit.hate=9
                kit.active("积重难返",None)
                kit.masks=seat["hannya_masks"]
        active=battle._units[actor]
        if active.species=="御怨般若":
            # The observed turn may be much later than the simulated opening.
            # Do not replay the cleanse or advance for reaching nine stacks.
            kit=battle._classic.by_key[actor]
            if (row.get("hannya_ready") and 2 not in row.get("disabled_buttons",()) and not kit.masks):
                kit.hate=9
        if active.species=="藤原道长":
            ready=row.get("command_count") and "神鸟惊弦" in row.get("skill_paths",{})
            battle._kit.counters[actor,"律音"]=row.get("notes",3 if ready else 0)
        # Opening reserves are not proof of a remaining balance. Constrain only
        # the observed command, without rewriting future simulated resources.
        unavailable=set()
        if "ally" in row.get("orbs",{}):
            for skill in active.skills:
                cost,_,_=battle._kit.payment(active,skill)
                if cost>row["orbs"]["ally"]+verified_wish:
                    unavailable.add(skill.name)
        if row.get("disabled_buttons"):
            if actor=="ally-4" and active.species in PRESETS:
                buttons,_=live_paths(active.species,row,self.layouts.get(active.species,{}))
            else:
                buttons,_,_=skill_paths(active,{active.species:{**row.get("skill_paths",{}),
                                                               **self.layouts.get(active.species,{})}})
            unavailable.update(name for name,path in buttons.items()
                               if int(str(path).split("-")[0]) in row["disabled_buttons"])
        battle._open.unavailable=frozenset(unavailable)
        opening=[]
        for hit in row.get("opening_hits",()):
            own=exact_panels.get(hit[3])
            if not own or own[0]!=hit[4] or slots.get(hit[1],{}).get("conflict"):
                continue
            if not hit[5] and own[2] in {"狂骨","破势","心眼","网切","针女","海月火玉","鸣屋","隐念","伤魂鸟"}:
                continue
            opening.append((tuple(hit),own[1]))
        inference=self.beliefs(names,ruler_panel,evidence,row.get("match_id"),models=models,speeds=speeds,
                               hp_scale=hp_scale,hp_hits=row.get("hp_hits",()),opening=tuple(opening))
        return battle,inference,approximate or "ally" not in row.get("orbs",{})

    def advise(self,row,draft,slots,actor,evidence,seed=41,*,deadline=None,cancelled=None):
        start = monotonic()
        deadline = min(start+6.35, deadline) if deadline is not None else start+2.85
        if not actor or slots[actor].get("life")=="dead":
            return None
        owner=slots[actor].get("unit")
        commander=actor=="ally-4" and owner in PRESETS
        if not commander and owner not in registry.names:
            return None
        battle,belief,approx=self.snapshot(row,draft,slots,actor,evidence)
        options=legal_actions(battle)
        if not options:
            return None
        actor_unit=battle._units[actor]
        layout={actor_unit.species:{**row.get("skill_paths",{}),**self.layouts.get(actor_unit.species,{})}}
        note=None
        if commander:
            paths,count=live_paths(owner,row,self.layouts.get(owner,{}))
            enabled={paths.get(o.skill_name) for o in options}
            locked=[i for i in range(1,count+1) if str(i) not in enabled]
            if not row.get("command_count"):
                note="按佩戴预设推演，请核对技能是否亮起"
            elif owner=="藤原道长":
                note="律音按技能亮起估算"
            elif owner in ("源博雅","八百比丘尼"):
                note="技能效果为简化估算"
        else:
            paths,count,locked=skill_paths(actor_unit,layout)
            enabled={str(paths.get(o.skill_name,"")).split("-")[0] for o in options}
            locked=sorted(set(locked).union(row.get("disabled_buttons",()),
                                            (i for i in range(1,count+1) if str(i) not in enabled)))
            if owner=="御怨般若":
                note=("封印结界可用 · 无需点选" if "2" in enabled else
                      "二技能已锁" if 2 in locked and 2 in row.get("disabled_buttons",()) else
                      "未确认二技能亮起，暂不计入")
        budget, depth = (80, 16)
        if self.fast:
            budget, depth = 32, 8
        elif row.get("quick_input"):
            budget, depth = 80, 12
        elif commander:
            budget, depth = 192, 16
        elif deadline - start > 3.:
            budget, depth = 512, 20
        # A normal small search already reserves target draws by count in
        # _live_decision. A second, wall-clock split can freeze two identical
        # inputs on different sample prefixes under load. Preserve the soft
        # split for urgent input and the larger time-limited searches. The
        # per-rollout cancellation and hard deadline always remain in force.
        select_until = start + (deadline - start) * .38
        selection_stop = None
        if budget > 128 or deadline-start < 2.8 or self.fast or row.get("quick_input"):
            selection_stop = lambda: monotonic() >= select_until
        report=evaluate_actions(battle,belief,total_rollouts=max(budget,len(options)),max_turns=depth,
                                seed=seed_for(seed,str((row.get("match_id"),row.get("turn"),actor))),
                                paired=True, live_targets={k for k,s in slots.items() if seat_name(s)},
                                forecast_moves=row.get("forecast_moves",()),
                                forecast_stop=lambda: monotonic() >= start + (deadline-start)*.68,
                                selection_stop=selection_stop,
                                stop=lambda: monotonic() >= deadline or (cancelled and cancelled()))
        choices=battle_choices(report,slots,paths)
        if choices and choices[0]["skill"]=="心净明":
            target=slots.get(choices[0]["target_key"],{})
            if target.get("dream_charges"):
                note="优先拉已入梦的队友，趁减耗生效出手"
            elif target.get("unit")=="神无月":
                note=("拉神无月提前出手，注意现有入梦持续时间" if any(s.get("dream_charges") for s in slots.values())
                      else "拉神无月争取开幻境、给输出减耗")
            else:
                note="缩短减益，未缩短时可拉满行动条"
        if choices and choices[0]["skill"]=="息吹":
            note="复活全部凝结队友，点选者拉条 100%"
            if slots[choices[0]["target_key"]].get("revivable") is None:
                note+="。仅点有凝结标记的队友"
        if choices and choices[0]["skill"]=="占卜之印":
            note="切换至复活印，复活时机为近似估算"
        self_casts={skill.name for skill in actor_unit.skills if (skill.selection_scope or skill.scope)=="self"}
        for choice in choices:
            key=choice["target_key"]
            if key is not None and key not in KEYS:
                unit=battle._units[key]
                side="敌方" if unit.side!=actor_unit.side else "我方"
                choice["extra_target"]=f"{side}召唤物·{unit.species}"
            if choice["skill"] in self_casts and choice["target_key"]==actor:
                choice["target_self"]=True
                choice["observed_target"]=slots[actor].get("unit")
        # Retain the frozen observation with this particular recommendation,
        # independently of any later correction or training example.
        shields={k:dict(ratio=value,source=source) for k,s in slots.items()
                 for value,source in (vital(s,"shield"),) if value is not None}
        diagnostics=dict(actor_slot=actor,wish_orbs=row.get("wish_orbs"),orbs=dict(row.get("orbs",{})),shields=shields,
                         panel_updates=self.opening_checks,
                         unmodeled_gear={k:v[0] for k,v in evidence.items() if v[0] and v[0] not in (*SOUL_IDS,SCATTER)},
                         summons=row.get("summons",()),equipment={k:v.get("equipment") for k,v in slots.items()
                                                                  if v.get("equipment") and not v.get("conflict")},
                         skill_comparison=getattr(report,"skill_comparison",()),
                         rail=[{k:p.get(k) for k in ("unit","side","y")} for p in row.get("rail",())],
                         models={k:dict(seen=s.get("unit"),model=battle._units[k].species)
                                 for k,s in slots.items() if s.get("unit") and k in battle._units
                                 and s["unit"]!=battle._units[k].species},
                         disabled=sorted(row.get("disabled_buttons",())),
                         candidates=[dict(slot=c["target_key"],unit=c.get("observed_target"),
                                          value=round(c["score"],5),samples=c["samples"])
                                     for choice in choices for c in choice.get("tied_candidates", (choice,))])
        if owner=="御怨般若":
            diagnostics["seal_ready"]=row.get("hannya_ready")
        if report.tied_targets:
            diagnostics["tied_targets"] = report.tied_targets
        if (("rail_front" not in row or (row["rail_front"] or (None,None))[1]=="神乐")
                and any(p.get("unit")=="神乐" for p in row.get("rail",()))):
            reply=gust_risk(battle)
            if reply:
                caster,partner=reply
                side=battle._units[caster].side
                model=battle._units[partner].species
                if (slots.get(caster,{}).get("unit")=="神乐" and
                        any(p.get("unit")=="神乐" and p.get("side")==side for p in row["rail"])
                        and seat_name(slots.get(partner,{}))==model):
                    diagnostics["gust"]=dict(side=side,slot=partner,unit=model)
                    warning=("敌方" if side=="enemy" else "我方")+"神乐可能疾风 → "+model
                    note=" · ".join(filter(None,(note,warning)))
        return dict(actor=actor,unit=battle._units[actor].species,choices=choices,command_note=note,
                    diagnostics=diagnostics,
                    legal_skills=list(dict.fromkeys(o.skill_name for o in options)),
                    forecast_confirmed=report.forecast_confirmed,
                    count=count,locked=locked,approximate=approx,rollouts=report.total_rollouts,depth=depth,
                    speed_conflicts=self.speed_conflicts,
                    enemy_hp=dict(Counter(vital(s,"hp")[1] or "未知" for k,s in slots.items()
                                          if k.startswith("enemy-") and k!="enemy-4" and s.get("life")!="dead")),
                    missing_enemies=any(not s.get("identity") or not s.get("unit") or s.get("conflict")
                                        or s["unit"] not in registry.names for k,s in slots.items() if k.startswith("enemy-") and k!="enemy-4"))
