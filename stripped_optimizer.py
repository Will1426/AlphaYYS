"""Allocate one physical inventory, then compare legal registered lineups on the same opponents."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
import json
from math import log, sqrt
from pathlib import Path
from time import perf_counter

from ladder_profiles import PROFILES
from calculator_prefix import MetricIndex
from calculator_search import main_stat
from inventory_plans import PLAN_NAME, audit_instances
from match_loadouts import GuideTeam, snapshot_account
from match_learner import Experience, MatchMemory
from match_sim import Lineup, _cell, seed_for
from optimizer_crit import DAMAGE, crit_rule
from optimizer_inventory import load_inventory, readonly, validate_six
from optimizer_report import weighted_metric
from soul_inference import catalog_panel

CORE = ("鬼王酒吞童子","禅心云外镜","神无月","封阳君","神启荒")
INITIATIVE = ("妖琴师","阎魔","卑弥呼","鬼王酒吞童子","帝释天","封阳君","禅心云外镜","神无月")
CONTROL = ("封阳君","般若","伊邪那美","帝释天","彼岸花","龙珏","葛叶","寻森小鹿男","稻荷神御馔津","言灵")
ENMA_MAINS = (None, "effect_hit", None)
FAST = ("妖琴师","阎魔","卑弥呼","鬼王酒吞童子","空相面灵气","大夜摩天阎魔","镰鼬")
SPECIFIC = {"鬼王酒吞童子":("火灵","招财猫"),"禅心云外镜":("油赤子","共潜"),"神无月":("轮入道","共潜"),
            "神启荒":("地藏像","伤魂鸟"),"独眼小僧":("薙魂",),"封阳君":("魅妖","钟灵"),
            "白藏主":("薙魂","蚌精"),"梦山白藏主":("蚌精","地藏像"),"泷":("蚌精","薙魂"),
            "祸津神":("蚌精","地藏像"),"入内雀":("共潜","薙魂"),"流光追月神":("火灵","招财猫"),
            "渺念萤草":("伤魂鸟","地藏像"),"骁浪荒川之主":("薙魂","伤魂鸟"),"蝉冰雪女":("青女房","蚌精"),
            "不知火":("地藏像","蚌精"),"因幡辉夜姬":("蚌精","火灵"),"荒骷髅":("薙魂","地藏像")}
LABELS={"fast":"抢先手／供火","control":"控制／反制","damage":"输出／收割","support":"保护／续航"}
POLICIES=("优先保留已穿","先手优先重配","核心优先重配","全队开放散搭","主力与摇摆先取")


def role(name):
    if name in PROFILES:
        return PROFILES[name].role
    return "fast" if name in FAST else "control" if name in CONTROL else "damage" if name in DAMAGE else "support"


def priority(name, core_first=False):
    names=(CORE+INITIATIVE) if core_first else (INITIATIVE+CORE)
    return names.index(name) if name in names else len(names)+(0 if role(name)=="control" else 1)


def checked_archive(file,inv,inventory,account):
    if not file or not Path(file).is_file():
        return []
    old=json.loads(Path(file).read_text("utf-8-sig"))
    if old["account"]!=account:raise ValueError("旧方案与新快照不是同一库存账号")
    with readonly(inventory) as db:
        signatures={}
        for key,kind,stat,unit,v in db.execute(
                "SELECT soul_key,kind,stat_type,unit,value FROM soul_stat WHERE account_key=? ORDER BY soul_key,source_ordinal",(account,)):
            signatures.setdefault(key,[]).append([kind,stat,unit,str(v)])
        owners=dict(db.execute("SELECT hero_key,catalog_name FROM hero_instance WHERE account_key=?",(account,)))
        items={k:(name or code,slot,stars,level) for k,name,code,slot,stars,level in db.execute(
            "SELECT soul_key,catalog_name,set_code,slot,stars,level FROM soul WHERE account_key=?",(account,))}
    used=set()
    for card in old["cards"]:
        if owners.get(card["hero_key"])!=card["species"]:raise ValueError("旧方案实例不匹配")
        if sorted(p["slot"] for p in card["pieces"])!=list(range(1,7)):raise ValueError("旧方案槽位不完整")
        for p in card["pieces"]:
            k=p["key"]
            if k in used or items.get(k)!=(p["name"],p["slot"],p["stars"],p["level"]) or signatures.get(k)!=p["lines"]:
                raise ValueError(f"旧 #{card['number']:02d} 的 {p['slot']} 号位签名已变更；保留原备份并核对")
            used.add(k)
    return old["cards"]


def specifications(name,variant,copy):
    kind=role(name)
    sets=SPECIFIC.get(name,{"damage":("隐念","破势"),"control":("钟灵","魅妖"),
                           "support":("招财猫","薙魂"),"fast":("招财猫","火灵")}[kind])
    profile = PROFILES.get(name)
    if profile:
        sets = profile.sets
    if copy>0:sets=tuple(reversed(sets))
    if variant==3 or name=="妖琴师" or (variant==1 and name in ("阎魔","卑弥呼")):
        sets=(*sets,None)
    if kind=="fast":
        patterns=list(product(("speed",),("hp_rate","effect_hit","effect_resist"),("hp_rate","defense_rate")))
        metrics=(3,6) if name=="阎魔" else (3,)
    elif kind=="control":
        patterns=list(product(("speed",),("effect_hit",),("hp_rate","defense_rate")))
        metrics=(3,6,0)
    elif kind=="damage":
        patterns=list(product(("attack_rate","speed"),("attack_rate",),("crit_rate","crit_damage")))
        metrics=(5,4,3)
    else:
        patterns=list(product(("speed","hp_rate"),("hp_rate","effect_resist"),("hp_rate","defense_rate")))
        metrics=(0,3,2)
        if name=="因幡辉夜姬":
            patterns += [("speed","hp_rate","crit_damage"),("hp_rate","hp_rate","crit_damage")]
            metrics=(*metrics,5)
    if name in {"泷","入内雀","云间不见岳","蝉冰雪女"}:
        patterns += list(product(("speed","defense_rate"), ("defense_rate",), ("defense_rate","crit_rate")))
        metrics = tuple(dict.fromkeys((*metrics,2)))
    rule = crit_rule(name)
    if rule.minimum and kind != "damage":
        # Keep the speed and slot-four utility mains when adding personal damage.
        patterns = list(dict.fromkeys([*patterns, *((two,four,"crit_rate") for two,four,_ in patterns)]))
        metrics = tuple(dict.fromkeys((*metrics,4,5)))
    if kind == "damage":
        metrics = (5,3) if rule.guaranteed else (5,4,3)
    if profile:
        patterns = [profile.mains]
        if rule.minimum and profile.mains[-1] != 'crit_rate':
            patterns.append((*profile.mains[:2], 'crit_rate'))
    if name == '季':
        metrics = (5,1,3)
    return kind,sets,patterns,metrics


def utility(name,p,variant):
    bulk=log(p.hp*(300+p.defense))
    speed=p.speed
    kind=role(name)
    if kind=="fast":
        return speed/10 + .16*bulk + (.9 if name=="阎魔" else .1)*log(1+p.effect_hit)
    if kind=="control":
        desired=241 if variant!=1 else 253
        return 1.25*log(1+p.effect_hit)+.7*bulk+.029*min(speed,desired)+.003*speed
    if kind=="damage":
        if name == '季':
            return log(p.attack * (1+max(0.,p.crit_damage-1.5))) + .28*bulk + .008*min(speed,145)
        effective = crit_rule(name).effective(p.crit)
        return log(p.attack*(1+effective*(p.crit_damage-1)))+.28*bulk+.008*min(speed,145)+.55*effective
    desired={"神无月":248,"禅心云外镜":247,"独眼小僧":150,"荒骷髅":190}.get(name,204)
    return bulk+.021*min(speed,desired)+.12*log(1+p.effect_resist)+(.7*log(p.crit_damage) if name=="因幡辉夜姬" else 0)


def allocate(inv,audit,old,variant,first_keys=(),*,only=None,unique_first=False,
             equip_order=None,overrides=None):
    """Select against the full remaining UI pool. Reservations only veto a candidate kit."""
    overrides = overrides or {}
    available={g.key:g for g in inv.items if g.stars==6 and g.level==15 and not g.garbage}
    heroes={h.key:h for h in inv.pool}
    old_no={c["hero_key"]:c["number"] for c in old}
    choices={}
    if variant==0:
        for c in old:
            k=c["hero_key"]
            keys=[g["key"] for g in c["pieces"]]
            if c["worn_now"] and k in audit and len(keys)==6 and all(i in available for i in keys):
                kit = tuple(available[i] for i in keys)
                if heroes[k].species == "阎魔" and main_stat(next(g for g in kit if g.slot == 4)) != "effect_hit":
                    continue
                if crit_rule(heroes[k].species).meets(inv.bases[k].panel(kit,inv.bonuses).crit):
                    choices[k]=(kit,None)
                    for i in keys:
                        del available[i]
    keys=sorted((k for k in audit if k not in choices and (only is None or k in only)),
                key=lambda k:(0 if k in first_keys[:5] else 1 if k in first_keys else 2,bool(first_keys) and heroes[k].species=="铁鼠",priority(heroes[k].species,variant==2),old_no.get(k,999),heroes[k].species,k))
    if equip_order is not None:
        if len(set(equip_order)) != len(keys) or set(equip_order) != set(keys):
            raise ValueError("配装顺序必须完整且每个实例只出现一次")
        keys=list(equip_order)
    else:
        # Within the same priority, assign scarce pieces to the most developed copy.
        keys.sort(key=lambda k:(0 if k in first_keys[:5] else 1 if k in first_keys else 2,
                                priority(heroes[k].species,variant==2),heroes[k].species,
                                tuple(-(v or 0) for v in audit[k].get("levels",())),old_no.get(k,999)))
    enma=next((k for k in keys if heroes[k].species=="阎魔"),None)
    reserved=set()
    if enma and equip_order is not None and overrides.get("阎魔",{}).get("set") in (None,"散件"):
        first=MetricIndex(inv.bases[enma],available.values(),inv.bonuses)
        fastest=first.best(3,ENMA_MAINS,secondary=(0,0,0,0,0,0,1,0))
        if fastest:
            reserved={g.key for g in fastest[0]}
    counts=Counter(heroes[k].species for k in choices)
    for key in keys:
        name=heroes[key].species
        kind,sets,patterns,metrics=specifications(name,variant,counts[name])
        counts[name]+=1
        settings=overrides.get(name,{})
        requested=settings.get("set")
        if name=="阎魔":
            sets=(None,) if requested in (None,"散件") else (requested,)
            patterns=[ENMA_MAINS]
            metrics=(3,)
        elif requested:
            sets=(None,) if requested=="散件" else (requested,)
        base=inv.bases[key]
        ix=MetricIndex(base,available.values(),inv.bonuses)
        best=None
        finalists=[]
        rule = crit_rule(name)
        secondary=(.0001,.0001,.002,.016,0. if rule.guaranteed else .006,.003,.009,.003)
        if key==enma:
            reserved.clear()
            secondary=(0,0,0,0,0,0,1,0)
        def permitted(kit):
            if name == "阎魔" and main_stat(kit[3]) != "effect_hit":
                return False
            if any(g.key in reserved for g in kit):
                return False
            actual=Counter(g.name for g in kit)
            if requested=="散件" and any(n in inv.bonuses and count>=4 for n,count in actual.items()):
                return False
            if requested and requested!="散件" and actual[requested]<4:
                return False
            return base.panel(kit,inv.bonuses).speed >= settings.get("min_speed",0)
        for four,pattern,d in product(sets,patterns,metrics):
            # A two-piece UI filter can expose a higher-damage full-crit outfit.
            # The unrestricted branch always includes boss singles and mixed sets.
            pairs=(None,"暴击","攻击加成","暴击伤害") if rule.minimum and four else (None,)
            if four and (reserved or name in ("封阳君","彼岸花") or requested or settings.get("min_speed")):
                pairs=tuple(dict.fromkeys((*pairs,"效果命中","效果抵抗","生命加成","防御加成","暴击")))
            for pair in pairs:
                found=ix.best(d,pattern,four,secondary=secondary,pair=pair)
                if not found:continue
                kit,_=found
                if not permitted(kit):continue
                p=base.panel(kit,inv.bonuses)
                if not rule.meets(p.crit):
                    continue
                v=p.speed if name=="阎魔" else utility(name,p,variant)
                if name in ("封阳君","彼岸花") and kind=="control":
                    v+=min(0.,p.speed-235)*.35 + .025*min(p.speed,252)+.75*log(1+p.effect_hit)
                if unique_first:finalists.append((v,kit,d))
                if best is None or v>best[0]:
                    best=v,kit,d
        if best is None and rule.minimum:
            # Exact maximum over the remaining six slots. An inventory shortfall
            # is exposed with its real value by the calculator and report.
            found=ix.best(4,(None,None,None),secondary=secondary)
            if found and permitted(found[0]):
                kit,_=found
                best=utility(name,base.panel(kit,inv.bonuses),variant),kit,4
        if best is None:
            # An account can have six useful pieces without any preferred four-piece set.
            allowed_set=requested if requested and requested!="散件" else None
            fallback = patterns if name == "阎魔" else (*patterns, (None,None,None))
            for pattern,metric in product(fallback,metrics):
                found=ix.best(metric,pattern,allowed_set,secondary=secondary)
                if found and permitted(found[0]):
                    kit,_=found
                    candidate=utility(name,base.panel(kit,inv.bonuses),variant),kit,metric
                    if unique_first:finalists.append(candidate)
                    if best is None or candidate[0]>best[0]:best=candidate
        if best is None:
            required = "四号位效果命中、" if name == "阎魔" else ""
            raise ValueError(f"{name} 在当前未装备池无法满足{required}套装、速度或预留条件")
        if unique_first:
            from calculator_search import target_sets
            from calculator_prefix import certify
            seen=set()
            for candidate in sorted([best,*finalists],key=lambda v:-v[0]):
                value,six,metric=candidate
                signature=(tuple(g.key for g in six),metric)
                if signature in seen:continue
                seen.add(signature)
                four,_,pair=target_sets(six,inv.bonuses)
                proof=certify(ix,six,metric,four,pair=pair,require_unique=True)
                if proof.get('cutoff_independent'):
                    best=candidate
                    break
            else:
                raise ValueError(f'{name} 的目标配装未通过预筛唯一最高核验')
        choices[key]=best[1:]
        for g in best[1]:del available[g.key]
    pool={}
    for k,(kit,d) in choices.items():
        validate_six(kit)
        soul=next((n for n,v in Counter(g.name for g in kit).items() if v>=4 and n in inv.bonuses),"散件")
        pool[k]=replace(heroes[k],soul=soul,panel=inv.bases[k].panel(kit,inv.bonuses))
    return choices,pool


def roster_cases(pools,start_variant=0):
    cases=[]
    for variant,pool in enumerate(pools,start_variant):
        if len(pool)<5:
            raise ValueError("六人斗技阵容需要五个不同的式神实例")
        chosen=[]
        for preferred in CORE:
            candidates=[h for h in pool.values() if h not in chosen]
            hero=max(candidates,key=lambda h:(h.species==preferred,
                     h.species not in CORE or h.species in CORE[:len(chosen)],
                     role(h.species)==role(preferred),utility(h.species,h.panel,variant)))
            chosen.append(hero)
        base=tuple(chosen)
        cases.append((variant,Lineup(base,"神乐","基准")))
        for h in pool.values():
            if h in base:continue
            kind=role(h.species)
            slots={"fast":(0,3),"control":(3,4),"damage":(3,4),"support":(1,2)}[kind]
            for slot in slots:
                heroes=(*base[:slot],h,*base[slot+1:])
                cases.append((variant,Lineup(heroes,"神乐",f"{base[slot].species} → {h.label}")))
    return cases


def measured_cell(job):
    try:
        return _cell(job)
    except ValueError as error:
        trace=error.__traceback__
        while trace:
            battle=trace.tb_frame.f_locals.get("battle")
            if battle is not None and hasattr(battle,"_units"):
                actor=battle._units.get(battle.next_actor)
                detail=(actor.species if actor else "结算",[(u.species,battle._field.living(k),k in battle._field.untargetable) for k,u in battle._units.items()])
                break
            trace=trace.tb_next
        else:detail=()
        return job[0],job[1],{"unavailable":str(error),"detail":str(detail)},(),(),0.


def evaluate_cases(cases, guides, commander, n, seed, workers, turns):
    jobs=((i,j,row.units(commander),guide,n,seed_for(seed,guide.guide_id),turns,"duel_2400",None)
          for i,(_,row) in enumerate(cases) for j,guide in enumerate(guides))
    results=[{} for _ in cases]
    from contextlib import nullcontext
    total=len(cases)*len(guides)
    with (ProcessPoolExecutor(max_workers=workers) if workers>1 else nullcontext()) as executor:
        cells=executor.map(measured_cell,jobs,chunksize=3) if executor else map(measured_cell,jobs)
        for done,(i,j,stats,*_) in enumerate(cells,1):
            results[i][guides[j].guide_id]=stats
            if total and (done%max(1,total//8)==0 or done==total):
                print(f"对位复测 {done}/{total} 格",flush=True)
    return results


def opening_shortlists(cases, scores, *, limit=4, weights=None):
    """Distinct finalist teams, with three nearby alternative species measured in the same allocation."""
    def rank(i):
        return weighted_metric(scores[i], "expected_score", weights or {})
    ranked = sorted((i for i,(policy,_) in enumerate(cases)
                     if policy and all("expected_score" in r for r in scores[i].values())), key=rank, reverse=True)
    seen = set()
    for i in ranked:
        policy, team = cases[i]
        main = tuple(h.key for h in team.heroes)
        identity = frozenset(main)
        if identity in seen:
            continue
        seen.add(identity)
        neighbours = [j for j in ranked if cases[j][0] == policy and j != i]
        neighbours.sort(key=lambda j: sum(h.key not in identity for h in cases[j][1].heroes))
        names = {h.species for h in team.heroes}
        alternatives = {}
        for j in neighbours:
            other = cases[j][1]
            for seat, h in enumerate(other.heroes):
                if h.species not in names and len(alternatives) < 3:
                    alternatives[h.key] = seat
                    names.add(h.species)
        yield policy, main, alternatives
        if len(seen) >= limit:
            break


def equipment_baseline(db, account):
    rows = db.execute("""SELECT e.hero_key,h.catalog_name,e.slot,e.soul_key
                         FROM equipment e JOIN hero_instance h USING(account_key,hero_key)
                         WHERE e.account_key=? ORDER BY h.catalog_name,e.hero_key,e.slot""", (account,))
    cards = {}
    for key, name, slot, piece in rows:
        card = cards.setdefault(key, dict(number=len(cards)+1, hero_key=key, species=name or "未知式神",
                                          worn_now=True, pieces=[]))
        card["pieces"].append(dict(key=piece, slot=slot))
    return list(cards.values())


def stripped_baseline(folder, archive, inv, inventory, account, stamp):
    if archive:
        return checked_archive(archive, inv, inventory, account)
    for backup in sorted(folder.glob("before-stripped-import-*/old-cards.json"), reverse=True):
        try:
            return checked_archive(backup, inv, inventory, account)
        except (ValueError, KeyError):
            continue
    plan_file = folder / PLAN_NAME
    if plan_file.is_file():
        plan = json.loads(plan_file.read_text("utf-8-sig"))
        if plan.get("account")==account and plan.get("snapshot")==stamp:
            # A plan on disk alone is no observation that the items are actually worn.
            return [dict(number=n, hero_key=r["hero"], species=r["species"], worn_now=False,
                         pieces=[dict(key=k) for k in r["pieces"]])
                    for n,r in enumerate(plan["outfits"],1)]
    return []


def run(inventory,catalog,opponents,folder,*,archive=None,account=None,workers=6,rollouts=100,
        screen=6,seed=0,turns=80,memory=None,baseline_folder=None,checkpoint=None,overrides=None):
    folder=Path(folder)
    league=json.loads(Path(opponents).read_text('utf-8-sig'))['opponents']
    if any(d['id']=='dragon-masakado' for d in league):
        from ladder_optimizer import run_blank
        return run_blank(inventory,catalog,opponents,folder,account=account,workers=workers,rollouts=rollouts,
                         screen=screen,seed=seed,turns=turns,memory=memory,checkpoint=checkpoint,overrides=overrides)
    inv=load_inventory(inventory,catalog,account,registered_only=True)
    with readonly(inventory) as db:
        account=snapshot_account(db,account)
        stamp=db.execute("SELECT selected_data_sha256 FROM inventory_snapshot WHERE account_key=?",(account,)).fetchone()[0]
        worn=equipment_baseline(db,account)
    old=worn or stripped_baseline(Path(baseline_folder or folder),archive,inv,inventory,account,stamp)
    audit,others=audit_instances(inventory,catalog,account)
    if len(audit)<5:
        raise ValueError("参与全队重配需要至少五个已注册的六星满级觉醒式神实例")
    trainees,_=audit_instances(inventory,catalog,account,development=True)
    start=perf_counter()
    packs,pools=[],[]
    for v in range(len(POLICIES)-1):
        kits,roster=allocate(inv,audit,old,v)
        packs.append(kits)
        pools.append(roster)
        print(f"{POLICIES[v]}：{len(kits)} 套已分配",flush=True)
    math_time=perf_counter()-start
    experience=Experience(MatchMemory(memory or Path(inventory).with_name("match_memory.sqlite")).rows())
    defs=experience.profiles(json.loads(Path(opponents).read_text("utf-8-sig"))["opponents"],catalog)
    weights={d["id"]:d["memory_weight"] for d in defs}
    if not defs or len(weights)!=len(defs):
        raise ValueError("缺少可用于重配的对手，或对手标识重复")
    guides=[GuideTeam(d,catalog) for d in defs]
    for guide,definition in zip(guides,defs):
        guide.guide_id=definition["id"]
    commander=catalog_panel("神乐",catalog)
    cases=roster_cases(pools)
    print(f"初筛 {len(cases)} 阵容 × {len(guides)} 对手 × {screen} 局",flush=True)
    sample=evaluate_cases(cases,guides,commander,screen,seed,workers,turns)
    def score(row):return -1. if any("unavailable" in s for s in row.values()) else weighted_metric(row,"expected_score",weights)
    free_rows=sorted((i for i,(v,_) in enumerate(cases) if v>0),key=lambda i:-score(sample[i]))
    favorite=cases[free_rows[0]][1]
    starter_keys=[h.key for h in favorite.heroes]
    first_keys=list(starter_keys)
    first_species={h.species for h in favorite.heroes}
    for i in free_rows:
        for h in cases[i][1].heroes:
            if h.species not in first_species and len(first_keys)<8:
                first_keys.append(h.key)
                first_species.add(h.species)
        if len(first_keys)>=8:break
    mark=perf_counter()
    v=len(packs)
    fresh_kits,fresh_pool=allocate(inv,audit,old,v,first_keys)
    math_time+=perf_counter()-mark
    packs.append(fresh_kits)
    pools.append(fresh_pool)
    focus=roster_cases([fresh_pool],v)
    focus.append((v,Lineup(tuple(fresh_pool[k] for k in starter_keys),"神乐","主力先取")))
    cases.extend(focus)
    sample.extend(evaluate_cases(focus,guides,commander,screen,seed,workers,turns))
    errors=[(i,k,s) for i,row in enumerate(sample) for k,s in row.items() if "unavailable" in s]
    if errors:print("未完成的初筛格数",len(errors),"首例",errors[0],flush=True)
    finals=[]
    for v in range(len(packs)):
        ids=[i for i,(n,_) in enumerate(cases) if n==v]
        favorites=sorted(ids,key=lambda i:-score(sample[i]))[:5]
        finals.extend(dict.fromkeys([ids[0],*favorites]))
    combos=[]
    for v in range(len(packs)):
        leaders=[cases[i][1] for i in finals if cases[i][0]==v]
        baseline=leaders[0].heroes
        pairs=set()
        for a in leaders[1:]:
            for b in leaders[1:]:
                group=tuple(x if x!=z else y for x,y,z in zip(a.heroes,b.heroes,baseline))
                keys=tuple(h.key for h in group)
                if len(set(keys))==5 and group not in (a.heroes,b.heroes) and keys not in pairs:
                    pairs.add(keys)
                    combos.append((v,Lineup(group,"神乐","双位调整")))
    qualified=[cases[i] for i in finals]+combos
    print(f"复测 {len(qualified)} 阵容 × {len(guides)} 对手 × {rollouts} 局",flush=True)
    scores=evaluate_cases(qualified,guides,commander,rollouts,seed+1,workers,turns)
    policies=list(POLICIES)
    opening={}
    opening_roots=set()
    for base_policy,main,flex in list(opening_shortlists(qualified,scores,weights=weights)):
        order=(*main,*flex)
        mark=perf_counter()
        trial_kits,trial=allocate(inv,audit,old,base_policy,order,only=set(order))
        math_time+=perf_counter()-mark
        policy=len(policies)
        policies.append("首发五只先穿 "+str(len(opening)+1))
        opening[policy]=(base_policy,order,trial_kits)
        starters=tuple(trial[k] for k in main)
        batch=[(policy,Lineup(starters,"神乐","首发先穿"))]
        for key,seat in flex.items():
            replacement=(*starters[:seat],trial[key],*starters[seat+1:])
            batch.append((policy,Lineup(replacement,"神乐",f"{starters[seat].species} → {trial[key].species}")))
        opening_roots.add(len(qualified))
        qualified.extend(batch)
        print(f"{policies[policy]}：复测 {len(batch)} 阵容 × {len(guides)} 对手 × {rollouts} 局",flush=True)
        scores.extend(evaluate_cases(batch,guides,commander,rollouts,seed+1,workers,turns))
    complete=[i for i,(v,_) in enumerate(qualified)
              if (v>0 or worn) and (v not in opening or i in opening_roots) and score(scores[i])>=0]
    if not complete:
        raise ValueError("没有完成全部对手复测的候选阵容")
    winner=max(complete,key=lambda i:(score(scores[i]),bool(worn) and qualified[i][0]==0,
                                      i in opening_roots,qualified[i][0]==len(POLICIES)-1))
    v,lineup=qualified[winner]
    flex_order=()
    if v in opening:
        base_policy,order,trial_kits=opening[v]
        mark=perf_counter()
        kits,pool=allocate(inv,audit,old,base_policy,order)
        math_time+=perf_counter()-mark
        if any(kits[k]!=sample_kit for k,sample_kit in trial_kits.items()):
            raise ValueError("扩展备用队时改变了已复测首发或摇摆位的六件御魂")
        flex_order=order[5:]
    else:
        kits,pool=packs[v],pools[v]
    data=dict(trainees=trainees,seed=seed,screen=screen,n=rollouts,turns=turns,math_seconds=math_time,
              sim_seconds=perf_counter()-start-math_time,definitions=defs,qualified=qualified,
              scores=scores,winner=winner,cases=cases,sample=sample,policies=policies,flex_order=flex_order,
              opening_verified=v in opening,physical_baseline=bool(worn),memory_games=len(experience.rows),weights=weights)
    from stripped_report import publish
    publish(folder,inventory,account,stamp,inv,audit,others,old,kits,pool,v,lineup,data)
    return folder
