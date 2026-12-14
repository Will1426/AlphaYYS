"""Blank inventory planning and paired, matchup-specific recall. Private results only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from hashlib import sha256
from random import Random
from statistics import fmean
import json

from inventory_plans import audit_instances
from ladder_profiles import PROFILES
from ladder_recall import eligible_instances
from match_loadouts import GuideTeam, combatant, snapshot_account
from match_learner import Experience, MatchMemory
from match_sim import play_match, seed_for
from optimizer_inventory import load_inventory, readonly
from policy_weights import load_weights
from soul_inference import PRIVATE_DB, PUBLIC_DB, catalog_panel
from stripped_optimizer import CORE, allocate, equipment_baseline


def benchmarks(pool, definitions, catalog, *, n, seed, workers, candidates=None, base=CORE, single_bans=True, cache=None, fixed_keys=None):
    """Single bans outside the five fixed allies leave the same four-ally match intact.
    A banned opponent cannot reveal that lineup. Filter its scenario at lookup time.
    """
    preferred = []
    if fixed_keys is not None:
        if len(fixed_keys) != 5 or len(set(fixed_keys)) != 5:
            raise ValueError("固定阵容须有五个不同实例")
        preferred = [pool[k] for k in fixed_keys]
    else:
        for name in base:
            matches = [w for w in pool.values() if w.species == name and w not in preferred]
            if matches:
                preferred.append(max(matches, key=lambda w: w.panel.speed))
    eligible = list(pool.values())
    replacements = [w for w in eligible if w not in preferred]
    replacements.sort(key=lambda w:(PROFILES[w.species].role!='support',-w.panel.speed))
    slots = preferred+replacements
    scenarios = []
    for definition in definitions:
        enemies = tuple(s['name'] for s in definition['seats'])
        for ban in ((None,*dict.fromkeys(w.species for w in preferred)) if single_bans else (None,)):
            if ban in enemies:continue
            available=[w for w in slots if w.species!=ban]
            if len(available)<5:continue
            core=available[:5]
            provider_key=None
            if ban=="神无月" and any(w.species==ban for w in preferred):
                from ladder_recall import orb_provider
                core=[w for w in preferred if w.species!=ban]
                free=[w for w in available if w not in core]
                providers=[w for w in free if orb_provider(w.species,w.soul)]
                direct=[w for w in providers if w.species in ("因幡辉夜姬","流光追月神","不知火")]
                if providers:
                    reserve=(direct or providers)[0]
                    provider_key=reserve.key
                    position=next(i for i,w in enumerate(preferred) if w.species==ban)
                    core.insert(position,reserve)
                core.extend(w for w in free if w not in core and len(core)<5)
            key=(definition['id'],ban)
            entrants=[w for w in available if candidates is None or w.key in candidates.get(key,set()) or w in core]
            teams={}
            for w in entrants:
                if w in core:
                    team=core
                else:
                    # Compare in the same shell, substituting for the closest combat role.
                    role=PROFILES[w.species].role
                    replaceable=[i for i in (4,3,2,1,0) if core[i].key!=provider_key or orb_provider(w.species,w.soul)] if provider_key else list(range(4,-1,-1))
                    seat=next((i for i in replaceable if PROFILES[core[i].species].role==role),replaceable[0])
                    team=[*core[:seat],w,*core[seat+1:]]
                teams[w.key]=tuple(v.key for v in team)
            scenarios.append((definition,ban,teams,tuple(w.key for w in core)))
    from contextlib import nullcontext
    state=(pool,str(catalog),load_weights(),n,seed)
    if workers==1:_initialize(*state)
    from draft_benchmarks import digest, engine_revision
    cache=Path(cache) if cache else None
    if cache:cache.mkdir(parents=True,exist_ok=True)
    signature=digest([engine_revision(),sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest(),[asdict(w) for w in pool.values()],n,seed,state[2].values])
    result=[]
    failures=[]
    jobs=[]
    for job in scenarios:
        definition,ban,teams,core=job
        # Encounter frequency aggregates the completed cells; it does not enter a battle.
        enemy={k:definition[k] for k in ('id','commander','seats')}
        path=cache/(digest([signature,enemy,ban,teams,core])+'.json') if cache else None
        if path and path.is_file():result.append(json.loads(path.read_text('utf-8')))
        else:jobs.append(((*job,path),path))
    with (ProcessPoolExecutor(max_workers=workers,initializer=_initialize,initargs=state) if workers>1 else nullcontext()) as ex:
        work=ex.map(_scenario,(job for job,_ in jobs),chunksize=1) if ex else map(_scenario,(job for job,_ in jobs))
        for i,r in enumerate(work,1):
            path=jobs[i-1][1]
            if r.get('errors'):
                failures.extend((r['id'],r['ban'],error) for error in r['errors'])
                print(f"场景 {r['id']} / {r['ban']} 待修 {r['errors'][0]}",flush=True)
                continue
            if path:
                from optimizer_report import atomic_text
                atomic_text(path,json.dumps(r,ensure_ascii=False))
                path.with_suffix('.progress.json').unlink(missing_ok=True)
            result.append(r)
            if i%10==0 or i==len(scenarios):print(f'配对场景 {i}/{len(scenarios)}，每个实例 {n} 局',flush=True)
    if failures:
        raise RuntimeError(f'有 {len(failures)} 个需要修复的对位，未发布结果：'+str(failures[:10]))
    order={(d['id'],b):i for i,(d,b,*_) in enumerate(scenarios)}
    return sorted(result,key=lambda g:order[g['id'],g['ban']])


def _initialize(pool,catalog,weights,n,seed):
    global _world
    units={k:w.unit(0) for k,w in pool.items()}
    commander=combatant('神乐',catalog_panel('神乐',catalog),'ally','AC')
    _world=units,commander,catalog,weights,n,seed


def _scenario(job):
    definition,ban,teams,core,*paths=job
    path=paths[0] if paths else None
    partial=path.with_suffix('.progress.json') if path else None
    from strategy_local import document, save_json
    saved=document(partial) if partial else {}
    completed=saved.get("cells",{})
    from draft_benchmarks import digest
    units,commander,catalog,weights,n,seed=_world
    guide=GuideTeam(definition,catalog)
    rng=Random(seed_for(seed,definition['id']))
    from match_sim import UnmodeledDecision
    worlds=[]
    for _ in range(n+max(4,n)):
        worlds.append((guide.sample(Random(rng.getrandbits(64))),rng.getrandbits(64)))
    distinct={}
    faults=set()
    def play(team,i):
        enemy,sim_seed=worlds[i]
        allies=tuple(replace(units[k],key=f'A{j}') for j,k in enumerate(team))+(commander,)
        try:
            return play_match(allies,enemy,Random(sim_seed),max_turns=80,
                      rank='duel_celebrity' if ban else 'duel_2400',swap_tie_order=bool(i%2),
                      ally_policy=weights,enemy_policy=weights)
        except UnmodeledDecision:
            return None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, ZeroDivisionError, RecursionError) as exc:
            import traceback
            chain = ' → '.join(f'{Path(frame.filename).name}:{frame.lineno}' for frame in traceback.extract_tb(exc.__traceback__)[-5:])
            faults.add(f'{chain} {type(exc).__name__}: {exc}')
            return None
    def summarize(rs):
        return dict(expected=fmean(r.score for r in rs),win=fmean(r.outcome=='win' for r in rs),
                    turns=fmean(r.turns for r in rs),n=len(rs)) if rs else dict(expected=0.,win=0.,turns=80.,n=0)
    from types import SimpleNamespace
    reference={int(i):SimpleNamespace(**r) if r is not None else None for i,r in saved.get("reference",{}).items()}
    for team in dict.fromkeys((core,*teams.values())):
        cell=digest(team)
        if cell in completed:
            distinct[team]=completed[cell]
            continue
        pairs=[]
        attempted=0
        for i in range(len(worlds)):
            attempted+=1
            if i not in reference:reference[i]=play(core,i)
            if reference[i] is None:continue
            result=reference[i] if team==core else play(team,i)
            if result is not None:pairs.append((result,reference[i]))
            if len(pairs)==n:break
        tested=summarize([r for r,_ in pairs])
        tested['paired_baseline']=summarize([r for _,r in pairs])
        tested['rejected']=attempted-len(pairs)
        tested['complete']=len(pairs)==n
        distinct[team]=tested
        if partial and not faults:
            completed[cell]=tested
            baseline={str(i):dict(score=r.score,outcome=r.outcome,turns=r.turns) if r is not None else None
                      for i,r in reference.items()}
            save_json(partial,dict(cells=completed,reference=baseline))
    return dict(id=definition['id'],name=definition['name'],enemy=[s['name'] for s in definition['seats']],
                ban=ban,baseline=distinct[core],fixed=list(core),teams={k:list(t) for k,t in teams.items()},errors=sorted(faults),
                results={k:distinct[t] for k,t in teams.items()})


def advantage(row, baseline):
    # Win and expected score dominate. Faster actual victories break saturated ties.
    return (row['win']-baseline['win'],row['expected']-baseline['expected'],
            (baseline['turns']-row['turns'])/80 if row['win'] and row['win']==baseline['win'] else 0.)


def rank_row(scenario, key):
    row=scenario['results'][key]
    return row['win'],row['expected'],-row['turns'] if row['win'] else 0.


def qualifiers(scenarios, limit):
    by_scenario={}
    for group in scenarios:
        challengers=[k for k,r in group['results'].items() if k not in group['fixed']
                     and r.get('complete',True) and advantage(r,r.get('paired_baseline',group['baseline']))>(0.,0.,0.)]
        challengers.sort(key=lambda k:rank_row(group,k),reverse=True)
        by_scenario[group['id'],group['ban']]=set(challengers[:limit])
    return by_scenario


def verify_main_lineup(pool, keys, definitions, catalog, *, seed, workers, cache, samples=100):
    """Reserve fresh seeds and the exact published five instances for the holdout."""
    team = {key: pool[key] for key in keys}
    fixtures = benchmarks(team, definitions, catalog, n=samples, seed=seed, workers=workers,
                          fixed_keys=keys, candidates={},
                          single_bans=False, cache=cache)
    rows = {g["id"]: g["results"][keys[0]] for g in fixtures}
    if len(rows) != len(definitions) or any(r["n"] != samples for r in rows.values()):
        raise ValueError("首发独立复测未覆盖全部对手与预算")
    return dict(seed=seed, samples_per_opponent=samples, by_opponent=rows)


def run_blank(inventory,catalog,opponents,folder,*,account=None,workers=6,rollouts=12,
              screen=2,seed=37,turns=80,memory=None,checkpoint=None,overrides=None,**unused):
    if turns!=80 or min(screen,rollouts,workers)<1:
        raise ValueError('天梯配对需要正数样本和80手深度')
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    inv=load_inventory(inventory,catalog,account,registered_only=True)
    with readonly(inventory) as db:
        account=snapshot_account(db,account)
        stamp=db.execute('SELECT selected_data_sha256 FROM inventory_snapshot WHERE account_key=?',(account,)).fetchone()[0]
        worn=equipment_baseline(db,account)
    audit,unregistered=audit_instances(inventory,catalog,account)
    active,excluded=eligible_instances(audit)
    settings=overrides or {}
    for k in tuple(active):
        if not settings.get(audit[k]['species'],{}).get('enabled',True):
            active.remove(k)
            excluded[k]='配装微调已禁用'
    memory=MatchMemory(memory or Path(inventory).with_name('match_memory.sqlite'))
    defs=Experience(memory.rows()).profiles(json.loads(Path(opponents).read_text('utf-8-sig'))['opponents'],catalog)
    if not defs or len(active)<5:raise ValueError('缺少对手或五名可上阵实例')
    print(f'全库海选 {len(active)} 个实例，对手 {len(defs)} 套，快照含 {len(worn)} 个已穿戴实例',flush=True)
    cache=Path(checkpoint)/'matchups' if checkpoint else folder/'.ladder-work'
    weights={d['id']:d['memory_weight'] for d in defs}
    variants=[]
    for variant in (1,2,3):
        kits,pool=allocate(inv,audit,[],variant,only=active,overrides=settings)
        pilot=benchmarks(pool,defs,catalog,n=rollouts,seed=seed+500,workers=workers,candidates={},single_bans=False,cache=cache)
        value=sum(weights[g['id']]*g['baseline']['expected'] for g in pilot)/sum(weights.values())
        variants.append((value,variant,kits,pool))
    _,variant,kits,pool=max(variants,key=lambda p:(p[0],p[1]))
    print('同种子全库分配比较 '+str([(v,round(s,3)) for s,v,_,_ in variants])+'，进入海选策略 '+str(variant),flush=True)
    first=benchmarks(pool,defs,catalog,n=screen,seed=seed,workers=workers,cache=cache)
    finalists=qualifiers(first,10)
    validation=benchmarks(pool,defs,catalog,n=rollouts,seed=seed+1,workers=workers,candidates=finalists,cache=cache)
    winners=qualifiers(validation,6)
    keep={k for group in validation for k in group['fixed']} | set().union(*winners.values())
    from ladder_publication import publish
    if not keep:raise ValueError('没有完成评测的可用配装')
    # Reallocate freed pieces. Re-test on different seeds using the actual final panels;
    # remove unsupported flex instances and free their pieces before publishing.
    from loadout_settings import equip_order
    by_team={}
    for group in validation:
        if group['ban']:continue
        for k,t in group['teams'].items():
            by_team.setdefault(tuple(t),{})[group['id']]=group['results'][k]
    complete=[t for t,c in by_team.items() if set(c)==set(weights) and all(r['complete'] for r in c.values())]
    if not complete:raise ValueError("首发缺少完整的跨对手配对复测")
    preferred=max(complete,key=lambda t:tuple(sum(weights[i]*row[m] for i,row in by_team[t].items()) for m in ('expected','win')))
    keep.update(preferred)
    passes=0
    while True:
        passes+=1
        roster=[k for k in pool if k in keep]
        fixed,order,_=equip_order(roster,preferred,audit)
        kits,pool=allocate(inv,audit,[],variant,only=keep,unique_first=True,equip_order=order,overrides=settings)
        finalists={key:values & keep for key,values in finalists.items()}
        final=benchmarks(pool,defs,catalog,n=rollouts,seed=seed+1+passes,workers=workers,candidates=finalists,cache=cache,fixed_keys=fixed)
        winners=qualifiers(final,6)
        proven={k for group in final for k in group['fixed']} | set().union(*winners.values())
        if proven==keep:break
        keep=proven
        preferred=fixed
    for key in active-keep:
        excluded[key]='合法场景配对复测未取得可召回的优势席位'
    def verify(keys):
        return verify_main_lineup(pool, keys, defs, catalog, seed=seed+20001, workers=workers, cache=cache)

    plan=publish(folder,account,stamp,inv,audit,unregistered,excluded,kits,pool,defs,first,final,winners,
                   seed,screen,rollouts,passes,len(memory.rows()),[(v,s) for s,v,_,_ in variants],variant,
                   verify_main=verify,worn=worn,main_keys=fixed)
    from ladder_cache import warm_ladder
    warm_ladder(inventory,catalog,opponents,memory.path,folder,plan,{'paired_scenarios':final},workers=workers,
                checkpoint_book=Path(checkpoint)/'benchmarks.json' if checkpoint else None)
    return plan


def main():
    parser=argparse.ArgumentParser(description='从全拆库存评测对抗阵容并生成唯一计算器卡')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--screen',type=int,default=2)
    parser.add_argument('--rollouts',type=int,default=12)
    parser.add_argument('--seed',type=int,default=37)
    args=parser.parse_args()
    run_blank(PRIVATE_DB,PUBLIC_DB,PUBLIC_DB.with_name('meta_opponents.json'),
              PUBLIC_DB.parent.parent/'results/soul-optimizer',**vars(args))


if __name__=='__main__':main()
