"""Local fixed-loadout policy evolution with paired opponent draws and independent promotion tests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev

from draft_advisor import Advisor, Draft
from draft_benchmarks import single_bans
from draft_policy_cache import warm_policy_cache
from match_learner import MEMORY, MatchMemory
from match_loadouts import combatant
from match_sim import play_match, seed_for, UnmodeledDecision
from optimizer_report import atomic_text
from policy_checks import tactical_checks
from policy_examples import examples_from_memory, margin_direction, margin_loss
from policy_weights import DEFAULT_WEIGHTS, FEATURES, POLICY_FILE, PolicyWeights, load_weights, serialize
from recording_ingest import scan_recordings, scanner_lock

def make_worlds(advisor, count, seed, phase):
    bans=single_bans(advisor)
    history=advisor.experience.ban_counts("enemy")
    worlds=[]
    for i in range(count):
        rng=Random(seed_for(seed,f"{phase}/world/{i}"))
        ban=(None if i%3==0 or not bans else rng.choices(bans,[1.+history[n] for n in bans])[0])
        draft=Draft(mode="ban" if ban else "ordinary",bans=(None,ban))
        _,enemy=advisor.enemy_sample(draft,rng)
        if not enemy:raise ValueError("缺少可用的对手阵容")
        base=tuple(n for n in advisor.base if n!=ban)
        state=replace(draft,ally=base+(None,)*(5-len(base)))
        choices=list(advisor.lineups(state))
        if not choices:raise ValueError("当前固定配装不足以组成五人队")
        # Include both the regular core and legal pivots without moving a single soul.
        choice,team,commander,_=choices[i%len(choices)] if i%2 else choices[0]
        ally=tuple(w.unit(k) for k,w in enumerate(team))+(combatant(commander,advisor.public_panel(commander),"ally","AC"),)
        worlds.append((ally,enemy,seed_for(seed,f"{phase}/battle/{i}"),bool(i%2),
                       "duel_celebrity" if ban else "duel_2400"))
    return worlds

def play_trial(args):
    world,policy,opponent=args
    ally,enemy,seed,swap,rank=world
    try:
        match=play_match(ally,enemy,Random(seed),max_turns=80,swap_tie_order=swap,rank=rank,
                         ally_policy=policy,enemy_policy=opponent)
    except UnmodeledDecision:
        return None
    return float(match.outcome=="win"),match.score

def measure(worlds, policy, incumbent, mapper=map):
    return list(mapper(play_trial,((w,policy,incumbent) for w in worlds)))

def regularization(weights):
    return fmean(((v-b)/(1+b))**2 for v,b in zip(weights.values,DEFAULT_WEIGHTS.values))

def proposals(incumbent,rng,guidance,size):
    # The public prior is an explicit competitor, so a biased local policy can recover.
    yield DEFAULT_WEIGHTS
    for k in range(size):
        values=[]
        for old,prior,gradient in zip(incumbent.values,DEFAULT_WEIGHTS.values,guidance):
            scale=max(.15,prior)
            delta=(prior-old)*.15 + scale*(gradient*.35+rng.gauss(0,.20))
            values.append(max(0.,min(20.,old+delta)))
        yield PolicyWeights(tuple(values))

def evolve(incumbent,pairs,train,validation,*,seed,mapper=map,population=4,generations=2,
           sanity=tactical_checks,measure_fn=measure,progress=None):
    def objective(policy,outcomes):
        win,score=map(fmean,zip(*outcomes))
        return win+.2*score-.12*margin_loss(pairs,policy)-.03*regularization(policy)
    rng=Random(seed)
    base_train=measure_fn(train,incumbent,incumbent,mapper)
    usable=[i for i,v in enumerate(base_train) if v is not None]
    if not usable:raise ValueError("训练种子均缺少可执行的完整对局")
    train=[train[i] for i in usable]
    memo={incumbent:objective(incumbent,[base_train[i] for i in usable])}
    def train_value(w):
        if w not in memo:
            scores=measure_fn(train,w,incumbent,mapper)
            memo[w]=objective(w,scores) if None not in scores else float("-inf")
        return memo[w]
    best=incumbent
    for generation in range(1,generations+1):
        direction=margin_direction(pairs,best)
        best=max((best,*proposals(best,rng,direction,population)),key=train_value)
        if progress:
            progress(f"技能权重训练 {generation}/{generations} 轮，已比较 {len(memo)} 组权重")
    if progress:
        progress(f"独立配对复测 {len(validation)} 组种子")
    old=measure_fn(validation,incumbent,incumbent,mapper)
    new=old if best==incumbent else measure_fn(validation,best,incumbent,mapper)
    resolved=[(a,b) for a,b in zip(old,new) if a is not None and b is not None]
    unresolved=len(validation)-len(resolved)
    if not resolved:raise ValueError("独立验证种子均未决，保留原策略")
    old,new=zip(*resolved)
    diffs=[b[0]-a[0] for a,b in resolved]
    delta=fmean(diffs)
    checks=sanity(best)
    if len(checks)!=4:raise ValueError("策略发布要求四项战术检查")
    ok=best!=incumbent and train_value(best)>train_value(incumbent) and not unresolved and delta>=0 and all(checks.values())
    stats=dict(training_worlds=len(train),training_unresolved=len(base_train)-len(usable),
               validation_worlds=len(resolved),validation_unresolved=unresolved,candidates=len(memo),
               training_objective_before=train_value(incumbent),training_objective_after=train_value(best),
               validation_before=fmean(v[0] for v in old),validation_after=fmean(v[0] for v in new),
               paired_win_delta=delta,paired_se=stdev(diffs)/sqrt(len(diffs)) if len(diffs)>1 else None,
               ranking_loss_before=margin_loss(pairs,incumbent),ranking_loss_after=margin_loss(pairs,best),
               tactical_checks=checks,eligible=ok,
               weight_changes={k:[v,n] for k,v,n in zip(FEATURES,incumbent.values,best.values) if n!=v})
    return best,stats

def train_strategy(*,recordings=None,scan=False,memory=MEMORY,policy_path=POLICY_FILE,advisor=None,
                   seed=73,samples=24,validation_samples=64,population=4,generations=2,workers=4,
                   cache_refresh=warm_policy_cache,refresh_current=False,progress=None):
    if min(samples,population,generations,workers)<1 or validation_samples<2:
        raise ValueError("训练预算必须为正，独立配对复测至少两局")
    policy_path=Path(policy_path)
    with scanner_lock(MatchMemory(policy_path)) as owned:
        if not owned:raise RuntimeError("已有一个策略训练正在运行")
        log=progress or (lambda _:None)
        if scan or recordings is not None:
            log("扫描录屏并导入新对局")
        ingestion=scan_recordings(recordings,memory=memory) if scan or recordings is not None else None
        advisor=advisor or Advisor(memory=memory)
        advisor.refresh()
        incumbent=load_weights(policy_path)
        pairs,evidence=examples_from_memory(advisor)
        log(f"锁定 {len(advisor.pool)} 个实例的配装，准备训练与独立复测")
        train=make_worlds(advisor,samples,seed,"search")
        validation=make_worlds(advisor,validation_samples,seed,"holdout")
        cm=ProcessPoolExecutor(max_workers=workers) if workers>1 else nullcontext()
        with cm as pool:
            mapper=pool.map if pool else map
            winner,report=evolve(incumbent,pairs,train,validation,seed=seed,mapper=mapper,
                                 population=population,generations=generations,progress=progress)
            updated={"tables":0,"paired_worlds_replaced":0}
            if report["eligible"] or refresh_current:
                log("独立复测完成，正在刷新 Ban、替补底盘和翻牌缓存")
                if not report["eligible"]:
                    winner=incumbent
                updated=cache_refresh(advisor,winner,mapper)
            if report["eligible"]:
                if load_weights(policy_path)!=incumbent:raise RuntimeError("训练期间原策略已更改")
                policy_path.parent.mkdir(parents=True,exist_ok=True)
                atomic_text(policy_path,json.dumps(serialize(winner),ensure_ascii=False,indent=2))
        active=winner if report["eligible"] else incumbent
        bans=advisor.recommend_ban(Draft(mode="ban"),samples=4,seed=seed,weights=active)
        substitutes={}
        for blocked in dict.fromkeys(advisor.base):
            i=advisor.base.index(blocked)
            open_draft=Draft(ally=advisor.base[:i]+(None,)*(5-i),mode="ban",bans=(None,blocked))
            options=advisor.recommend(open_draft,samples=4,depth=80,seed=seed,weights=active)
            if options:substitutes[blocked]=dict(replacement=options[0].species,win_rate=options[0].score)
        return dict(**report,ingestion=ingestion,evidence=evidence,fixed_instances=len(advisor.pool),
                    published=report["eligible"],refreshed_decision_tables=updated["tables"],cache_paired_worlds_replaced=updated["paired_worlds_replaced"],
                    ban_top3=[asdict(c) for c in bans],core_substitutions=substitutes)

def main():
    parser=argparse.ArgumentParser(description="锁定现装，按实录与独立配对推演训练策略")
    parser.add_argument("--recordings",type=Path)
    parser.add_argument("--scan",action="store_true",help="读取本地设置并增量导入录像")
    parser.add_argument("--memory",type=Path,default=MEMORY)
    parser.add_argument("--policy-path",type=Path,default=POLICY_FILE)
    for name,n in (("seed",73),("samples",24),("validation-samples",64),("population",4),("generations",2),("workers",4)):
        parser.add_argument("--"+name,type=int,default=n)
    parser.add_argument("--report",type=Path,default=Path(__file__).resolve().parent/"results/strategy-learning/LATEST.json")
    opts=vars(parser.parse_args())
    path=opts.pop("report")
    report=train_strategy(**opts)
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_text(path,json.dumps(report,ensure_ascii=False,indent=2))
    evidence=report["evidence"]; scan=report["ingestion"] or {}
    print(f"录屏新增 {scan.get('matches_found',0)} 局，已确认 {evidence['confirmed']} 手，形成 {evidence['pairs']} 组动作对照。")
    print(f"独立配对 {report['validation_worlds']} 局，胜率 {report['validation_before']:.1%} → {report['validation_after']:.1%}。")
    print("已发布新策略。" if report["published"] else "继续使用原策略。")
    print("建议禁选 "+"、".join(x["species"] for x in report["ban_top3"]))
    for name,option in report["core_substitutions"].items():
        print(f"{name} 被禁时补 {option['replacement']}，模型胜率 {option['win_rate']:.1%}")
    print(f"完整报告 {path}")

if __name__=="__main__":
    main()
