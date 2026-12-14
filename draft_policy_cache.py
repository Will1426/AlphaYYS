"""Warm Ban and pick decisions on a new policy before enabling it in the coach."""
from dataclasses import asdict, replace
from random import Random
from statistics import fmean

from draft_advisor import Draft, Suggestion
from draft_benchmarks import SEED, single_bans
from match_sim import play_match, seed_for, UnmodeledDecision
from draft_pairing import paired_results
from draft_live import prepare, opening_threat, opening_answer

def _batch(args):
    units,worlds,rank,weights=args
    results=[]
    for j,seed,title,enemy in worlds:
        try:
            match=play_match(units,enemy,Random(seed),max_turns=80,rank=rank,swap_tie_order=bool(j%2),
                             ally_policy=weights,enemy_policy=weights)
        except UnmodeledDecision:
            results.append(None)
            continue
        results.append((title,float(match.outcome=="win"),match.score,getattr(match,"turns",80),getattr(match,"opening_survival",None)))
    return results

def _advance(draft,card):
    picks=list(draft.ally)
    picks[picks.index(None)]=card.instance
    return replace(draft,ally=tuple(picks))

def evaluate_context(advisor,draft,task,weights,mapper,*,screen=4,validation=100):
    """Screen all legal choices, then compare the shortlisted three on fresh paired 80-turn games."""
    if validation<100:raise ValueError("缓存决赛每个选项至少一百局")
    choose=advisor.recommend_ban if task=="ban" else advisor.recommend
    opts=dict(samples=screen,seed=SEED,weights=weights,use_cache=False)
    shortlist=choose(draft,**opts) if task=="ban" else choose(draft,depth=80,**opts)
    threat = opening_threat(advisor,draft) if task=="pick" else None
    if threat:
        fast = prepare(advisor,draft,weights=weights,use_cache=False)
        live_ids = {w if isinstance(w,str) else w.key for w,*_ in advisor.lineups(draft,live=True)}
        shortlist = tuple({c.instance:c for c in (*shortlist, *(c for c,_ in fast.entries))
                           if c.instance in live_ids}.values())
    entries=[]
    for candidate in shortlist:
        state=replace(draft,bans=(candidate.species,draft.bans[1])) if task=="ban" else draft
        pick=candidate
        if task=="ban":
            picks=advisor.recommend(state,depth=80,_core_only=True,**opts)
            if not picks:continue
            pick=picks[0]
        option=next(((team,comm) for choice,team,comm,_ in advisor.lineups(state)
                     if (choice if isinstance(choice,str) else choice.key)==pick.instance),None)
        if option is None:continue
        team,comm=option
        units=advisor.allies(team,comm)
        entries.append((candidate,pick,state,team,comm,units))

    def trial_batch(indices):
        jobs=[]
        for _,_,state,_,_,units in entries:
            worlds=[]
            for j in indices:
                title,enemy=advisor.enemy_sample(state,Random(seed_for(SEED,f"advice/gear/{j}")))
                if enemy is None:raise ValueError("基准对手无法构建")
                worlds.append((j,seed_for(SEED,f"advice/battle/{j}"),title,enemy))
            rank="duel_celebrity" if state.has_ban else "duel_2400"
            jobs.extend((units,worlds[i:i+8],rank,weights) for i in range(0,len(worlds),8))
        results=[r for batch in mapper(_batch,jobs) for r in batch]
        width=len(indices)
        return [results[i:i+width] for i in range(0,len(results),width)]
    samples,rejected=paired_results(validation,len(entries),trial_batch)
    cards=[]
    for (candidate,pick,state,team,comm,_),results in zip(entries,samples):
        exp,defs,_,_=advisor.context(state)
        names=[w.species for w in team]
        by_name={d["name"]:d["id"] for d in defs}
        calibrated=[exp.calibrated(win,names,comm,by_name.get(title),defs) for title,win,*_ in results]
        tag="固定底盘" if candidate.tag=="固定底盘" else "百局复测·"+("禁后首选"+pick.species if task=="ban" else "80手")
        if threat:
            item = advisor.by_key.get(candidate.instance)
            answer = opening_answer(item,threat) if item else ""
            tag += "·"+(answer+"·" if answer else "")+threat["tag"]
        cards.append((replace(candidate,score=fmean(calibrated),samples=validation,tag=tag),
                      fmean(r[2] for r in results),
                      fmean(r[4] for r in results if r[4] is not None) if threat and any(r[4] is not None for r in results) else 0.,
                      fmean(r[3] for r in results if r[1]) if any(r[1] for r in results) else float("inf")))
    cards.sort(key=lambda p:(p[0].tag!="固定底盘",-p[0].score,-p[1],-p[2],p[3],*advisor.preference(p[0].instance)))
    distinct = {}
    for card,*_ in cards:
        distinct.setdefault(card.species,card)
    return tuple(distinct.values())[:3],rejected

def warm_policy_cache(advisor,weights,mapper,*,progress=None):
    book=advisor.book
    pending={}
    rejected_by_key={}
    def compute(draft,task="pick"):
        key=advisor.advice_key(draft,task,weights)
        if key in pending:return pending[key]
        saved=advisor.cached_advice(draft,task,weights)
        if saved and min(c.samples for c in saved)>=100:return saved
        if progress:
            stage=f"第 {draft.ally.index(None)+1} 手" if None in draft.ally else "阴阳师"
            if task=="ban":
                stage="推荐 Ban"
            excluded="、".join(sorted(draft.excluded)) or "无"
            progress(f"翻牌百局复测 · {stage} · 禁选 {excluded}")
        cards,rejected=evaluate_context(advisor,draft,task,weights,mapper)
        if cards:
            pending[key]=cards
            rejected_by_key[key]=rejected
            book.advice[key]=[asdict(c) for c in cards]
            book.flush()
        return cards

    compute(Draft(mode="ban"),"ban")
    # Rebuild both ordinary and ranked late picks. Disrupt each core in turn and
    # also cover frequent measured single bans outside the core.
    states=[Draft(mode="ordinary"),Draft(mode="ban")]
    states.extend(Draft(mode="ban",bans=(None,n)) for n in single_bans(advisor))
    for state in states:
        for name in advisor.base:
            if name in state.excluded:
                candidates=compute(state)
                if not candidates:break
                state=_advance(state,candidates[0])
            else:
                pick=next((v for v in advisor.resolve((name,)) if v.key not in state.ally),None)
                if pick is None:break
                slots=list(state.ally);slots[slots.index(None)]=pick.key
                state=replace(state,ally=tuple(slots))
        if len([n for n in state.ally if n])!=3:continue
        for _ in range(3):
            top=compute(state)
            if not top or None not in state.ally:break
            state=_advance(state,top[0])
    for guide in getattr(advisor,"definitions",()):
        threat=guide.get("opening_threat")
        if not threat:continue
        for mode in ("ordinary","ban"):
            state=Draft(mode=mode,ally=tuple(advisor.base)+(None,None),
                        enemy=tuple(threat["reveals"])+(None,None))
            fourth=compute(state)
            for card in fourth:
                fifth=_advance(state,card)
                compute(fifth)
                for seat in guide["seats"]:
                    if seat["name"] not in threat["reveals"]:
                        compute(replace(fifth,enemy=(*threat["reveals"],seat["name"],None)))
    return dict(tables=len(pending),paired_worlds_replaced=sum(rejected_by_key.values()))
