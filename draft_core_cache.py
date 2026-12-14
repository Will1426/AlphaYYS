"""Small opening and single-Ban refresh shared by the desktop's two quick workflows."""
from collections import Counter
from dataclasses import asdict, replace

from draft_advisor import Draft, Suggestion
from draft_benchmarks import SEED
from draft_live import prepare


def warm_core(advisor,weights,mapper=map,*,previous=None,samples=6,frequent=False,progress=print):
    previous=previous or {}
    book=advisor.book
    added=0
    def store(state,task,cards):
        nonlocal added
        key=advisor.advice_key(state,task,weights)
        if cards:
            old=book.advice.get(key,[])
            if not old or min(c["samples"] for c in old)<min(c.samples for c in cards):
                book.advice[key]=[asdict(c) for c in cards]
                added+=1
    def picks(state):
        old=advisor.cached_advice(state,"pick",weights)
        if old and min(c.samples for c in old)>=samples:
            return old
        screen=prepare(advisor,state,weights=weights,use_cache=False)
        shortlist=[entry for _,entry in screen.entries]
        fixed=[entry for entry in shortlist if entry[3]]
        if not shortlist:return ()
        cards=advisor.recommend(state,samples=samples,depth=80,seed=SEED,weights=weights,
                                use_cache=False,_table_candidates=fixed or shortlist)
        store(state,"pick",cards)
        return cards

    roots=advisor.resolve(advisor.base)
    for i in range(3):
        state=Draft(mode="ordinary",ally=tuple(w.key for w in roots[:i])+(None,)*(5-i))
        picks(state)
        picks(replace(state,mode="ban"))
    substitutes={}
    for i,blocked in enumerate(advisor.base):
        state=Draft(mode="ban",bans=(None,blocked),
                    ally=tuple(w.key for w in roots[:i])+(None,)*(5-i))
        cards=picks(state)
        if cards:
            store(replace(state,bans=(blocked,None)),"pick",cards)
            w=advisor.by_key[cards[0].instance]
            substitutes[blocked]=dict(replacement=w.species,soul=w.soul,win_rate=cards[0].score,
                                      samples=cards[0].samples)
    frequency=Counter(advisor.experience.ban_counts())
    for d in advisor.definitions:
        for s in d["seats"]:frequency[s["name"]]+=d.get("memory_weight",1)
    candidates=list(dict.fromkeys([*(v["species"] for v in previous.get("ban_top3",())),
                                   *(n for n,_ in frequency.most_common())]))[:5]
    root=Draft(mode="ban")
    bans=[]
    for name in candidates:
        state=replace(root,bans=(name,None))
        cards=picks(state)
        if cards:
            c=cards[0]
            bans.append(Suggestion(name,name,name,c.score,"常驻 Ban 候选·80手配对",c.samples))
    bans.sort(key=lambda c:(-c.score,-frequency[c.species]))
    store(root,"ban",bans[:3])
    if frequent:
        for d in sorted(advisor.definitions,key=lambda d:-d.get("memory_weight",1))[:2]:
            for mode in ("ordinary","ban"):
                state=Draft(mode=mode,enemy=tuple(s["name"] for s in d["seats"][:3])+(None,None),
                            ally=tuple(w.key for w in roots)+(None,None))
                fourth=picks(state)
                if fourth:picks(replace(state,ally=(*state.ally[:3],fourth[0].instance,None)))
    if not bans or any(n not in substitutes for n in advisor.base if len({w.key for w in advisor.pool if w.species!=n})>=5):
        raise ValueError("开局轻量复测缺少有效的 Ban 或替补结果，保留当前配装")
    book.flush()
    progress(f"首发与常驻禁选轻量复测完成，更新 {added} 项，预算每项 {samples} 局 × 80 手")
    return dict(tables=added,paired_worlds_replaced=0,ban_top3=[asdict(c) for c in bans[:3]],
                core_substitutions=substitutes,samples=samples,ban_candidates=candidates)
