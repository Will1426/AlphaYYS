"""Seed live fourth/fifth-pick decisions with exact equipped five-unit matchups."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict

from draft_advisor import Advisor, Draft, Suggestion, best_template
from inventory_plans import recommended_pool
from policy_weights import load_weights


def warm_ladder(inventory,catalog,opponents,memory,folder,plan,proof,*,workers=1,checkpoint_book=None):
    book_path=folder.parent/'draft-advisor'/'benchmarks.json'
    pool=recommended_pool(inventory,catalog,plan['account'],folder/'TEAM-LOADOUTS.json')
    if set(w.key for w in pool)!=set(row['hero'] for row in plan['outfits']):
        raise ValueError('实时缓存与全拆配装快照不一致')
    advisor=Advisor(pool,private=inventory,catalog=catalog,memory=memory,opponents=opponents,table=checkpoint_book or book_path)
    advisor.custom_pool=False
    advisor.recall_index=plan['recall']
    from draft_benchmarks import digest
    advisor.recall_revision=digest(plan['recall'])
    weights=load_weights()
    # Include a partial reveal only when all its most likely legal opponent formations
    # have a measured score for that same completed ally lineup.
    groups={(g['id'],g['ban']):g for g in proof['paired_scenarios']}
    cells={}
    def team_key(keys):
        keys=tuple(keys)
        # Identical-speed order affects the microkernel's tie rule.
        speeds=[advisor.by_key[k].panel.speed for k in keys]
        return keys if len(set(speeds))<len(keys) else tuple(sorted(keys))
    states=set()
    for (ident,ban),g in groups.items():
        cells[ident,ban]={team_key(g['teams'][k]):r for k,r in g['results'].items() if r['complete']}
        fixed=g['fixed']
        all_teams={tuple(t) for t in g['teams'].values()}
        for mode in (('ban',) if ban else ('ordinary','ban')):
            for position in (3,4):
                prefixes={t[:position] for t in all_teams if t[:3]==tuple(fixed[:3])}
                for prefix in prefixes:
                    for bans in (((None,ban),(ban,None)) if ban else ((None,None),)):
                        states.add(Draft(ally=prefix+(None,)*(5-position),enemy=tuple(g['enemy'][:position])+
                                         (None,)*(5-position),mode=mode,bans=bans))
    written={}
    for state in sorted(states,key=repr):
        indices=best_template(state.enemy,advisor.templates)
        ids=[advisor.definitions[i]['id'] for i in indices if not (state.excluded & set(advisor.templates[i][1]))]
        ban=next(iter(state.excluded),None)
        if not ids or any((i,ban) not in cells for i in ids):continue
        choices=[]
        for w,team,_,fixed in advisor.lineups(state,live=True):
            key=team_key(v.key for v in team)
            measured=[cells[i,ban].get(key) for i in ids]
            if any(r is None for r in measured):continue
            mean_win=sum(r['win'] for r in measured)/len(measured)
            expected=sum(r['expected'] for r in measured)/len(measured)
            pace=sum(r['turns'] for r in measured)/len(measured)
            n=sum(r['n'] for r in measured)
            card=Suggestion(w.species,w.key,w.label,mean_win,'配装对位复测·80手',n)
            choices.append(((not fixed,-mean_win,-expected,pace,*advisor.preference(w.key)),card))
        best={}
        for _,card in sorted(choices,key=lambda p:p[0]):
            best.setdefault(card.species,card)
        if len(best)>=3:
            written[advisor.advice_key(state,'pick',weights)]=[asdict(c) for c in tuple(best.values())[:3]]
    for key, rows in written.items():
        prior = advisor.book.advice.get(key, ())
        if not prior or min(r['samples'] for r in prior) < min(r['samples'] for r in rows):
            advisor.book.advice[key] = rows
    advisor.book.flush()
    print(f'新配装快照已绑定 {len(groups)} 个对位召回场景，第四／第五手实测缓存覆盖 {len(written)} 项。',flush=True)
    from draft_policy_cache import warm_policy_cache
    with (ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as executor:
        refreshed = warm_policy_cache(advisor,weights,executor.map if executor else map,
                                      progress=lambda msg:print(msg,flush=True))
    print(f"Ban、替补底盘及其后续翻牌百局复测新增 {refreshed['tables']} 项。",flush=True)
    if checkpoint_book:
        import shutil
        book_path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(checkpoint_book,book_path)
    return len(written) + refreshed['tables']
