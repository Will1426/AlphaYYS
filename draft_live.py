"""Two-stage live draft: show a shortlist immediately, compare common 80-turn worlds until the deadline."""
from dataclasses import dataclass, replace
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean
from time import monotonic
import json

from draft_advisor import Suggestion, best_template
from draft_strategy import PickPlan
from match_sim import UnmodeledDecision, play_match, seed_for
from policy_weights import load_weights


@dataclass(frozen=True)
class Screen:
    cards: tuple
    entries: tuple = ()
    approx: str = ""
    wide: bool = False
    plan: PickPlan | None = None


def read_outcomes(private, snapshot):
    """Only reuse the chosen optimizer policy for the exact inventory snapshot."""
    path=Path(private).parent.parent / "results/soul-optimizer/INGAME-PROOFS.json"
    if not snapshot or not path.is_file():
        return {}
    report=json.loads(path.read_text("utf-8-sig"))
    if report.get("snapshot")!=snapshot:
        return {}
    result={}
    for row in (*report.get("screen",()),*report.get("simulation",())):
        if row.get("policy")==report.get("selected_policy") and row.get("by_opponent"):
            result[tuple(sorted(row["heroes"]))]=row["by_opponent"]
    return result


def opening_threat(advisor, draft):
    revealed = {n for n in draft.enemy if n}
    return next((d["opening_threat"] for d in advisor.definitions if d.get("opening_threat")
                 and set(d["opening_threat"]["reveals"]) <= revealed
                 and not draft.excluded.intersection(d["opening_threat"]["reveals"])), None)


def opening_answer(w, threat):
    if not threat or isinstance(w,str):
        return ""
    if w.species=="阎魔" and w.panel.speed>=threat["first_speed"][0]:
        return "抢速先控"
    if w.soul=="蚌精":
        return "开场盾"
    if w.species in ("白藏主","梦山白藏主","泷","祸津神","入内雀","荒骷髅","不见岳") or w.soul=="薙魂":
        return "护持减伤"
    return ""


def live_bans(advisor, draft, deadline, *, cancelled=lambda:False, seed=19):
    """Compare frequent opposing picks with a legal opener rebuilt after each ban."""
    if not draft.has_ban or draft.bans[0]:
        return ()
    def stop():
        return cancelled() or monotonic()>=deadline
    advisor.refresh()
    risk=Counter()
    for i,(_,team) in enumerate(advisor.templates):
        weight=advisor.definitions[i]["memory_weight"] if advisor.definitions else 1.
        for name in sorted(set(team)-draft.excluded):
            risk[name]+=weight
    entries=[]
    weights=load_weights()
    for name,_ in risk.most_common(5):
        if stop():
            break
        denied=replace(draft,bans=(name,draft.bans[1]))
        screen=prepare(advisor,denied,use_cache=False,weights=weights)
        if screen.entries:
            choice,team,comm,_=screen.entries[0][1]
            entries.append((name,denied,choice.species,advisor.allies(team,comm,live=True)))
    scores=[[] for _ in entries]
    for j in range(32):
        if stop() or not entries:
            break
        block=[]
        try:
            for _,board,_,ally in entries:
                if stop():
                    return _ban_cards(entries,scores)
                _,enemy=advisor.enemy_sample(board,Random(seed_for(seed,f"gear/{j}")))
                if not enemy:
                    return _ban_cards(entries,scores)
                game=play_match(ally,enemy,Random(seed_for(seed,f"battle/{j}")),max_turns=80,
                                rank="duel_celebrity",ally_policy=weights,enemy_policy=weights,
                                swap_tie_order=bool(j%2),cancelled=stop)
                block.append(float(game.outcome=="win") if game.terminal else game.score)
        except TimeoutError:
            break
        except UnmodeledDecision:
            continue
        for history,value in zip(scores,block):
            history.append(value)
    return _ban_cards(entries,scores)


def _ban_cards(entries,scores):
    cards=[Suggestion(name,name,name,fmean(history) if history else None,
                      "试禁后起手·"+opener if history else "按对手出场频次",len(history))
           for (name,_,opener,_),history in zip(entries,scores)]
    return tuple(sorted(cards,key=lambda c:-(c.score or 0))[:3])


def prepare(advisor,draft,*,weights=None,use_cache=True,lookup_cells=False,wide=False):
    """All inputs are in memory. A planning-only shortlist has no invented win rate."""
    weights=weights or load_weights()
    approx=advisor.approximations(draft)
    threat=opening_threat(advisor,draft)
    suffix="·含近似位["+"、".join(approx)+"]" if approx else ""
    # A cached five-unit win table has no information about disclosure order.
    plan=PickPlan(advisor,draft) if None in draft.ally else None
    cached=advisor.cached_advice(draft,"pick",weights) if use_cache and not plan else ()
    candidates=list(plan.lineups() if plan else advisor.lineups(draft,live=True,wide=wide))
    keys={w if isinstance(w,str) else w.key for w,_,_,_ in candidates}
    if cached and all(row.instance in keys for row in cached):
        return Screen(tuple(replace(c,tag=c.tag+suffix) if suffix and suffix not in c.tag else c for c in cached))
    if not plan and lookup_cells and use_cache and advisor.book.rows and not approx:
        exact=advisor.recommend(draft,samples=1,depth=80,weights=weights,_table_candidates=candidates)
        if exact:return Screen(exact)
    # Read only preloaded guides. A Ban cohort requiring DB work is resolved in the child.
    indices=best_template(draft.enemy,advisor.templates)
    guides=[advisor.definitions[i] for i in indices if advisor.definitions
            and not (set(advisor.templates[i][1]) & draft.excluded)]
    from ladder_recall import recall_scores
    recalls=recall_scores(draft,advisor.recall_index)
    entries=[]
    picked={advisor.name(n) for n in draft.ally if n}
    for entry in candidates:
        w,team,commander,fixed=entry
        key=w if isinstance(w,str) else w.key
        name=w if isinstance(w,str) else w.species
        cells=advisor.outcomes.get(tuple(sorted(v.key for v in team)),{}) if commander==advisor.plan_commander else {}
        observations=[(cells[g["id"]],g["memory_weight"]) for g in guides if g["id"] in cells and cells[g["id"]].get("n",0)]
        score=None
        samples=0
        if observations:
            score=sum(cell["win_rate"]*weight for cell,weight in observations)/sum(weight for _,weight in observations)
            samples=sum(cell["n"] for cell,_ in observations)
        answer=opening_answer(w,threat)
        bonus,reason=plan.policy(w) if plan else (0.,"")
        tag="快筛·"+(answer or reason or fixed or ("相近对阵基准" if observations else "规划顺位"))+suffix
        card=Suggestion(name,key,w if isinstance(w,str) else w.label,score,tag,samples)
        # A measured build still gets a comparison when the shortlist is short.
        entries.append(((not answer,-bonus-.08*recalls.get(key,0),score is None,-(score or 0),name in picked,*advisor.preference(key)),card,entry))
    entries.sort(key=lambda row:row[0])
    leaders = {}
    for _, card, entry in entries:
        leaders.setdefault(card.species, card.instance)
    first = set(list(leaders.values())[:3])
    cards = tuple(card for _, card, _ in entries if card.instance in first)
    shortlist = [(card, entry) for _, card, entry in entries if card.instance in first]
    for _, card, entry in entries:
        if len(shortlist) >= 6:
            break
        if card.instance in first:
            continue
        # Two equipped instances can both win this specific matchup with different sets.
        if leaders[card.species] == card.instance or recalls.get(card.instance, 0.) > 0:
            shortlist.append((card, entry))
    if wide:
        included = {card.instance for card, _ in shortlist}
        shortlist.extend((card, entry) for _, card, entry in entries if card.instance not in included)
    return Screen(cards, tuple(shortlist), suffix+("·"+threat["tag"] if threat else ""), wide, plan)


def _opening_trials(advisor, draft, entries, deadline, seed, rank, weights, cancelled):
    """Compare a common opening across the pool. Reserve two priority seats for the full games."""
    def stop():
        return cancelled() or monotonic() >= deadline

    _, enemy = advisor.enemy_sample(draft, Random(seed_for(seed, 'screen/gear')))
    if not enemy:
        return entries[:6], 0
    trial_seed = seed_for(seed, 'screen/battle')
    ranked = []
    for index, entry in enumerate(entries):
        if stop():
            break
        try:
            result = play_match(entry[1], enemy, Random(trial_seed), max_turns=16, rank=rank,
                                ally_policy=weights, enemy_policy=weights, cancelled=stop)
        except TimeoutError:
            break
        except UnmodeledDecision:
            continue
        ranked.append((index >= 2, -result.score, index))
    if len(ranked) <= 6:
        return entries[:6], len(ranked)
    ordered = [entries[index] for _, _, index in sorted(ranked)]
    leaders = {}
    for entry in ordered:
        leaders.setdefault(entry[0].species, entry)
    selected = list(leaders.values())[:6]
    if len(selected) < 6:
        selected.extend(entry for entry in ordered if entry not in selected)
    return selected[:6], len(ranked)


def _explain_leader(ranked):
    best, card = ranked[0]
    if len(ranked) < 2:
        return card
    other, runner_up = ranked[1]
    if round(card.score * 100) != round(runner_up.score * 100):
        return card
    reasons = ('综合顺位更优' if card.score==runner_up.score else '未取整估值更高', '翻牌顺位更优', '局势分更高', '开局存活更好', '平均获胜更快')
    reason = next((label for index, label in enumerate(reasons) if best[index] != other[index]), '按配装顺位')
    return replace(card, tag=card.tag + '·' + reason)


def refine(advisor,draft,screen,deadline,*,seed=19,weights=None,cancelled=lambda:False,publish=None):
    """Publish only completed paired rounds. Deadline or stale work never clears valid cards."""
    if not screen.entries:
        return screen.cards
    def stop():
        return cancelled() or monotonic()>=deadline
    if stop():
        return screen.cards
    weights=weights or load_weights()
    experience,definitions,_,_=advisor.context(draft)
    by_name={d["name"]:d["id"] for d in definitions}
    rank="duel_celebrity" if draft.has_ban else "duel_2400"
    entries=[(card,advisor.allies(team,comm,live=True),[w.species for w in team],comm,fixed)
             for card,(_,team,comm,fixed) in screen.entries]
    trials = 0
    if screen.wide and len(entries) > 6 and not stop():
        now = monotonic()
        entries, trials = _opening_trials(advisor, draft, entries, now + .35 * (deadline - now),
                                         seed, rank, weights, cancelled)
    prefix = f"初筛{trials}套·" if trials else ""
    plan=screen.plan
    policies={w.key:plan.policy(w) for _,(w,*_) in screen.entries} if plan else {}
    responses={}
    scores=[[] for _ in entries]
    latest=screen.cards
    limit = 64 if screen.wide else 10
    for j in range(2 * limit + 4):
        if stop():break
        # Share both the equipment seed and battle seed. Reply branches only
        # vary a future hidden enemy pick, never a simultaneous or observed one.
        gear_seed=seed_for(seed,f"gear/{j}")
        worlds={}
        battle_seed=seed_for(seed,f"battle/{j}")
        column=[]
        try:
            for card,ally,names,comm,_ in entries:
                if stop():return latest
                branch=plan.branch(card.species,j) if plan else draft
                if branch not in worlds:
                    worlds[branch]=advisor.enemy_sample(branch,Random(gear_seed))
                title,enemy=worlds[branch]
                if not enemy:return latest
                if plan and branch!=draft and plan.later[0]<4:
                    key=card.instance,branch
                    if key not in responses:
                        team=plan.complete(advisor.by_key[card.instance],branch)
                        responses[key]=advisor.allies(team,comm,live=True),[u.species for u in team]
                    ally,names=responses[key]
                result=play_match(ally,enemy,Random(battle_seed),max_turns=80,swap_tie_order=bool(j%2),
                                  rank=rank,ally_policy=weights,enemy_policy=weights,cancelled=stop)
                win=float(result.outcome=="win")
                cutoff = screen.wide and not getattr(result,"terminal",True)
                value = result.score if cutoff else win
                calibrated=experience.calibrated(value,names,comm,by_name.get(title),definitions)
                column.append((calibrated,result.score,result.turns if win and not cutoff else None,
                               getattr(result,"opening_survival",None),cutoff))
        except TimeoutError:
            break
        except UnmodeledDecision:
            continue
        ranked=[]
        # When no simulation in the entire comparison has reached a result,
        # a capped board estimate alone must not force an exposed opener.
        forecast_only = (plan and plan.pos<3 and all(r[4] for r in column)
                         and all(r[4] for past in scores for r in past))
        for (card,_,_,_,fixed),history,result in zip(entries,scores,column):
            history.append(result)
            win=fmean(r[0] for r in history)
            expected=fmean(r[1] for r in history)
            wins=[r[2] for r in history if r[2] is not None]
            bonus,reason=policies.get(card.instance,(0.,""))
            tag=(reason+"·" if reason else "")+prefix+f"80手配对·{len(history)}局"+screen.approx
            if plan and len(history)>1 and plan.cover[card.species]:
                tag+="·试对方后手"+plan.cover[card.species][0]
            if all(draft.ally):
                tag+="·阴阳师技能简化估算"
            if any(row[4] for row in history):
                tag += "·含局势估值"
            if screen.wide and wins:
                tag += f"·胜局均{fmean(wins):.1f}手"
            survival=[r[3] for r in history if r[3] is not None]
            prior=bonus if plan and plan.pos<3 else 0.
            merit=win+prior if forecast_only else win
            ranked.append(((-merit,-prior,-expected,-fmean(survival) if survival else 0.,fmean(wins) if wins else float("inf"),*advisor.preference(card.instance)),
                           replace(card,score=win,samples=len(history),tag=tag)))
        by_species = {}
        for order, card in sorted(ranked, key=lambda row: row[0]):
            by_species.setdefault(card.species, (order,card))
        finalists = list(by_species.values())[:3]
        if forecast_only:
            # Keep the highest numeric estimate visible even when strategy
            # disagrees with it. Do not change the estimate itself.
            high=max(by_species.values(),key=lambda row:row[1].score)
            if high not in finalists:
                finalists[-1]=high
            first=finalists[0][1]
            if first.score < high[1].score:
                first=replace(first, tag="策略优先·全为截断估值·"+first.tag)
            else:
                first=_explain_leader(finalists)
        else:
            first=_explain_leader(finalists)
        latest = (first, *(card for _, card in finalists[1:]))
        if publish:publish(latest)
        if len(scores[0])>=limit:break
    return latest
