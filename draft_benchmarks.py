"""Reproducible 80-turn loadout × teaching-opponent table for the local draft coach."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

from policy_weights import load_weights
from match_loadouts import GuideTeam
from match_sim import _cell, seed_for, UnmodeledDecision
from optimizer_report import atomic_text
from soul_inference import PRIVATE_DB, PUBLIC_DB

ROOT=Path(__file__).resolve().parent
TABLE=ROOT/"results/draft-advisor/benchmarks.json"
SEED=73


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


@lru_cache(maxsize=1)
def engine_revision():
    paths=sorted({*ROOT.glob("combat*.py"),*ROOT.joinpath("shikigami").glob("*.py"),*(ROOT/n for n in
                 ("action_evaluator.py","policy_weights.py","draft_advisor.py","draft_roster.py","draft_live.py","ladder_profiles.py","ladder_recall.py","draft_policy_cache.py","draft_pairing.py","match_sim.py","match_loadouts.py","duel_ranks.py","shikigami_registry.py","soul_inference.py","draft_benchmarks.py"))})
    h=hashlib.sha256()
    for path in paths:h.update(path.name.encode());h.update(path.read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def signature(team,commander,commander_panel,definition,rank,enemy_bases=(),weights=None):
    profile={k:definition[k] for k in ("seats","commander","id")}
    return digest([engine_revision(),[asdict(w) for w in team],commander,asdict(commander_panel),
                   profile,[asdict(p) for p in enemy_bases],rank,SEED,80,(weights or load_weights()).values])


class Benchmarks:
    def __init__(self,path=TABLE):
        self.path=Path(path)
        self.rows={}
        self.advice={}
        self.revision=None
        self.refresh()

    def refresh(self):
        sig=self.path.stat().st_mtime_ns if self.path.is_file() else None
        if sig==self.revision:return
        self.revision=sig
        d=json.loads(self.path.read_text("utf8")) if sig else {}
        valid=d.get("engine")==engine_revision()
        self.rows=d.get("cells",{}) if valid else {}
        self.advice=d.get("advice",{}) if valid else {}

    def flush(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        atomic_text(self.path,json.dumps(dict(engine=engine_revision(),turns=80,seed=SEED,cells=self.rows,advice=self.advice),ensure_ascii=False))


def single_bans(advisor):
    counts=advisor.experience.ban_counts("enemy")+advisor.experience.ban_counts("ally")
    return tuple(dict.fromkeys([*(n for n,_ in counts.most_common(3)),*advisor.base]))

def draft_contexts(advisor,rank):
    from draft_advisor import Draft
    base=tuple(w.key for w in advisor.resolve(advisor.base))
    bans=(None,*single_bans(advisor)) if rank=="duel_celebrity" else (None,)
    mode="ban" if rank=="duel_celebrity" else "ordinary"
    for ban in bans:
        def state(tokens):
            return Draft(ally=tokens+(None,)*(5-len(tokens)),mode=mode,bans=(None,ban))
        cores=[base]
        if ban in advisor.base:
            i=advisor.base.index(ban)
            opening=state(base[:i])
            yield opening
            cores=[base[:i]+(choice.key,)+base[i+1:] for choice,_,_,_ in advisor.lineups(opening)
                   if choice.key not in base[i+1:] and len(set(base[:i]+(choice.key,)+base[i+1:]))==3]
        for core in cores:
            yield state(core)
            for fourth in ("封阳君","阎魔","神启荒"):
                extra=next((w for w in advisor.pool if w.species==fourth and w.key not in core and w.species!=ban),None)
                if extra is None:continue
                four=core+(extra.key,)
                yield state(four)
                fifth="封阳君" if fourth=="神启荒" else "神启荒"
                extra=next((w for w in advisor.pool if w.species==fifth and w.key not in four and w.species!=ban),None)
                if extra:yield state(four+(extra.key,))

def jobs_for(advisor,rank,n,weights=None,contexts=None):
    weights=weights or load_weights()
    seen=set()
    for draft in draft_contexts(advisor,rank) if contexts is None else contexts:
        _,defs,_,guides=advisor.context(draft)
        for _,team,commander,_ in advisor.lineups(draft):
            cp=advisor.public_panel(commander)
            for d,spec in zip(defs,guides):
                if draft.excluded.intersection(s["name"] for s in d["seats"]):continue
                key=signature(team,commander,cp,d,rank,spec.bases+(advisor.base_panel(d["commander"]),),weights)
                if key in seen:continue
                seen.add(key)
                units=advisor.allies(team,commander)
                yield key,(key,d["id"],units,spec,n,seed_for(SEED,d["id"]),80,rank,None,weights)


def resolved_cell(job):
    # All complete cells use the same seed series for their opponent. An unresolved cell
    # stays out of this table; the advisor can jointly replace seeds across the options.
    try:
        key, opponent, stats, *_ = _cell(job)
    except UnmodeledDecision:
        return job[0], job[1], None
    return key, opponent, stats

def run(inventory,catalog,opponents,table,memory,n,workers,ranks):
    from draft_advisor import Advisor
    advisor=Advisor(private=inventory,catalog=catalog,opponents=opponents,table=table,memory=memory)
    if not advisor.guides:raise ValueError("离线基准需要已初始化的公开目录和教学对手库")
    book=advisor.book
    tasks={k:j for rank in ranks for k,j in jobs_for(advisor,rank,n) if book.rows.get(k,{}).get("n",0)<n}
    print(f"需要计算 {len(tasks)} 格，每格 {n} 局 × 80 手",flush=True)
    unresolved = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (key, opp, stats) in enumerate(pool.map(resolved_cell, tasks.values()), 1):
            if stats is None:
                unresolved += 1
            else:
                book.rows[key]=dict(id=opp,n=stats["n"],expected_score=stats["expected_score"],win_rate=stats["win_rate"],
                                    wins=stats["wins"],avg_win_turns=stats.get("avg_win_turns"))
            if i%24==0:
                book.flush()
                print(f"完成 {i}/{len(tasks)}",flush=True)
    book.flush()
    if unresolved:
        print(f"{unresolved} 格存在未建模的出手局面，保留给翻牌时的共同种子补测。", flush=True)
    return len(tasks) - unresolved


def main():
    from match_learner import MEMORY
    p=argparse.ArgumentParser(description="为翻牌四五手与阴阳师生成完整80手基准表")
    p.add_argument("--inventory",type=Path,default=PRIVATE_DB);p.add_argument("--catalog",type=Path,default=PUBLIC_DB)
    p.add_argument("--opponents",type=Path,default=ROOT/"data/meta_opponents.json")
    p.add_argument("--table",type=Path,default=TABLE);p.add_argument("--memory",type=Path,default=MEMORY)
    p.add_argument("--samples",type=int,default=100);p.add_argument("--workers",type=int,default=min(8,os.cpu_count() or 1))
    p.add_argument("--rank",nargs="+",choices=["duel_2400","duel_celebrity"],default=["duel_2400","duel_celebrity"])
    a=p.parse_args()
    if a.samples<100 or a.workers<1:p.error("标准基准每格至少100局，至少一个进程")
    run(a.inventory,a.catalog,a.opponents,a.table,a.memory,a.samples,a.workers,a.rank)

if __name__=="__main__":main()
