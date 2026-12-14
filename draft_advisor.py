"""Instance-aware draft choices using full-turn benchmarks and paired simulations."""
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from statistics import fmean
from time import time

from draft_benchmarks import Benchmarks, TABLE, digest, signature
from policy_weights import load_weights
from match_learner import Experience, MatchMemory
from match_loadouts import COMMAND_SKILLS, GuideTeam, Worn, combatant, duel_base, fitted_enemy, inventory_lineup_pool
from match_sim import play_match, seed_for, UnmodeledDecision
from draft_pairing import paired_results
from draft_roster import closest_role, core_gaps, developed_instances, live_roster, priority, read_roles
from shikigami_registry import registry
from soul_inference import PRIVATE_DB, PUBLIC_DB, Panel, catalog_panel

BASE = ("鬼王酒吞童子", "禅心云外镜", "神无月")
PUBLIC_POOL = (*BASE, "封阳君", "阎魔", "神启荒", "彼岸花", "卑弥呼", "妖琴师", "帝释天", "不知火", "葛叶", "雪御前")
EXAMPLES = (
    ("琴茶抢速", ("妖琴师", "卑弥呼", "因幡辉夜姬", "时曜泷夜叉姬", "食灵")),
    ("坐地反打", ("葛叶", "禅心云外镜", "荒骷髅", "鬼王酒吞童子", "帝释天")),
    ("控制反打", ("葛叶", "封阳君", "帝释天", "不知火", "神启荒")),
)
MODES = ("auto", "ordinary", "ban")


@dataclass(frozen=True)
class Draft:
    ally: tuple = (None,) * 5
    enemy: tuple = (None,) * 5
    bans: tuple = (None, None)
    mode: str = "auto"
    ban_seen: bool = False
    commander: str | None = None

    def __post_init__(self):
        if len(self.ally) != 5 or len(self.enemy) != 5 or len(self.bans) != 2 or self.mode not in MODES:
            raise ValueError("翻牌需要双方各五个槽位与双方禁选位")

    @property
    def has_ban(self):
        return self.mode == "ban" or self.mode == "auto" and (self.ban_seen or any(self.bans))

    @property
    def excluded(self):
        return frozenset(filter(None, self.bans)) if self.has_ban else frozenset()


@dataclass(frozen=True)
class Suggestion:
    species: str
    instance: str
    label: str
    score: float | None
    tag: str
    samples: int


def best_template(revealed, templates):
    """Multiplicity matters when two cards of the same species have been revealed."""
    known = Counter(n for n in revealed if n)
    scores = [sum((known & Counter(team)).values()) for _, team in templates]
    return [i for i, s in enumerate(scores) if s == max(scores)]


class Advisor:
    def __init__(self, pool=None, *, private=PRIVATE_DB, catalog=PUBLIC_DB, opponents=None, base=BASE, memory=None, table=TABLE):
        self.catalog = Path(catalog)
        self.base = tuple(base)
        if len(self.base) != 3:
            raise ValueError("底盘须配置三个翻牌手次")
        self.custom_pool = pool is not None
        self.fallback = pool is None and not Path(private).is_file()
        if pool is None:
            pool = self.example_pool() if self.fallback else inventory_lineup_pool(private, catalog=catalog)
        self.pool = tuple(w for w in pool if w.species in registry.names and w.species not in COMMAND_SKILLS)
        planned=sorted((w for w in self.pool if w.planned_seat is not None),key=lambda w:w.planned_seat)
        if tuple(base)==BASE and len(planned)>=3:
            self.base=tuple(w.species for w in planned[:3])
        self.by_key = {w.key: w for w in self.pool}
        gaps={} if self.custom_pool or self.fallback else core_gaps(private,catalog)
        self.live_pool=self.pool if self.custom_pool else tuple(developed_instances(self.pool,self.base,gaps))
        self.recall_index={}
        self.recall_revision=None
        self.roles=read_roles(self.catalog)
        self.outcomes={}
        self.plan_commander=None
        if planned and not self.custom_pool:
            from contextlib import closing
            import sqlite3
            from draft_live import read_outcomes
            path=Path(private)
            plan=path.parent.parent/"results/soul-optimizer/TEAM-LOADOUTS.json"
            if plan.is_file():
                saved=json.loads(plan.read_text("utf-8-sig"))
                with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
                    valid=db.execute("SELECT 1 FROM inventory_snapshot WHERE account_key=? AND selected_data_sha256=?",
                                     (saved.get("account"),saved.get("snapshot"))).fetchone()
                if valid:
                    self.outcomes=read_outcomes(path,saved["snapshot"])
                    self.plan_commander=saved.get("commander")
                    index=saved.get('recall',{})
                    if index and index.get('loadouts')==digest(saved['outfits']):
                        self.recall_index=index
                        self.recall_revision=digest(index)
        if len(self.by_key) != len(self.pool):
            raise ValueError("候选池重复使用同一实例")
        path = Path(opponents) if opponents else self.catalog.with_name("meta_opponents.json")
        self.source_definitions=json.loads(path.read_text("utf-8-sig"))["opponents"] if path.is_file() and self.catalog.is_file() else []
        self.memory=MatchMemory(memory or Path(private).with_name("match_memory.sqlite"))
        self.book=Benchmarks(table)
        self.memory_revision=-1
        self.refresh()

    def refresh(self):
        self.book.refresh()
        revision=self.memory.path.stat().st_mtime_ns if self.memory.path.is_file() else None
        revision=(revision,int(time()//86400))
        if revision==self.memory_revision:return
        self.experience=Experience(self.memory.rows())
        self.evidence_revision=digest(self.experience.rows)
        self.definitions=self.experience.profiles(self.source_definitions,self.catalog)
        self.templates=[(d["name"],tuple(s["name"] for s in d["seats"])) for d in self.definitions] or list(EXAMPLES)
        self.guides=[GuideTeam(d,self.catalog) for d in self.definitions]
        self._ban_profiles={}
        self.memory_revision=revision

    @lru_cache(maxsize=160)
    def base_panel(self, name):
        if self.catalog.is_file():
            try:
                return duel_base(name, self.catalog)
            except (KeyError, ValueError):
                pass
        if name in registry.public_panels:
            return Panel(*registry.public_panels[name])
        return Panel(11300., 3030., 440., 112., .1, 1.5)

    @lru_cache(maxsize=160)
    def public_panel(self, name):
        p = self.base_panel(name)
        if name in COMMAND_SKILLS:
            return p
        return replace(p, hp=p.hp*1.65, attack=p.attack*1.65, speed=p.speed+62,
                       crit=min(1., p.crit+.35), defense=p.defense*1.25)

    def example_pool(self):
        return tuple(Worn("public-"+n, n, "散件", self.public_panel(n)) for n in PUBLIC_POOL)

    def name(self, token):
        return self.by_key[token].species if token in self.by_key else token

    def resolve(self, tokens, equipment=None):
        """Allocate explicit instances first, then unambiguous equipped sets before species-only OCR."""
        equipment=equipment or {}
        explicit=[k for k in tokens if k in self.by_key]
        if len(set(explicit))!=len(explicit):
            raise ValueError("同一已穿戴实例占用两个槽位")
        used=set(explicit)
        items={}
        for i,token in sorted(enumerate(tokens),key=lambda item:equipment.get(item[0]) is None):
            if not token:
                continue
            if token in self.by_key:
                item = self.by_key[token]
            else:
                choices = [w for w in self.pool if w.key not in used and w.species == token]
                item = max(choices, key=lambda w: (w.soul==equipment.get(i),w.planned_seat is not None,w.panel.speed), default=None)
                if item is None:
                    # A replay can belong to a different player. Keep that observable card.
                    item = Worn(f"seen-{i}-{token}", token, "散件", self.public_panel(token))
            used.add(item.key)
            items[i]=item
        return [items[i] for i in sorted(items)]

    def context(self,draft):
        if not draft.has_ban or not self.source_definitions:
            return self.experience,self.definitions,self.templates,self.guides
        key=tuple(sorted(draft.excluded))
        if key not in self._ban_profiles:
            exp=self.experience.ban_cohort(key)
            if not exp.rows:return self.experience,self.definitions,self.templates,self.guides
            defs=exp.profiles(self.source_definitions,self.catalog)
            self._ban_profiles[key]=(exp,defs,[(d["name"],tuple(s["name"] for s in d["seats"])) for d in defs],
                                     [GuideTeam(d,self.catalog) for d in defs])
        return self._ban_profiles[key]

    def advice_key(self,draft,task,weights):
        keys=iter(w.key for w in self.resolve(draft.ally))
        ally=tuple(next(keys) if n else None for n in draft.ally)
        state=(ally,draft.enemy,draft.bans if draft.has_ban else (),draft.commander,draft.has_ban)
        return digest([task,state,weights.values,self.base,self.evidence_revision,self.recall_revision,
                       [asdict(w) for w in self.pool],self.source_definitions])

    def cached_advice(self,draft,task,weights):
        if not self.book.advice:return ()
        rows=self.book.advice.get(self.advice_key(draft,task,weights),())
        return tuple(Suggestion(**row) for row in rows)

    def recommend_ban(self,draft=None,*,samples=4,seed=19,cancelled=lambda:False,weights=None,use_cache=True):
        draft=draft or Draft(mode="ban")
        if not draft.has_ban or draft.bans[0]:return ()
        self.refresh()
        weights=weights or load_weights()
        cached=self.cached_advice(draft,"ban",weights) if use_cache else ()
        if cached:return cached
        _,defs,templates,_=self.context(draft)
        observed=self.experience.ban_counts()
        relevance=Counter()
        for i in best_template(draft.enemy,templates):
            weight=defs[i]["memory_weight"] if defs else 1.
            for n in set(templates[i][1]):relevance[n]+=weight
        relevance.update(observed)
        choices=[]
        for name,_ in relevance.most_common():
            if cancelled():return ()
            if name in draft.excluded or name in {*draft.ally,*draft.enemy} or name not in registry.names:continue
            hypothetical=replace(draft,bans=(name,draft.bans[1]))
            cards=self.recommend(hypothetical,samples=samples,depth=80,seed=seed,cancelled=cancelled,
                                 _core_only=True,weights=weights,use_cache=use_cache)
            if cards:
                card=cards[0]
                choices.append(Suggestion(name,name,name,card.score,"禁选后首选·"+card.species,card.samples))
        choices.sort(key=lambda c:(-c.score,-relevance[c.species],c.species))
        return tuple(choices[:3])

    def enemy_sample(self, draft, rng):
        _,definitions,templates,guides=self.context(draft)
        ids = best_template(draft.enemy, templates)
        compatible = [i for i in ids if not set(templates[i][1]) & draft.excluded]
        pool=compatible or ids
        index=rng.choices(pool,weights=[definitions[i]["memory_weight"] for i in pool])[0] if guides else rng.choice(pool)
        title, names = templates[index]
        generated = list(guides[index].sample(rng)) if guides else []
        commander = generated.pop() if generated else combatant("神乐", self.public_panel("神乐"), "enemy", "EC")
        remaining = list(names)
        wanted = [self.model_for(n) if n else None for n in draft.enemy]
        if any(n and (n in draft.excluded or model is None) for n,model in zip(draft.enemy,wanted)):
            return title,None
        for n in wanted:
            if n in remaining:
                remaining.remove(n)
        fillers=iter(n for n in (*remaining,*PUBLIC_POOL) if n not in draft.excluded and n in registry.names)
        wanted=[n or next(fillers) for n in wanted]
        result = []
        for i, n in enumerate(wanted):
            original=draft.enemy[i]
            if original and original!=n:
                unit=fitted_enemy(n,self.base_panel(original),rng,f"E{i}")
            else:
                hit = next((j for j,u in enumerate(generated) if u.species == n), None)
                unit = generated.pop(hit) if hit is not None else fitted_enemy(n, self.base_panel(n), rng, f"E{i}")
            result.append(replace(unit, key=f"E{i}"))
        return title, (*result, commander)

    @lru_cache(maxsize=256)
    def model_for(self,name):
        return closest_role(name,self.roles)

    def approximations(self,draft):
        return tuple(dict.fromkeys(n for token in (*draft.enemy,*draft.ally) if token
                                   and (n:=self.name(token)) not in registry.names and self.model_for(n)))

    def allies(self,team,commander,*,live=False):
        units=tuple(replace(w,species=self.model_for(w.species)).unit(i) for i,w in enumerate(team))
        if live:
            from coach_commanders import commander_unit
            return units+(commander_unit(commander,"ally","AC"),)
        return units+(combatant(commander,self.public_panel(commander),"ally","AC"),)

    def preference(self,key):
        w=self.by_key.get(key)
        return priority(w,self.base) if w else (99,99,-self.public_panel(key).speed)

    def lineups(self,draft,*,live=False,wide=False):
        fixed = self.resolve(draft.ally)
        if any(not self.model_for(w.species) or w.species in draft.excluded for w in fixed):
            return
        used = {w.key for w in fixed}
        free = [w for w in (self.live_pool if live else self.pool) if w.key not in used and w.species not in draft.excluded]
        if live and not self.custom_pool:
            from draft_live import opening_answer, opening_threat
            from ladder_recall import recall_pool
            threat=opening_threat(self,draft)
            free=list(recall_pool(self.live_pool,draft,self.recall_index,self.base,used,
                                  limit=len(self.live_pool) if wide else 16,
                                  opening=lambda w:bool(opening_answer(w,threat))))
        position = next((i for i,v in enumerate(draft.ally) if not v), 5)
        if position == 5 and draft.commander:
            return
        base_name = self.base[position] if position < 3 else None
        if base_name in draft.excluded:
            base_name = None
        # Leave a non-banned later mandatory pick available when replacing a banned opener.
        reserved = Counter(n for i,n in enumerate(self.base) if position < i and not draft.ally[i] and n not in draft.excluded)
        counts = Counter(w.species for w in free)
        free.sort(key=lambda w: (w.species not in self.base, w.planned_seat is None, -w.panel.speed, w.key))
        candidates = [w for w in free if counts[w.species] > reserved[w.species]] if position < 5 else list(COMMAND_SKILLS)
        if live and position==5:
            from coach_commanders import PRESETS
            candidates=list(PRESETS)
        from ladder_recall import orb_provider, supply_replacement
        if supply_replacement(draft,self.base,position):
            providers=[w for w in candidates if orb_provider(w.species,w.soul)]
            if providers:
                regular=[w for w in providers if w.species in ("因幡辉夜姬","流光追月神","不知火")]
                candidates=regular or providers
        if not candidates:
            return
        for choice in candidates:
            team = list(fixed)
            commander = choice if position == 5 else draft.commander or "神乐"
            if position < 5:
                team.append(choice)
            for i,n in enumerate(self.base):
                if i > position and not draft.ally[i]:
                    w = next((u for u in free if u.species==n and u not in team), None)
                    if w is None and n=="神无月" and n in draft.excluded:
                        supply=[u for u in free if u not in team and orb_provider(u.species,u.soul)]
                        w=next((u for u in supply if u.species in ("因幡辉夜姬","流光追月神","不知火")),
                               next(iter(supply),None))
                    if w:
                        team.append(w)
            # Complete a snapshot-bound recommendation with its remaining real instances, in seat order.
            fill=sorted(free,key=lambda x:(x.planned_seat is None,
                        x.planned_seat if x.planned_seat is not None else 5,
                        x.species!="神启荒",x.species!="封阳君"))
            for w in fill:
                if len(team) == 5:
                    break
                if w not in team:
                    team.append(w)
            if len(team) != 5 or len({w.key for w in team}) != 5:
                continue
            name=commander if position==5 else choice.species
            yield choice,tuple(team),commander,"固定底盘" if name==base_name else None

    def recommend(self,draft,*,samples=None,depth=None,seed=19,cancelled=lambda:False,_core_only=False,weights=None,
                  use_cache=True,_table_candidates=None):
        if samples is None and depth is None and not self.custom_pool and not _core_only:
            from draft_live import prepare, refine
            from time import monotonic
            deadline=monotonic()+1.40
            self.refresh()
            screen=prepare(self,draft,weights=weights,use_cache=use_cache,lookup_cells=True)
            return refine(self,draft,screen,deadline,seed=seed,weights=weights,cancelled=cancelled)
        self.refresh()
        weights=weights or load_weights()
        cached=self.cached_advice(draft,"pick",weights) if use_cache and not _core_only and _table_candidates is None else ()
        if cached:return cached
        position=next((i for i,n in enumerate(draft.ally) if not n),5)
        broken=bool(set(self.base) & draft.excluded)
        experience,definitions,templates,guides=self.context(draft)
        samples=(10 if position>=3 or broken else 4) if samples is None else samples
        depth=(80 if position>=3 else 16) if depth is None else depth
        if samples<1 or depth<1:raise ValueError("对阵采样数和深度必须为正")
        if position>=3 or broken:depth=max(80,depth)
        candidates=list(self.lineups(draft)) if _table_candidates is None else _table_candidates
        if _core_only and any(c[3] for c in candidates):candidates=[c for c in candidates if c[3]]
        if not candidates:return ()
        rank="duel_celebrity" if draft.has_ban else "duel_2400"
        ids=best_template(draft.enemy,templates)
        reveals=Counter(n for n in draft.enemy if n)
        admitted=[i for i in ids if not set(templates[i][1])&draft.excluded and not (reveals-Counter(templates[i][1]))]
        exact=bool(use_cache and admitted and guides and (position>=3 or draft.has_ban))
        if exact:
            fitted={}
            for _,team,comm,_ in candidates:
                for i in admitted:
                    d=definitions[i]
                    key=signature(team,comm,self.public_panel(comm),d,rank,guides[i].bases+(self.base_panel(d["commander"]),),weights)
                    cell=self.book.rows.get(key,{})
                    if cell.get("n",0)>=100:fitted[tuple(w.key for w in team),comm,i]=cell
            # Compare like with like. Partial cache coverage never competes against high-variance estimates.
            exact=all((tuple(w.key for w in team),comm,i) in fitted for _,team,comm,_ in candidates for i in admitted)
        if _table_candidates is not None and use_cache and not exact:return ()
        theme=templates[max(admitted,key=lambda i:definitions[i]["memory_weight"])][0] if exact else None
        sampled={}
        if not exact:
            entries={}
            for _,team,comm,_ in candidates:
                key=tuple(w.key for w in team),comm
                if key not in entries:
                    entries[key]=self.allies(team,comm)
            def trial_batch(indices):
                worlds=[]
                for j in indices:
                    if cancelled():return []
                    trial_seed=seed_for(seed,str(j))
                    title,enemy=self.enemy_sample(draft,Random(trial_seed))
                    if not enemy:raise ValueError("缺少可评估的对手阵容")
                    worlds.append((j,trial_seed,title,enemy))
                matrix=[]
                for ally in entries.values():
                    scores=[]
                    for j,trial_seed,title,enemy in worlds:
                        if cancelled():return []
                        try:
                            game=play_match(ally,enemy,Random(trial_seed),max_turns=depth,swap_tie_order=bool(j%2),
                                            rank=rank,ally_policy=weights,enemy_policy=weights)
                        except UnmodeledDecision:
                            scores.append(None)
                        else:
                            scores.append((title,float(game.outcome=="win"),game.score,getattr(game,"turns",depth)))
                    matrix.append(scores)
                return matrix
            samples_by_choice,rejected=paired_results(samples,len(entries),trial_batch,cancelled=cancelled)
            if not samples_by_choice:return ()
            sampled=dict(zip(entries,samples_by_choice))
            theme=Counter(row[0] for row in samples_by_choice[0]).most_common(1)[0][0]
        options=[]
        tie_break={}
        for choice,team,comm,fixed in candidates:
            if cancelled():return ()
            lineup=[w.species for w in team]
            if exact:
                values=[];expected=[];mix=[];winning_turns=[];count=0
                for i in admitted:
                    cell=fitted[tuple(w.key for w in team),comm,i];d=definitions[i]
                    values.append(experience.calibrated(cell["win_rate"],lineup,comm,d["id"],definitions))
                    expected.append(cell["expected_score"])
                    mix.append(d["memory_weight"]);count+=cell["n"]
                    turns=cell.get("avg_win_turns")
                    if turns is not None:winning_turns.append((turns,cell["wins"]*d["memory_weight"]))
                score=sum(v*w for v,w in zip(values,mix))/sum(mix)
                secondary=sum(v*w for v,w in zip(expected,mix))/sum(mix)
                pace=sum(v*w for v,w in winning_turns)/sum(w for _,w in winning_turns) if winning_turns else float("inf")
                tag="80手基准"
            else:
                scores=[];expected=[];winning_turns=[];count=samples
                for title,win,value,turns in sampled[tuple(w.key for w in team),comm]:
                    ident=next((d["id"] for d in definitions if d["name"]==title),None)
                    scores.append(experience.calibrated(win,lineup,comm,ident,definitions) if ident else win)
                    expected.append(value)
                    if win:winning_turns.append(turns)
                pace=fmean(winning_turns) if winning_turns else float("inf")
                score=fmean(scores);secondary=fmean(expected);tag=f"{depth}手抽样"+(f"·共同剔除{rejected}" if rejected else "")
            name=comm if position==5 else choice.species
            approx=self.approximations(draft)
            if approx:tag+="·含近似位["+"、".join(approx)+"]"
            tie_break[comm if position==5 else choice.key]=(-secondary,pace)
            options.append(Suggestion(name,comm if position==5 else choice.key,comm if position==5 else choice.label,
                                      score,fixed or "对阵"+theme+"·"+tag,count))
        options.sort(key=lambda r:(r.tag!="固定底盘",-r.score,*tie_break[r.instance],*self.preference(r.instance)))
        best={}
        for opt in options:best.setdefault(opt.species,opt)
        return tuple(best.values())[:3]




