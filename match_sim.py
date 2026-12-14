"""Full fixed-loadout matches. Run python match_sim.py --help for the local matrix CLI."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import blake2b
import json
from math import sqrt
import os
from pathlib import Path
from random import Random
from statistics import fmean, variance
from time import perf_counter

from action_evaluator import _play, _policy, _position_value, legal_actions
from combat_sim import Battle
from duel_ranks import RANK_PROFILES, RANK_NOTES, rank_profiles
from policy_weights import load_weights
from match_loadouts import COMMAND_SKILLS, GuideTeam, combatant, inventory_lineup_pool
from shikigami_registry import registry
from soul_inference import PRIVATE_DB, PUBLIC_DB, catalog_panel

ROOT = Path(__file__).resolve().parent
DEFAULT_SPECIES = ("鬼王酒吞童子", "神无月", "禅心云外镜", "封阳君", "神启荒")
# Public duel roles used solely for deterministic coverage when the matrix is capped.
DUEL_PRIORITY = ("阎魔","彼岸花","因幡辉夜姬","葛叶","卑弥呼","神堕八岐大蛇","梦引蝴蝶精",
                 "麓铭大岳丸","心友犬神","千姬","稻荷神御馔津","伊邪那美","夜溟彼岸花")
PRIVATE_RESULT = ROOT / "results" / "match-sim"


class UnmodeledDecision(ValueError):
    """The kernel has no executable command in this live position."""


@dataclass(frozen=True)
class MatchResult:
    score: float
    outcome: str
    terminal: bool
    turns: int
    first_actor: str
    opening_survival: float | None = None


def _validate_team(units):
    if (len(units)!=6 or sum(u.unit_kind=="shikigami" for u in units)!=5
            or sum(u.unit_kind in {"onmyoji","hero"} for u in units)!=1):
        raise ValueError("一队须为五个式神实例和一名阴阳师或英杰")
    if len({u.key for u in units})!=6 or len({u.side for u in units})!=1:
        raise ValueError("队内实例键必须相异且阵营一致")
    for u in units:
        if u.species in registry.names:
            continue
        # Only admit the complete local commander preset, never an arbitrary kit or a placeholder.
        from coach_commanders import PRESETS, commander_unit
        if u.species not in PRESETS or u!=commander_unit(u.species,u.side,u.key):
            raise ValueError("仅接受已注册角色")


def play_match(ally_units, enemy_units, rng, *, max_turns=80, swap_tie_order=False, rank="duel_2400", modifiers=None,
               ally_policy=None, enemy_policy=None, cancelled=None):
    """Order swap changes only insertion order; Combat owns all initial gauges and speed."""
    ally,enemy = tuple(ally_units),tuple(enemy_units)
    _validate_team(ally)
    _validate_team(enemy)
    if type(max_turns) is not int or max_turns<=0 or ally[0].side==enemy[0].side:
        raise ValueError("须有两个阵营和正数回合上限")
    battle = Battle(enemy+ally if swap_tie_order else ally+enemy, rng=rng,
                    rank=rank, rank_profiles={rank: modifiers or RANK_PROFILES[rank]})
    default = load_weights() if ally_policy is None or enemy_policy is None else None
    policies = {ally[0].side: ally_policy or default, enemy[0].side: enemy_policy or default}
    first = battle.next_actor
    openers = {u.key:u.guide_opener for u in enemy if u.guide_opener}
    observing_opening = bool(openers)
    opening_survival = None
    fighters = [u.key for u in ally if u.unit_kind=="shikigami"]
    turns = 0
    while turns<max_turns and battle.next_actor is not None:
        if cancelled is not None and cancelled():
            raise TimeoutError("本次配对推演已截止")
        options = legal_actions(battle)
        if not options:
            raise UnmodeledDecision(f"已注册角色缺少合法出手：{battle.next_actor}")
        actor = battle.next_actor
        opener = openers.pop(actor,None) if not battle._open.rift else None
        if opener and not battle._teams.lotus.get(actor):
            name, recipient = opener
            scripted = tuple(a for a in options if a.skill_name==name and
                             (recipient is None or a.target_key and battle._units[a.target_key].species==recipient))
            options = scripted or options
        _play(battle, _policy(battle, options, policies[battle._units[actor].side]))
        turns += 1
        if observing_opening and turns<=12:
            # Equal-win pressure matchups prefer surviving the opponent's opening rotation.
            health = [battle.hp_of(k)/battle.max_hp_of(k) for k in fighters]
            alive = sum(h>0 for h in health)
            condition = (alive + sum(health)) / (2*len(health))
            opening_survival = min(condition,opening_survival if opening_survival is not None else 1.)
    side = ally[0].side
    if battle.next_actor is None:
        score = battle.terminal_score(side)
        return MatchResult(score, "draw" if score == .5 else "win" if score else "loss", True, turns, first, opening_survival)
    score = _position_value(battle,side)
    return MatchResult(score, "draw" if .45<score<.55 else "win" if score>=.55 else "loss", False, turns, first, opening_survival)


def standard_error(values):
    """Fixed orientation is a stratum, with independent seeds inside each stratum."""
    n = len(values)
    if n<2:
        return None
    if n<4:
        return sqrt(variance(values)/n)
    return sqrt(sum(len(group)*variance(group) for group in (values[::2],values[1::2])))/n


def seed_for(seed, label):
    return int.from_bytes(blake2b(f"{seed}/{label}".encode(),digest_size=8).digest(),"big")


def _series(ally_builder, enemy_spec, n, seed, max_turns, rank="duel_2400", modifiers=None, weights=None):
    if type(n) is not int or n < 1:
        raise ValueError("n must be positive")
    stream = Random(seed)
    results = []
    for i in range(n):
        gear_seed, battle_seed = stream.getrandbits(128), stream.getrandbits(128)
        enemy = enemy_spec.sample(Random(gear_seed))
        results.append(play_match(ally_builder(),enemy,Random(battle_seed),max_turns=max_turns,
                                  swap_tie_order=bool(i%2), rank=rank, modifiers=modifiers,ally_policy=weights,enemy_policy=weights))
    scores = [m.score for m in results]
    wins = [int(m.outcome=="win") for m in results]
    counts = Counter(m.outcome for m in results)
    stats = dict(expected_score=fmean(scores),win_rate=fmean(wins),std_error=standard_error(scores),
                 win_rate_se=standard_error(wins),wins=sum(wins),draws=counts["draw"],losses=counts["loss"],
                 terminal_rate=fmean(m.terminal for m in results),avg_turns=fmean(m.turns for m in results),
                 avg_win_turns=fmean(m.turns for m in results if m.outcome=="win") if any(wins) else None,
                 n=n, terminal_wins=sum(m.terminal and m.outcome=="win" for m in results),
                 terminal_losses=sum(m.terminal and m.outcome=="loss" for m in results),
                 first_actors=dict(Counter(m.first_actor for m in results)))
    return stats,scores,wins


def matchup_winrate(ally_builder, enemy_spec, n=100, *, seed=0, max_turns=80, rank="duel_2400", modifiers=None):
    """Return W/n and continuous expected score. An odd n gives the original order one extra trial."""
    return _series(ally_builder,enemy_spec,n,seed,max_turns,rank,modifiers)[0]


@dataclass(frozen=True)
class Lineup:
    heroes: tuple
    commander: str
    change: str = "基准"

    def __post_init__(self):
        if len(self.heroes)!=5 or len({h.key for h in self.heroes})!=5:
            raise ValueError("需要五个不同的 hero_key")
        if self.commander not in COMMAND_SKILLS:
            raise ValueError(f"不支持的阴阳师：{self.commander}")

    def units(self, commander_panel):
        return (*[h.unit(i) for i,h in enumerate(self.heroes)],
                combatant(self.commander,commander_panel,"ally","AC"))


def select_base(pool,selectors=None):
    chosen = []
    for name in selectors or DEFAULT_SPECIES:
        exact = [h for h in pool if name in (h.key,h.label)]
        matches = exact or [h for h in pool if h.species==name]
        if not selectors and name=="鬼王酒吞童子":
            matches = sorted((h for h in matches if h.soul=="火灵"),key=lambda h:-h.panel.speed)[:1]
        if not selectors and name=="神启荒":
            matches = sorted((h for h in matches if h.soul=="地藏像"),key=lambda h:-h.panel.attack)[:1]
        if not selectors and not matches:
            matches=sorted((h for h in pool if h.species==name),key=lambda h:-h.panel.speed)[:1]
        if not selectors and len(matches)>1:
            matches=matches[:1]
        if len(matches)!=1:
            raise ValueError(f"{name} 匹配 {len(matches)} 个实例。用 --list-pool 选择唯一标签或 hero_key。")
        chosen.append(matches[0])
    if len(chosen)!=5 or len({h.key for h in chosen})!=5:
        raise ValueError("基准阵容需要五个不同的 hero_key")
    return tuple(chosen)


def candidate_lineups(pool,base,commanders=("神乐",),*,limit=50):
    """Include every single swap for each admitted instance; never cap copies of a species."""
    if not 1<=limit<=50 or not commanders or len(set(commanders))!=len(commanders) or len(commanders)>limit:
        raise ValueError("阴阳师列表或候选上限无效")
    base = tuple(base)
    rows = [Lineup(base,name,"基准" if i==0 else f"阴阳师→{name}") for i,name in enumerate(commanders)]
    used = {h.key for h in base}
    if len({h.key for h in pool})!=len(pool) or not used.issubset({h.key for h in pool}):
        raise ValueError("实例键重复或基准实例不在候选池")
    names = {h.species for h in base}
    rank = {s:i for i,s in enumerate(DUEL_PRIORITY)}
    remaining = sorted((h for h in pool if h.key not in used and h.species in registry.names),
                       key=lambda h:(h.species not in names,rank.get(h.species,len(rank)),h.species,-h.panel.speed,h.key))
    count = min(len(remaining),(limit-len(rows))//5)
    for hero in remaining[:count]:
        for i,old in enumerate(base):
            seats = (*base[:i],hero,*base[i+1:])
            rows.append(Lineup(seats,commanders[0],f"{old.label} → {hero.label}"))
    return rows, remaining[count:]


def unique_warnings(units):
    by_species = Counter(u.species for u in units)
    warnings = {}
    for u in units:
        if by_species[u.species]<2 or u.species in warnings:
            continue
        labels = list(dict.fromkeys(s.unique_effect for s in u.skills if getattr(s,"unique_effect",None)))
        if labels:
            warnings[u.species] = f"{u.species}×{by_species[u.species]}：唯一效果，双上只生效一份（同队多份同理）："+"、".join(labels)
    return list(warnings.values())


def _cell(job):
    index, opp_id, units, spec, n, seed, turns, rank, modifiers, *policy = job
    start = perf_counter()
    stats,scores,wins = _series(lambda:units,spec,n,seed,turns,rank,modifiers,*policy)
    return index,opp_id,stats,scores,wins,perf_counter()-start


def main(argv=None):
    parser = argparse.ArgumentParser(description="固定穿戴的6v6阵容对比；结果保存在本地 results/match-sim")
    parser.add_argument("--base-lineup",nargs="+",help="五个实例标签或键，可用逗号或空格分隔")
    parser.add_argument("--onmyoji",nargs="+",default=["神乐"],help="首位参与全部单换，其余对照基准五人")
    parser.add_argument("--inventory",type=Path,default=PRIVATE_DB)
    parser.add_argument("--catalog",type=Path,default=PUBLIC_DB)
    parser.add_argument("--opponents",type=Path,default=ROOT/"data"/"meta_opponents.json")
    parser.add_argument("--account",help="多账号本地库须显式选择账号")
    parser.add_argument("--list-pool",action="store_true")
    parser.add_argument("--owned-max",nargs="+",default=[],help="记录已确认养满的角色，仍以实穿六件筛选实例")
    parser.add_argument("--limit",type=int,default=50)
    parser.add_argument("--n",type=int,default=100)
    parser.add_argument("--max-turns",type=int,default=80)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--workers",type=int,default=min(8,os.cpu_count() or 1))
    parser.add_argument("--rank",choices=RANK_PROFILES,default="duel_2400")
    parser.add_argument("--rank-hp",type=float,help="覆盖生命倍率并在报告中留痕")
    parser.add_argument("--rank-heal",type=float)
    parser.add_argument("--rank-shield",type=float)
    parser.add_argument("--unique-species",action="store_true",help="仅评估同队式神种类不重复的原候选")
    parser.add_argument("--output",type=Path,default=PRIVATE_RESULT)
    args = parser.parse_args(argv)
    rank = args.rank
    modifiers = rank_profiles(rank, args.rank_hp, args.rank_heal, args.rank_shield)[rank]
    try:
        if not args.output.resolve().is_relative_to(PRIVATE_RESULT.resolve()):
            raise ValueError('个人配装结果须写入 results/match-sim 目录')
        pool = inventory_lineup_pool(args.inventory,account=args.account,catalog=args.catalog)
        if args.list_pool:
            for h in pool:
                print(h.label,h.key)
            return
        if args.n < 2 or args.max_turns < 1 or args.workers < 1:
            raise ValueError("矩阵至少需要两局，回合上限和进程数须为正数")
        def split_args(values):
            return [s.strip() for v in values for s in v.replace("，",",").split(",") if s.strip()]
        base = select_base(pool,split_args(args.base_lineup) if args.base_lineup else None)
        rows,omitted = candidate_lineups(pool,base,split_args(args.onmyoji),limit=args.limit)
        ids = [i for i,row in enumerate(rows) if not args.unique_species or len({h.species for h in row.heroes}) == 5]
        if not ids or ids[0] != 0:
            raise ValueError("同名过滤下基准阵容含重复式神")
        rows = [rows[i] for i in ids]
        if not args.opponents.is_file() or not args.catalog.is_file():
            raise ValueError("请准备本地公开角色目录及对手配置；内存夹具可运行 python -m unittest test_match_sim")
        data = json.loads(args.opponents.read_text(encoding="utf-8-sig"))
        opponents = data["opponents"]
        if not opponents or len(set(d["id"] for d in opponents))!=len(opponents):
            raise ValueError("对手配置为空或ID重复")
        teams = {d["id"]:GuideTeam(d,args.catalog) for d in opponents}
        units = [row.units(catalog_panel(row.commander,args.catalog)) for row in rows]
        jobs = [(i,k,u,t,args.n,seed_for(args.seed,k),args.max_turns,rank,modifiers)
                for i,u in enumerate(units) for k,t in teams.items()]
        benchmark = _cell(jobs[0])  # isolated wall clock, including fresh enemy gear on each trial
        print(f"基准 × {jobs[0][1]}：{benchmark[-1]:.3f}s；共 {len(jobs)} 格 × {args.n} 局",flush=True)
        if args.workers==1:
            cells = [benchmark,*map(_cell,jobs[1:])]
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                cells = [benchmark,*executor.map(_cell,jobs[1:])]
        from match_report import write_report
        write_report(args.output,data,pool,rows,omitted,units,cells,args.n,args.max_turns,args.seed,
                     split_args(args.owned_max), row_ids=ids, rank_info=dict(name=rank, **vars(modifiers), note=RANK_NOTES[rank]),
                     unique_species=args.unique_species)
        print(f"已写入 {args.output}")
    except (ValueError,FileNotFoundError,KeyError) as exc:
        parser.exit(2,f"{exc}\n")


if __name__=="__main__":
    main()
