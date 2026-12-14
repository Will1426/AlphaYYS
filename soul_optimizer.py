"""Search real mutually exclusive gear, then rerank with paired 6v6 simulations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from math import sqrt
import json
import os
from pathlib import Path
from statistics import fmean
from time import perf_counter

from match_loadouts import GuideTeam
from match_sim import Lineup, _cell, select_base, seed_for, standard_error
from calculator_search import main_stat
from optimizer_crit import crit_rule
from optimizer_inventory import load_inventory
from optimizer_search import DEFAULTS, Role, Search, disjoint, fits, joint_assign, make_outfit, ordered
from soul_inference import PRIVATE_DB, PUBLIC_DB, catalog_panel

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "soul-optimizer"


@dataclass
class Plan:
    code: str
    label: str
    heroes: tuple
    outfits: tuple

    def __post_init__(self):
        if len(self.outfits) != 5 or not disjoint(self.outfits):
            raise ValueError("五人方案必须包含30件互不冲突的御魂")

    def units(self, commander):
        return Lineup(tuple(replace(h, panel=o.panel, soul=o.four) for h, o in zip(self.heroes, self.outfits)),
                      "神乐").units(commander)


def plan_key(outfits):
    return tuple(tuple(item.identity for item in outfit.items) for outfit in outfits)


def team_plans(inv, heroes, label, mode, top_k, width, settings=None):
    settings = settings or {}
    species = [h.species for h in heroes]
    role_cfg = settings.get("roles", {})
    roles = []
    for h in heroes:
        values = {**asdict(DEFAULTS[h.species]), **role_cfg.get(h.species, {}), **role_cfg.get(h.key, {})}
        rule = crit_rule(h.species, values["objective"])
        values["min_crit"] = max(values["min_crit"], rule.minimum)
        values["sets"] = tuple(values["sets"])
        if values["max_speed"] is None:
            values["max_speed"] = float("inf")
        roles.append(Role(**values))
    def seat(name):
        return next(i for i, h in enumerate(heroes) if name in (h.key, h.species))
    # Opening support > sweeper. The control opener precedes supports in L16.
    chain = [(i, species.index("神启荒")) for i in range(5) if species[i] != "神启荒"]
    if "阎魔" in species:
        chain += [(species.index("阎魔"), i) for i in range(5) if species[i] != "阎魔"]
    if "order" in settings:
        chain = [(seat(a), seat(b)) for a, b in settings["order"]]
    pool = inv.eligible({h.key for h in heroes}, mode)
    searches = [Search(inv.bases[h.key], pool, inv.bonuses, r, width) for h, r in zip(heroes, roles)]
    current = tuple(make_outfit(inv.bases[h.key], inv.worn[h.key], inv.bonuses, r) for h, r in zip(heroes, roles))
    base = Plan(label+"-0", "原配装", heroes, current)
    seen = {plan_key(current)}
    solos, joint = [], []

    def add(dest, outfits, name):
        key = plan_key(outfits)
        if (key not in seen and disjoint(outfits) and ordered(outfits, chain)
                and all(not r.slot4_main or main_stat(o.items[3])==r.slot4_main for o,r in zip(outfits,roles))
                and all(o.panel.crit >= roles[i].min_crit - 1e-12 for i,o in enumerate(outfits))
                and all(o == current[i] and not settings.get("strict_all") or fits(o, roles[i]) for i, o in enumerate(outfits))):
            seen.add(key)
            dest.append((name, tuple(outfits)))

    options = []
    for i, search in enumerate(searches):
        blocked = set().union(*(o.ids for j, o in enumerate(current) if j != i))
        choices = search.candidates(blocked, k=8)
        options.append(choices)
        for o in choices:
            mixed = list(current)
            mixed[i] = o
            add(solos, mixed, "单换" + species[i] + "·" + o.four)
    # First assign the hardest demand, then let the remaining heroes use the actual
    # residual inventory. Re-running their frontiers exposes dominated alternatives.
    first = species.index("阎魔" if "阎魔" in species else "封阳君")
    damage = species.index("神启荒")
    full_fast = searches[first].candidates(k=4)
    targeted = []
    if species[first] == "阎魔" and full_fast:
        best = full_fast[0]
        original = current[first]
        slots = [s for s in range(6) if best.items[s] != original.items[s]]
        # Explore at most 64 subsets of six independently optimal slot replacements.
        # A teammate giving up a piece receives the opener's old piece in that slot.
        owners = {g.identity: i for i, o in enumerate(current) for g in o.items}
        alternatives = []
        for length in range(1, len(slots)+1):
            for subset in combinations(slots, length):
                kit = [list(o.items) for o in current]
                affected = {first}
                for s in subset:
                    new = best.items[s]
                    donor = owners.get(new.identity)
                    if donor is not None and donor != first:
                        kit[donor][s] = original.items[s]
                        affected.add(donor)
                    kit[first][s] = new
                team = list(current)
                for i in affected:
                    team[i] = make_outfit(inv.bases[heroes[i].key], kit[i], inv.bonuses, roles[i])
                if ordered(team, chain) and all(fits(team[i], roles[i]) for i in affected):
                    swaps = sum(len(o.ids-c.ids) for o,c in zip(team,current))
                    alternatives.append((team[first].panel.speed, swaps, team))
        for threshold in (287., best.panel.speed, 286.):
            valid = sorted((entry for entry in alternatives if entry[0] >= threshold-1e-8),
                           key=lambda x:(x[1], -x[0]))
            if valid:
                add(targeted, valid[0][2], f"阎魔{threshold:.2f}速·逐槽少换件")
    best_fours = []
    if species[first] == "阎魔" and roles[first].objective == "fast" and roles[first].max_speed == float("inf") and not roles[first].min_crit:
        best_fours = searches[first].fastest_four_pieces(allowed=roles[first].sets or None)
        frozen = set().union(*(o.ids for i, o in enumerate(current) if i != first))
        constrained = searches[first].fastest_four_pieces(frozen, roles[first].sets or None)
        for new in constrained[:2]:
            team = list(current)
            team[first] = new
            add(targeted, team, "阎魔四件套提速·" + new.four)
    for j in range(min(3, len(full_fast))):
        team = {first: full_fast[j]}
        order = [damage, 1, 0, 2] if j != 1 else [0, 2, 1, damage]
        for i in order:
            if i in team:
                continue
            blocked = set().union(*(o.ids for o in team.values()))
            choices = searches[i].candidates(blocked, k=4)
            if not choices:
                break
            # Vary the fours across coordinated teams rather than only reordering copies.
            team[i] = choices[min(j if i != damage else 0, len(choices)-1)]
        if len(team) == 5:
            add(joint, [team[i] for i in range(5)], "五人协同·" + species[first] + "优先")
    # Keep the original four-piece engine while reallocating survivability / speed.
    compatible = []
    for choices, old in zip(options,current):
        matching = [o for o in choices if o.four == old.four]
        compatible.append(matching)
    preserved = joint_assign(compatible, chain, width=32)
    for team in preserved[:1]:
        add(joint, team, "原四件套搭配·五人配速")
    for team in joint_assign(options, chain, width=32):
        add(joint, team, "五人协同·联合束搜索")

    # Opening orbs/layers from two Fire Spirits or two Oils do not stack. Both
    # wearers keep their real panels. Compare actual alternatives on either holder
    # without changing the other four loadouts or forbidding a duplicate set.
    opening_alternatives = []
    for _, team in joint[:4]:
        unique = {"火灵", "油赤子"}
        for i, o in enumerate(team):
            others = [t for j,t in enumerate(team) if j != i]
            occupied = {t.four for t in others} & unique
            if o.four not in occupied:
                continue
            blocked = set().union(*(t.ids for t in others))
            feasible = [t for t in searches[i].candidates(blocked, k=10) if t.four not in occupied]
            original_set = next((t for t in feasible if t.four == current[i].four), None)
            for alt in dict.fromkeys([x for x in (original_set, *feasible[:1]) if x]):
                proposal = list(team)
                proposal[i] = alt
                add(opening_alternatives, proposal, "协同配速·" + species[i] + o.four + "换" + alt.four)
    # Reserve distinct simulations for the speed/control seat, all five single-slot
    # changes if budget permits, and the strongest coordinated packages.
    priority = [first, damage, 1, 2, 0]
    singles = []
    for i in dict.fromkeys(priority):
        match = next((p for p in solos if p[1][i] != current[i]), None)
        if match:
            singles.append(match)
    selected = []
    if singles:
        selected.append(singles[0])
    if joint:
        selected.append(joint[0])
    selected.extend(targeted)
    selected.extend(opening_alternatives[:6])
    selected.extend(p for p in joint if p[0] == "原四件套搭配·五人配速")
    selected.extend(singles[1:])
    if len(joint) > 1:
        selected.extend(p for p in joint[1:3] if p not in selected)
    # Retain an alternate control four-piece and same-set upgrades as combat
    # comparisons, even when a pure bulk metric prefers another four-piece.
    for i in dict.fromkeys(priority):
        strategic = ("钟灵" if species[i] == "封阳君" else heroes[i].soul)
        extra = next((p for p in solos if p[1][i] != current[i] and p[1][i].four == strategic and p not in selected), None)
        if extra:
            selected.append(extra)
    selected += [p for p in solos if p not in selected]
    rows = [base] + [Plan(f"{label}-{i}", name, heroes, outfits)
                     for i, (name, outfits) in enumerate(selected[:top_k], 1)]
    return rows, dict(eligible=len(pool), roles={h.species: {**asdict(r), "max_speed":
        None if r.max_speed == float("inf") else r.max_speed} for h, r in zip(heroes, roles)},
        speed_order=[[species[i], species[j]] for i, j in chain],
        unrestricted_speed_bound=(full_fast[0].panel.speed if species[first] == "阎魔" and
                                 not roles[first].sets and roles[first].max_speed == float("inf") and full_fast else None),
        fastest_four_piece_speeds={o.four: o.panel.speed for o in best_fours},
        candidates_single=len(solos), candidates_team=len(joint)+len(opening_alternatives))


def paired(values, reference):
    if len(values) != len(reference) or len(values) < 4:
        raise ValueError("至少需要四对同种子结果")
    diff = [a-b for a, b in zip(values, reference)]
    mean = fmean(diff)
    se = standard_error(diff)
    return dict(delta=mean, se=se, ci95=[max(-1., mean-1.96*se), min(1., mean+1.96*se)])


def paired_wins(values, reference, same=False):
    result = paired(values, reference)
    if same:
        return result
    # Discordant outcomes retain the pairing, including when no wins flipped.
    n = len(values)
    z = 2.241403  # two two-sided 97.5% Wilson intervals (Bonferroni)
    def bounds(count):
        p = count/n
        den = 1 + z*z/n
        middle = (p + z*z/(2*n))/den
        radius = z * sqrt(p*(1-p)/n + z*z/(4*n*n))/den
        return max(0., middle-radius), min(1., middle+radius)
    up = bounds(sum(a > b for a,b in zip(values,reference)))
    down = bounds(sum(a < b for a,b in zip(values,reference)))
    result["ci95"] = [up[0]-down[1], up[1]-down[0]]
    return result


def evaluate(plans, definitions, catalog, rollouts, workers, seed, max_turns):
    specs = {d["id"]: GuideTeam(d, catalog) for d in definitions}
    commander = catalog_panel("神乐", catalog)
    jobs = [(p.code, k, p.units(commander), spec, rollouts, seed_for(seed, k), max_turns, "duel_2400", None)
            for p in plans for k, spec in specs.items()]
    if workers == 1:
        cells = list(map(_cell, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            cells = list(executor.map(_cell, jobs))
    lookup = {(code, opp): (stats, s, w) for code, opp, stats, s, w, _ in cells}
    result = {}
    for plan in plans:
        baseline = plan.code.split("-")[0] + "-0"
        row = {}
        for opp in specs:
            stats, scores, wins = lookup[plan.code, opp]
            orig, orig_s, orig_w = lookup[baseline, opp]
            row[opp] = dict(**stats, baseline_expected=orig["expected_score"], baseline_win_rate=orig["win_rate"],
                            paired_score=paired(scores, orig_s), paired_win=paired_wins(wins, orig_w, plan.code == baseline))
        result[plan.code] = row
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="全队实体御魂互斥配装与同种子斗技评估")
    ap.add_argument("--inventory", type=Path, default=PRIVATE_DB)
    ap.add_argument("--catalog", type=Path, default=PUBLIC_DB)
    ap.add_argument("--opponents", type=Path, default=ROOT/"data"/"meta_opponents.json")
    ap.add_argument("--account")
    ap.add_argument("--old-cards", type=Path, help="全拆之前保留的旧卡与已穿记录")
    ap.add_argument("--memory",type=Path,help="本机对局经验库，默认取库存同目录")
    ap.add_argument("--mode", choices=["A", "B"], default="A", help="A全库，B仅闲置与本队")
    ap.add_argument("--roles", type=Path, help="本地JSON，可按L00/L16指定roles及order速度先后对")
    ap.add_argument("--top-k", type=int, default=20, help="每队送入模拟的换装方案数，另加原配装")
    ap.add_argument("--beam", type=int, default=18)
    ap.add_argument("--rollouts", type=int, default=100, help="每方案每对手的局数，至少100")
    ap.add_argument("--confirm-rollouts", type=int, default=200, help="独立种子复测原配装与每队最高期望分候选的每格局数")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument("--max-turns", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if min(args.workers, args.max_turns, args.beam) < 1 or min(args.rollouts, args.confirm_rollouts) < 100 or args.top_k < 2:
        ap.error("每格至少100局，每队至少两个候选，进程数、束宽与回合上限须为正")
    try:
        inv = load_inventory(args.inventory, args.catalog, args.account)
        print(f"现装校验通过：{len(inv.pool)}个实例，{len(inv.items)}件；最大误差 {max(inv.errors.values()):.3g}", flush=True)
        if not any(inv.worn.values()):
            from stripped_optimizer import run
            if args.roles:
                ap.error("全拆海选使用全员职能方案；--roles 用于有现装的队内局部调整")
            run(args.inventory,args.catalog,args.opponents,ROOT/"results/soul-optimizer",
                archive=args.old_cards,account=args.account,workers=args.workers,rollouts=args.rollouts,
                seed=args.seed,turns=args.max_turns,screen=8,memory=args.memory)
            return 0
        config = json.loads(args.roles.read_text("utf-8-sig")) if args.roles else {}
        original = select_base(inv.pool)
        enma = max((h for h in inv.pool if h.species == "阎魔"), key=lambda h: h.panel.speed)
        teams = {"L00": original, "L16": tuple(enma if h.species == "封阳君" else h for h in original)}
        definitions = json.loads(args.opponents.read_text("utf-8-sig"))["opponents"]
        from match_learner import Experience, MatchMemory
        from optimizer_report import weighted_metric
        definitions=Experience(MatchMemory(args.memory or args.inventory.with_name("match_memory.sqlite")).rows()).profiles(definitions,args.catalog)
        weights={d["id"]:d["memory_weight"] for d in definitions}
        if not definitions or len({d["id"] for d in definitions}) != len(definitions):
            raise ValueError("教学对手为空或ID重复")
        started = perf_counter()
        plans, meta = [], {}
        for label, heroes in teams.items():
            rows, meta[label] = team_plans(inv, heroes, label, args.mode, args.top_k, args.beam, config.get(label))
            plans.extend(rows)
            print(f"{label}：{len(rows)-1}套无冲突候选", flush=True)
        search_s = perf_counter() - started
        print(f"数学搜索 {search_s:.2f}s；开始 {len(plans)*len(definitions)*args.rollouts} 局CPU配对验证", flush=True)
        started = perf_counter()
        matrix = evaluate(plans, definitions, args.catalog, args.rollouts, args.workers, args.seed, args.max_turns)
        shortlisted = []
        for label in teams:
            team_rows = [p for p in plans if p.code.startswith(label+"-")]
            shortlisted.append(team_rows[0])
            if len(team_rows) > 1:
                def performance(p):
                    cells = matrix[p.code]
                    changes = sum(len(a.ids-b.ids) for a,b in zip(p.outfits,team_rows[0].outfits))
                    return weighted_metric(cells,"expected_score",weights), weighted_metric(cells,"win_rate",weights), -changes
                shortlisted.append(max(team_rows[1:], key=performance))
        confirm_seed = seed_for(args.seed, "gear-confirmation-v1")
        print(f"独立种子复测：{', '.join(p.code for p in shortlisted)}，每格 {args.confirm_rollouts} 局", flush=True)
        confirmed = evaluate(shortlisted, definitions, args.catalog, args.confirm_rollouts, args.workers, confirm_seed, args.max_turns)
        sim_s = perf_counter() - started
        from optimizer_report import write_results
        write_results(RESULTS, inv, plans, matrix, meta, definitions, args, search_s, sim_s, confirmed, confirm_seed)
        print(f"模拟 {sim_s:.2f}s；结果 {RESULTS}", flush=True)
    except (ValueError, FileNotFoundError) as exc:
        ap.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
