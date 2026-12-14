"""Local CPU data generation and paired matches. No changes to the live strategy."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import traceback
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from action_evaluator import _play, _policy, _position_value, legal_actions
from combat_sim import Battle
from draft_advisor import Advisor
from duel_ranks import RANK_PROFILES
from match_sim import _validate_team, seed_for, UnmodeledDecision
from policy_learner import make_worlds
from policy_weights import load_weights, FEATURES
from target_observer import (CONTEXT, FIELDS, N, History, Decision, OutsideProbe, project,
                             visible_roster, reference)

ROOT = Path(__file__).resolve().parent / "private" / "target-probe"
SPLITS = ("train", "validation", "test")
CAP = 80
BRANCHES = ("projected", "net", "informed", "original")
EPS = 1e-6


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def signature(team):
    return tuple(sorted(u.species for u in team))


def partitions(advisor, seed, counts, bank):
    """Hold out entire friendly compositions, including reordered and re-geared copies."""
    groups = defaultdict(list)
    worlds = make_worlds(advisor, bank, seed, "target-v1")
    eligible = 0
    for index, world in enumerate(worlds):
        team, other = map(signature, world[:2])
        if len(set(team)) < 6 or len(set(other)) < 6:
            continue
        eligible += 1
        groups[team].append((index, world))
    # Allocate large groups across partitions first. Round robin inside a partition
    # so that a frequent composition cannot fill it before rarer ones are visited.
    bins = [[], [], []]
    for i, team in enumerate(sorted(groups, key=lambda x: (-len(groups[x]), x))):
        bins[(0, 2, 1, 0, 0)[i % 5]].append(groups[team])
    chosen = []
    description = dict(bank=bank, repeated_species=bank-eligible, eligible_teams=len(groups))
    for split, subsets, size in zip(SPLITS, bins, counts):
        rows = []
        while len(rows) < size:
            if not any(subsets):
                raise ValueError(f"Increase --bank to supply {split} with {size} games")
            for g in subsets:
                if g and len(rows) < size:
                    rows.append(g.pop())
        chosen.extend((split, i, w) for i, w in rows)
        description[split] = dict(games=size, teams=len(set(signature(w[0]) for _, w in rows)),
            opponents=len(set(signature(w[1]) for _, w in rows)),
            ranks=dict(Counter(w[4] for _, w in rows)))
    return chosen, description


def fingerprint(rows, weights):
    data = []
    for split, i, (a, e, seed, swap, rank) in rows:
        units = [[u.key, u.side, u.species, u.hp, u.attack, u.defense, u.speed, u.crit,
                  u.crit_damage, u.effect_hit, u.effect_resist, u.soul, u.guide_opener,
                  [s.name for s in u.skills]] for u in a + e]
        data.append((split, i, units, seed, swap, rank))
    return sha256(json.dumps((weights.values, data, FEATURES, FIELDS, CONTEXT)).encode()).hexdigest()


def rollout_score(b, action, depth, weights):
    """Same horizon and value as _rollout, without post-cast skill metadata lookup."""
    _play(b, action)
    for _ in range(1, depth):
        if b.next_actor is None:
            break
        choices = legal_actions(b)
        if not choices:
            return None, "unmodeled"
        _play(b, _policy(b, choices, weights))
    return _position_value(b, "ally"), "terminal" if b.next_actor is None else "depth"


def targets(b, d, seed, samples, depth, stats):
    # Use common random numbers across alternatives, independent of the actual game RNG.
    result = np.zeros(N, np.float64)
    for r in range(samples):
        for i, action in d.options.items():
            value, end = rollout_score(b.clone(seed=seed + r), action, depth, WEIGHTS)
            stats["rollout_" + end] += 1
            if end == "unmodeled":
                return None
            result[i] += value / samples
    return result


def start(weights, folder):
    global WEIGHTS, MODEL
    WEIGHTS = weights
    MODEL = None
    if folder is not None:
        from target_numpy import Export
        MODEL = Export(folder / "policy.npz")


def play(world, roster, branch, samples, depth, *, recheck=False, cap=CAP):
    a, e, seed, swap, rank = world
    _validate_team(a)
    _validate_team(e)
    b = Battle(e+a if swap else a+e, rng=Random(seed), rank=rank,
               rank_profiles={rank: RANK_PROFILES[rank]})
    openers = {u.key: u.guide_opener for u in e if u.guide_opener}
    h, stats, rows = History(), Counter(), []
    while h.turn < cap and b.next_actor is not None:
        options = legal_actions(b)
        if not options:
            raise UnmodeledDecision("empty action list")
        actor = b._units[b.next_actor]
        opener = openers.pop(actor.key, None) if not b._open.rift else None
        if opener and not b._teams.lotus.get(actor.key):
            name, recipient = opener
            options = tuple(o for o in options if o.skill_name == name and
                            (recipient is None or o.target_key and
                             b._units[o.target_key].species == recipient)) or options
        if actor.side != "ally" or len(options) == 1 or branch == "original":
            chosen = _policy(b, options, WEIGHTS)
        else:
            t = perf_counter()
            try:
                d = project(b, roster, h, options, WEIGHTS)
            except OutsideProbe as exc:
                # Same common continuation in each branch, never a learned choice.
                stats["common_" + str(exc)] += 1
                chosen = _policy(b, options, WEIGHTS)
            else:
                if not isinstance(d, Decision):
                    chosen = d
                else:
                    stats["choices"] += 1
                    stats["projection_us"] += (perf_counter() - t) * 1e6
                    pick = d.baseline
                    if d.tied_targets:
                        # A sampled continuation is not a preferred target or a training label.
                        stats["baseline_tied"] += 1
                        pick = Random(seed_for(seed, f"tie/{h.turn}")).choice(d.tied_targets)
                    if branch == "informed":
                        pick = reference(b, d, WEIGHTS)
                    elif (branch == "net" or
                          (branch == "net_friend" and all(i < N // 2 for i in d.options)) or
                          (branch == "net_foe" and all(i >= N // 2 for i in d.options))):
                        t = perf_counter()
                        pick = MODEL.pick(d.inputs)
                        stats["neural_calls"] += 1
                        stats["inference_us"] += (perf_counter() - t) * 1e6
                        stats["changed"] += int(pick not in (d.tied_targets or (d.baseline,)))
                    elif branch == "generate" or (recheck and branch == "projected" and h.turn < CAP):
                        # Limit cost to two sampled decisions per 16 half-turns.
                        window = h.turn // 16
                        if stats[f"window_{window}"] < 2:
                            stats[f"window_{window}"] += 1
                            t = perf_counter()
                            stream = "repeat" if recheck else "label"
                            q = targets(b, d, seed_for(seed, f"{stream}/{h.turn}"), samples, depth, stats)
                            stats["label_us"] += (perf_counter() - t) * 1e6
                            if q is not None:
                                vals = q[d.inputs["valid"]]
                                flat = np.ptp(vals) <= EPS
                                stats["flat" if flat else "informative"] += 1
                                rows.append(dict(**d.inputs, q=q, turn=h.turn, base=pick,
                                    base_tied=np.isin(np.arange(N), d.tied_targets),
                                    raw=reference(b, d, WEIGHTS), scope=d.options[pick].effect_scope))
                            else:
                                stats["dropped_label"] += 1
                    chosen = d.options[pick]
        _play(b, chosen)
        h.append(actor, chosen)
    terminal = b.terminal_score("ally") if b.next_actor is None else None
    result = dict(score=float(terminal if terminal is not None else _position_value(b, "ally")),
                  terminal=terminal, turns=h.turn, stats=dict(stats))
    return result, rows


def run_game(args):
    split, index, world, roster, samples, depth, stage = args
    branches = ("generate",) if stage == "generate" else BRANCHES
    if stage == "ablate":
        branches = ("projected", "net", "net_friend", "net_foe")
    outcomes = {}
    rows = []
    try:
        for branch in branches:
            outcomes[branch], labels = play(world, roster, branch, samples, depth,
                recheck=stage == "recheck", cap=200 if stage in ("recheck", "ablate") else CAP)
            rows.extend(labels)
    except UnmodeledDecision:
        return dict(index=index, split=split, dropped="unmodeled"), []
    except (KeyError, ValueError, StopIteration, RuntimeError, IndexError, AssertionError) as error:
        # Keep the index for reproduction. Drop the WHOLE pair and expose the
        # specific engine/observation failure instead of scoring it as a loss.
        frames = traceback.extract_tb(error.__traceback__)
        return dict(index=index, split=split, dropped=f"{type(error).__name__}: {error}",
                    branch=branch, frames=[(Path(f.filename).name, f.lineno) for f in frames]), []
    team = "|".join(signature(world[0]))
    for row in rows:
        row.update(game=index, split=split, team=team)
    return dict(index=index, split=split, team=team, rank=world[4], outcomes=outcomes), rows


def recheck_labels(folder, rows):
    """Change only the teacher seed stream and sample count on the original test inputs."""
    from target_numpy import evaluate_picks
    with np.load(folder / "dataset.npz", allow_pickle=False) as archive:
        mask = archive["split"] == "test"
        for k in rows.keys() - {"q"}:
            if not np.array_equal(archive[k][mask], rows[k]):
                raise ValueError(f"Paired test replay changed {k}")
        old = archive["q"][mask]
    with np.load(folder / "test_picks.npz", allow_pickle=False) as picks:
        report = evaluate_picks(rows, dict(picks))
    # Count a previous unique winner as stable if it is still among the new best.
    valid = rows["valid"]
    def best(q):
        return valid & (np.where(valid, q, -np.inf).max(1, keepdims=True) - q <= EPS)
    a, b = best(old), best(rows["q"])
    unique = a.sum(1) == 1
    report["unique_before"] = int(unique.sum())
    report["still_best"] = int(((a & b).any(1) & unique).sum())
    report["still_unique_best"] = int(((a & b).any(1) & unique & (b.sum(1) == 1)).sum())
    np.savez_compressed(folder / "repeat_labels.npz", q=rows["q"], game=rows["game"], turn=rows["turn"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "evaluate", "recheck", "ablate"))
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--counts", type=int, nargs=3, default=[300, 70, 120])
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--bank", type=int, default=1600)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.out
    generate = args.stage == "generate"
    recheck = args.stage == "recheck"
    if generate:
        if (out / "dataset.npz").exists():
            parser.error("Choose a fresh output directory. Existing observations are preserved.")
        config = dict(seed=args.seed, counts=args.counts, bank=args.bank,
                      samples=args.samples, depth=args.depth)
    else:
        data = json.loads((out / "generation.json").read_text("utf-8"))
        config = data["config"]
        if recheck:
            config["samples"] = 8
    if min(*config["counts"], config["depth"], config["samples"], args.workers) < 1:
        parser.error("Positive counts, depths, samples and workers required")
    t = perf_counter()
    advisor, weights = Advisor(), load_weights()
    selected, split_info = partitions(advisor, config["seed"], config["counts"], config["bank"])
    digest = fingerprint(selected, weights)
    if not generate:
        if data["fingerprint"] != digest:
            raise ValueError("Loadouts, sampler or baseline changed. Refusing an unpaired comparison.")
        selected = [row for row in selected if row[0] == "test"]
        from target_numpy import Export
        if Export(out / "policy.npz").fingerprint != digest:
            raise ValueError("Model/data fingerprint mismatch")
    print(args.stage, split_info, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, i, w, visible_roster(advisor, *w[:2]), config["samples"], config["depth"], args.stage)
            for s, i, w in selected]
    results, rows = [], []
    total = {s: Counter() for s in SPLITS}
    with ProcessPoolExecutor(args.workers, initializer=start,
                             initargs=(weights, None if generate else out)) as pool:
        for game, labels in pool.map(run_game, jobs):
            results.append(game)
            if "dropped" in game:
                print("excluded", game, flush=True)
            rows.extend(labels)
            if generate and "outcomes" in game:
                total[game["split"]].update(game["outcomes"]["generate"]["stats"])
            if len(results) % 25 == 0:
                print(len(results), "games", len(rows), "labels", round(perf_counter()-t, 1), "s", flush=True)
    report = dict(config=config, partitions=split_info, fingerprint=digest, workers=args.workers,
                  seconds=perf_counter() - t, dropped=sum("dropped" in g for g in results))
    report["errors"] = dict(Counter(g["dropped"] for g in results if "dropped" in g))
    if generate:
        if not rows:
            raise ValueError("No examples")
        arrays = {k: np.array([row[k] for row in rows]) for k in rows[0]}
        np.savez_compressed(out / "dataset.npz", **arrays, fingerprint=digest)
        report.update(stats=total, fields=FIELDS, context=CONTEXT, labels=len(rows))
        save_json(out / "generation.json", report)
    else:
        from target_numpy import paired_summary
        report.update(summary=paired_summary(results))
        if args.stage == "ablate":
            report["config"]["turn_cap"] = 200
            report["partial"] = {}
            for branch in ("net_friend", "net_foe"):
                comps = [dict(team=g["team"], outcomes=dict(net=g["outcomes"][branch],
                         projected=g["outcomes"]["projected"])) for g in results if "outcomes" in g]
                report["partial"][branch] = paired_summary(comps)["versus"]["projected"]
        if recheck:
            report["config"]["turn_cap"] = 200
            report["evaluation"] = recheck_labels(out, {k: np.array([row[k] for row in rows]) for k in rows[0]})
        save_json(out / ("matches.json" if args.stage == "evaluate" else args.stage + ".json"), report)
    save_json(out / (args.stage + "_games.json"), results)
    print("saved", len(results), "games", len(rows), "labels", round(report["seconds"], 1),
          "s, dropped", report["dropped"])


if __name__ == "__main__":
    main()
