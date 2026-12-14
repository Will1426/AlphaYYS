"""Portable inference and held-out statistics for the offline probe. No torch required."""
from collections import Counter
import numpy as np


def clusters(values, teams, seed=431, draws=5000):
    """Row-weighted mean, resampling whole friendly lineups for the interval."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(mean=None, ci95=None, clusters=0)
    unique, idx = np.unique(teams, return_inverse=True)
    n = len(unique)
    idx = idx.ravel()
    summary = dict(mean=float(values.mean()), clusters=n, ci95=None)
    if n < 2:
        return summary
    sel = np.random.default_rng(seed).integers(n, size=(draws, n))
    means = np.bincount(idx, weights=values)[sel].sum(1) / np.bincount(idx)[sel].sum(1)
    summary["ci95"] = np.quantile(means, [.025, .975]).tolist()
    return summary


class Export:
    """Same shared seat encoder and candidate scorer as the CUDA model."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.w = dict(data)
        self.fingerprint = self.w["fingerprint"].item()
        self.vocab = {tag: i for i, tag in enumerate(self.w["vocab"].tolist())}
        self.augmented = self.w["augmented"].item()

    def layer(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def logits(self, x):
        raw = x["seats"]
        emb = self.w["emb.weight"]
        tokens = np.array([[self.vocab.get(t, 0) for t in row] for row in x["tags"]])
        tags = emb[tokens].reshape(len(raw), -1)
        z = np.maximum(0., self.layer("unit", np.concatenate([raw, tags], 1)))
        z *= raw[:, :1]
        sides = z.reshape(2, -1, z.shape[-1]).mean(1).ravel()
        actor = (z * raw[:, 4:5]).sum(0)
        g = np.concatenate([actor, sides, x["context"], emb[self.vocab.get(x["skill"], 0)]])
        pieces = [z, z * actor, np.broadcast_to(g, (len(z), len(g)))]
        if self.augmented:
            pieces.append(np.arcsinh(x["linear"]))
        hidden = np.maximum(0., self.layer("mix", np.concatenate(pieces, 1)))
        return np.where(x["valid"], self.layer("out", hidden).ravel(), -np.inf)

    def pick(self, x):
        if not x["valid"].any():
            raise ValueError("No legal target")
        return int(self.logits(x).argmax())


def paired_summary(games):
    ok = [g for g in games if "outcomes" in g]
    if not ok:
        raise ValueError("No valid games")
    report = dict(paired=len(ok), branches={}, versus={})
    for branch in ok[0]["outcomes"]:
        plays = [g["outcomes"][branch] for g in ok]
        stats = Counter()
        for p in plays:
            stats.update(p["stats"])
        count = stats["choices"]
        terminal = [p["terminal"] for p in plays]
        report["branches"][branch] = dict(
            wins=terminal.count(1.), losses=terminal.count(0.), draws=terminal.count(.5),
            cutoff=terminal.count(None), score=float(np.mean([p["score"] for p in plays])),
            decisions=count, changed=stats["changed"],
            projection_ms=stats["projection_us"] / max(1, count) / 1000,
            neural_calls=stats["neural_calls"],
            inference_ms=stats["inference_us"] / max(1, stats["neural_calls"]) / 1000,
            fallback={k: v for k, v in stats.items() if k.startswith("common_")})
        if branch == "net":
            continue
        pairs = [(g["team"], g["outcomes"]["net"], g["outcomes"][branch]) for g in ok]
        resolved = [(s, n["terminal"] - p["terminal"]) for s, n, p in pairs
                    if n["terminal"] is not None and p["terminal"] is not None]
        diff = [n["score"] - p["score"] for s, n, p in pairs]
        # Even with many games, censored outcomes prevent a clean win-rate claim.
        def score(p, fallback):
            return p["terminal"] if p["terminal"] is not None else fallback
        report["versus"][branch] = dict(
            score_delta=clusters(diff, [s for s, n, p in pairs]),
            resolved_delta=clusters([v for s, v in resolved], [s for s, v in resolved]),
            resolved_pairs=len(resolved), better=sum(v > 0 for _, v in resolved),
            worse=sum(v < 0 for _, v in resolved),
            censored_bounds=[float(np.mean([score(n, i) - score(p, 1-i) for _, n, p in pairs]))
                             for i in (0., 1.)])
    return report


def evaluate_picks(d, predictions):
    """q is the teacher utility, never a feature or a calibrated probability."""
    valid, q, teams = d["valid"], d["q"], d["team"]
    best = np.where(valid, q, -np.inf).max(1)
    worst = np.where(valid, q, np.inf).min(1)
    useful = best - worst > 1e-6
    wins = valid & (best[:, None] - q <= 1e-6)
    r = np.arange(len(q))
    picks = dict(projected=d["base"], informed=d["raw"],
                 low_hp=np.where(valid, d["seats"][:, :, 6], np.inf).argmin(1), **predictions)
    if not all(valid[r, p].all() for p in picks.values()):
        raise ValueError("Illegal target selected")
    utility = {name: q[r, p] for name, p in picks.items()}
    utility["random"] = (q * valid).sum(1) / valid.sum(1)
    match = {name: wins[r, p] for name, p in picks.items()}
    match["random"] = wins.sum(1) / valid.sum(1)

    def measure(mask):
        res = dict(n=int(mask.sum()), games=int(len(set(d["game"][mask]))))
        if not mask.any():
            return res
        res["results"] = {name: dict(top1=float(match[name][mask].mean()),
                                       regret=float((best - u)[mask].mean()))
                          for name, u in utility.items()}
        for name in ("projected", "informed", "random"):
            res["vs_" + name] = clusters((utility["net"] - utility[name])[mask], teams[mask])
        return res
    report = dict(total=len(q), flat=int((~useful).sum()), informative=measure(useful),
                  unique=measure(wins.sum(1) == 1), scope={}, skill={}, target_side={})
    # Scope describes the effect. Some all-enemy effects also require a primary
    # target, so use the actual recipient masks to distinguish friend and foe.
    mid = valid.shape[1] // 2
    own, enemy = valid[:, :mid].any(1), valid[:, mid:].any(1)
    for label, mask in (("friend", ~enemy), ("foe", ~own), ("either", own & enemy)):
        report["target_side"][label] = dict(measure(mask & useful), total=int(mask.sum()))
    for field in ("scope", "skill"):
        for label in np.unique(d[field]):
            mask = (d[field] == label)
            section = measure(mask & useful)
            section["total"] = int(mask.sum())
            report[field][str(label)] = section
    return report
