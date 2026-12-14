"""Train a minimal conditional target policy on CUDA. This script never imports the live app."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from target_numpy import Export, evaluate_picks


class TargetPolicy(nn.Module):
    """One shared scorer, no seat index, no recurrent state or value head."""

    def __init__(self, vocab_size, seat_dim, global_dim, tactical_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 8, padding_idx=0)
        self.unit = nn.Linear(seat_dim + 3 * 8, 32)
        self.mix = nn.Linear(5 * 32 + global_dim + 8 + tactical_dim, 64)
        self.out = nn.Linear(64, 1)
        self.augmented = bool(tactical_dim)

    def forward(self, seats, tags, context, skill, valid, linear):
        tokens = self.emb(tags).flatten(2)
        z = self.unit(torch.cat([seats, tokens], 2)).relu() * seats[:, :, :1]
        sides = z.reshape(len(z), 2, -1, 32).mean(2).flatten(1)
        actor = (z * seats[:, :, 4:5]).sum(1)
        context = torch.cat([actor, sides, context, self.emb(skill)], 1)
        items = [z, z * actor[:, None], context[:, None].expand(-1, z.shape[1], -1)]
        if self.augmented:
            items.append(torch.asinh(linear))
        logits = self.out(self.mix(torch.cat(items, 2)).relu()).squeeze(-1)
        return logits.masked_fill(~valid, -1e9)


def inputs(data, vocab):
    def ids(x):
        return np.array([vocab.get(t, 0) for t in x.ravel()], dtype=np.int64).reshape(x.shape)
    arrays = (data["seats"], ids(data["tags"]), data["context"], ids(data["skill"]),
              data["valid"], data["linear"])
    return tuple(torch.as_tensor(x, device="cuda") for x in arrays)


def subset(x, idx):
    return tuple(v[idx] for v in x)


def fit(d, x, size, augmented, seed, epochs):
    torch.manual_seed(seed)
    model = TargetPolicy(size, x[0].shape[2], x[2].shape[1],
                         x[-1].shape[2] if augmented else 0).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    q = torch.as_tensor(d["q"], device="cuda", dtype=torch.float32).masked_fill(~x[4], -1e9)
    # The teacher is a noisy, privileged estimate. Preserve close calls as soft labels.
    teacher = (q / .01).softmax(1)
    keep = (np.where(d["valid"], d["q"], -np.inf).max(1) -
            np.where(d["valid"], d["q"], np.inf).min(1)) > 1e-6
    def split(label):
        return torch.as_tensor(np.flatnonzero((d["split"] == label) & keep), device="cuda")
    train, val = split("train"), split("validation")
    if min(len(train), len(val)) < 2:
        raise ValueError("Need informative examples on separate train/validation teams")
    vx, vq = subset(x, val), q[val]
    best, state, curve = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in train[torch.randperm(len(train), device="cuda")].split(128):
            scores = model(*subset(x, ids))
            loss = -(teacher[ids] * scores.log_softmax(1)).sum(1).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optim.step()
        model.eval()
        with torch.no_grad():
            predicted = model(*vx).argmax(1, keepdim=True)
            value = (vq.max(1).values - vq.gather(1, predicted).squeeze(1)).mean().item()
        curve.append(value)
        if value < best:
            best, state, chosen = value, deepcopy(model.state_dict()), epoch
    if state is None:
        raise RuntimeError("Nonfinite validation regret")
    model.load_state_dict(state)
    return model.eval(), dict(seed=seed, augmented=augmented, epoch=chosen, regret=best,
                              curve=curve, train=len(train), val=len(val),
                              params=sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def bench(model, x, batch):
    for _ in range(20):
        model(*x).argmax(1)
    torch.cuda.synchronize()
    samples = []
    for _ in range(120):
        started = perf_counter()
        model(*x).argmax(1)
        torch.cuda.synchronize()
        samples.append(1e3 * (perf_counter() - started))
    return dict(batch=batch, ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)))


def check_groups(d):
    parts = ("train", "validation", "test")
    for group in ("game", "team"):
        sets = [set(d[group][d["split"] == split]) for split in parts]
        if not all(sets) or sum(map(len, sets)) != len(set.union(*sets)):
            raise ValueError("Empty or overlapping " + group)
    for x in ("seats", "context", "linear", "q"):
        if not np.isfinite(d[x]).all():
            raise ValueError(f"Invalid {x}")
    if (d["valid"].sum(1) < 2).any():
        raise ValueError("Only multiple-choice examples are valid")


def subset_data(d, mask):
    return {k: v[mask] for k, v in d.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[23, 71, 109])
    parser.add_argument("--epochs", type=int, default=48)
    args = parser.parse_args()
    folder = args.folder
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required. This experiment does not train on CPU.")
    if (folder / "policy.npz").exists():
        parser.error("A frozen model already exists in this experiment.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with np.load(folder / "dataset.npz", allow_pickle=False) as archive:
        d = dict(archive)
    digest = d.pop("fingerprint").item()
    check_groups(d)
    dev = subset_data(d, d["split"] != "test")
    train = dev["split"] == "train"
    names = set(dev["tags"][train].ravel()) | set(dev["skill"][train])
    vocab = {k: i for i, k in enumerate([""] + sorted(names - {""}))}
    x = inputs(dev, vocab)
    t = perf_counter()
    candidates = []
    for augmented in (False, True):
        for seed in args.seeds:
            model, stats = fit(dev, x, len(vocab), augmented, seed, args.epochs)
            print("with28" if augmented else "visible", seed, "val regret", stats["regret"],
                  "epoch", stats["epoch"], flush=True)
            candidates.append((model, stats))
    # Architecture, seed and epoch all frozen before looking at any test scores.
    model, best = min(candidates, key=lambda item: item[1]["regret"])
    training_s = perf_counter() - t
    weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    path = folder / "policy.npz"
    np.savez_compressed(path, **weights, fingerprint=digest, vocab=list(vocab),
                        augmented=best["augmented"])
    test = subset_data(d, d["split"] == "test")
    tx = inputs(test, vocab)
    with torch.no_grad():
        predictions = {"net": model(*tx).argmax(1).cpu().numpy()}
        for variant in (False, True):
            alt, _ = min((item for item in candidates if item[1]["augmented"] == variant),
                         key=lambda item: item[1]["regret"])
            predictions["with28" if variant else "visible"] = alt(*tx).argmax(1).cpu().numpy()
        logits = model(*tx).cpu().numpy()
    inference = Export(path)
    feature_keys = ("seats", "tags", "context", "skill", "valid", "linear")
    portable = np.stack([inference.logits({k: test[k][i] for k in feature_keys})
                         for i in range(len(logits))])
    diff = float(np.abs(logits[test["valid"]] - portable[test["valid"]]).max())
    mismatch = int((portable.argmax(1) != predictions["net"]).sum())
    if diff > 1e-4:
        raise ValueError(f"Export error {diff}")
    # Paired matches use the NumPy export. Score that exact implementation too.
    predictions["net"] = portable.argmax(1)
    results = evaluate_picks(test, predictions)
    info = dict(fingerprint=digest, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                train_seconds=training_s, epochs=args.epochs, seeds=args.seeds,
                selection={k: v for k, v in best.items() if k != "curve"},
                candidates=[s for _, s in candidates], portable_logit_error=diff,
                portable_argmax_changes=mismatch,
                gpu_timings=[bench(model, subset(tx, slice(n)), n)
                             for n in (1, min(128, len(logits)))],
                unknown_test_skills=int(sum(s not in vocab for s in test["skill"])),
                evaluation=results)
    (folder / "training.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), "utf-8")
    np.savez_compressed(folder / "test_picks.npz", **predictions)
    print("frozen", info["selection"], info["gpu"], "export diff", diff, "argmax", mismatch)
    print("test", results["informative"]["n"], results["informative"]["results"])


if __name__ == "__main__":
    main()
