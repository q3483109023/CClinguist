#!/usr/bin/env python3
"""Validation-only fixed-path replay and completed-run analysis."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support
from run import LEGACY, MODES, SEEDS, sha, read

EPS = 1e-8
DECAYS = (0., .1, .25, .5, .75, 1.)
THRESHOLDS = (.5, .6, .7, .8, .9)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No records: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_cache(root, name):
    meta = read(root / "cache/COMPLETE.json")
    path = root / "cache" / name
    assert sha(path) == meta["files"][name]
    return torch.load(path, map_location="cpu", weights_only=True)


def evidence(p, previous, mask, mode, alpha, first, threshold):
    # Same evidence and mask equations as the MEF engines.
    if mode == "baseline":
        belief = p * mask
        belief = belief / belief.sum(-1, keepdim=True).clamp_min(EPS)
    elif mode == "no_mask" or first:
        belief = p
    else:
        belief = torch.softmax(alpha * previous.clamp_min(EPS).log() +
                                p.clamp_min(EPS).log(), dim=-1)
        if mode == "fusion_mask":
            belief = belief * mask
            belief = belief / belief.sum(-1, keepdim=True).clamp_min(EPS)
    conf, pred = belief.max(-1)
    stop = conf >= threshold
    if mode in ("baseline", "fusion_mask"):
        keep = (belief > .3 / p.shape[-1]) | torch.nn.functional.one_hot(pred, p.shape[-1]).bool()
        mask = torch.where(stop[:, None], mask, mask & keep)
        state = belief * mask
        state = state / state.sum(-1, keepdim=True).clamp_min(EPS)
    else:
        state = belief
    return state, mask, pred, conf, belief, stop


def validation(root, k):
    """Exploratory held-out slots, no PPO or DTW fit, never reads test cache.

    The frozen classifier may have seen these training traces. This is not an
    independent classifier benchmark or a policy validation set.
    """
    data = load_cache(root, "train.pt")
    probs, labels = data["probs"], data["labels"]
    slots = torch.cat([torch.where(labels == c)[0][[1,5]] for c in range(k)])
    assert len(slots) == 2 * k
    rng = np.random.default_rng(20261203)
    e = probs.shape[0]
    paths = []
    for initial in range(e):
        tail = rng.permutation([i for i in range(e) if i != initial])[:6]
        paths.append([initial, *tail.tolist()])
    paths = torch.tensor(paths).repeat_interleave(len(slots), dim=0)
    slots = slots.repeat(e)
    truth = labels[slots]
    pseq = probs[paths, slots[:, None]]
    n = len(slots)
    rows, stopping = [], []
    for mode, alpha in [("baseline", 0.), ("no_mask", 0.)] + [
            ("mef", x) for x in DECAYS] + [("fusion_mask", .5)]:
        state = torch.full((n, k), 1/k)
        mask = torch.ones_like(state, dtype=torch.bool)
        predictions, confidence = [], []
        for t in range(7):
            state, mask, pred, conf, _, _ = evidence(
                pseq[:, t], state, mask, mode, alpha, t == 0, .7)
            predictions.append(pred)
            confidence.append(conf)
            rows.append(dict(classes=k, mode=mode, alpha=alpha, round=t+1, n=n,
                accuracy=float((pred == truth).float().mean()),
                macro_f1=f1_score(truth, pred, labels=list(range(k)), average="macro", zero_division=0)))
        pred = torch.stack(predictions, 1)
        conf = torch.stack(confidence, 1)
        # Stop-threshold sweep is meaningful without re-running the update only
        # for no-mask models, where threshold cannot modify the candidate mask.
        if mode in ("no_mask", "mef"):
            for threshold in THRESHOLDS:
                hits = conf >= threshold
                steps = torch.where(hits.any(1), hits.long().argmax(1), torch.full((n,), 6))
                out = pred[torch.arange(n), steps]
                stopping.append(dict(classes=k, mode=mode, alpha=alpha, threshold=threshold,
                    n=n, accuracy=float((out == truth).float().mean()),
                    macro_f1=f1_score(truth, out, labels=list(range(k)), average="macro", zero_division=0),
                    mean_steps=float((steps+1).float().mean())))
    dest = root / "validation_fixed_path"
    write_csv(dest / "alpha_by_round.csv", rows)
    write_csv(dest / "threshold.csv", stopping)
    (dest / "README.md").write_text(
        "Training-derived held-out slots, fixed random paths; no fitted PPO/DTW. "
        "Frozen classifier training overlap cannot be excluded. These diagnostics "
        "are not an independent policy validation set. Primary factorial decay=.5 "
        "remains frozen; do not select methods using the test set.\n")
    print("[VALIDATION DIAGNOSTIC]", dest, flush=True)


def load_records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def analyze(root, k):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest = root / "analysis"
    dest.mkdir(exist_ok=True)
    indices = range(9 if k == 12 else 10)
    summary, per_class, step_rows, paired, interactions, replay_errors = [], [], [], [], [], []
    all_predictions = {}
    for dtw in ("full", "cband"):
        for mode in MODES:
            for seed in SEEDS:
                run = root / "runs" / dtw / mode / f"seed-{seed}"
                marker = read(run / "COMPLETE.json")
                assert not marker["smoke"]
                assert (marker["dtw"], marker["mode"], marker["seed"]) == (dtw, mode, seed)
                assert marker["prepared_sha256"] == sha(root / "PREPARED.json")
                assert marker["cache_sha256"] == sha(root / "cache/COMPLETE.json")
                for f, h in marker["files"].items():
                    assert sha(run / f) == h
                frames = []
                trajectory = dest / "trajectories" / dtw / mode / f"seed-{seed}.csv.gz"
                trajectory.parent.mkdir(parents=True, exist_ok=True)
                mismatch = 0
                with gzip.open(trajectory, "wt", newline="") as f:
                    fields = ["index", "initial_env", "sample_slot", "true_label", "step", "profile",
                              "raw_probabilities", "belief", "state", "candidate_mask",
                              "prediction", "confidence", "stop_reason"]
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    for index in indices:
                        records = load_records(run / "test" / f"test-{index}.csv")
                        data = load_cache(root, f"test-{index}.pt")
                        probs, labels = data["probs"], data["labels"]
                        n = len(records)
                        slots = torch.tensor([int(r["sample_slot"]) for r in records])
                        initial = torch.tensor([int(r["initial_env"]) for r in records])
                        true = torch.tensor([int(r["label"]) for r in records])
                        assert torch.equal(true, labels[slots])
                        paths = [list(map(int, r["actions"].split())) for r in records]
                        assert all(p[0] == int(initial[i]) and len(set(p)) == len(p) for i,p in enumerate(paths))
                        state = torch.full((n, k), 1/k)
                        mask = torch.ones_like(state, dtype=torch.bool)
                        ended = torch.zeros(n, dtype=torch.bool)
                        final = torch.zeros(n, dtype=torch.long)
                        for t in range(max(map(len, paths))):
                            active = torch.tensor([len(p)>t for p in paths])
                            action = torch.tensor([p[t]-1 if len(p)>t else 0 for p in paths])
                            p = probs[action, slots]
                            s, m, pred, conf, belief, stop = evidence(p, state, mask, mode, .5, t==0, .7)
                            for i in torch.where(active)[0].tolist():
                                last = t+1 == len(paths[i])
                                reason = "continue"
                                if last:
                                    reason = "confidence" if bool(stop[i]) else "max_steps"
                                if bool(ended[i]) or (bool(stop[i]) != last and t != 6):
                                    mismatch += 1
                                writer.writerow(dict(index=index, initial_env=int(initial[i]),
                                    sample_slot=int(slots[i]), true_label=int(true[i]), step=t+1,
                                    profile=int(action[i])+1, raw_probabilities=json.dumps(p[i].tolist()),
                                    belief=json.dumps(belief[i].tolist()), state=json.dumps(s[i].tolist()),
                                    candidate_mask=json.dumps(m[i].tolist()), prediction=int(pred[i]),
                                    confidence=float(conf[i]), stop_reason=reason))
                            ended |= active & stop
                            final = torch.where(active, pred, final)
                            state = torch.where(active[:, None], s, state)
                            mask = torch.where(active[:, None], m, mask)
                        mismatch += int((final != torch.tensor([int(r["prediction"]) for r in records])).sum())
                        df = pd.DataFrame(records).drop(columns="actions").astype(int)
                        df["index"] = index
                        df["first_low_confidence"] = (probs[initial-1, slots].max(-1).values < .7).numpy()
                        frames.append(df)
                if mismatch:
                    replay_errors.append(dict(dtw=dtw, mode=mode, seed=seed, mismatch_count=mismatch))
                df = pd.concat(frames, ignore_index=True).sort_values(
                    ["index", "initial_env", "sample_slot"]).reset_index(drop=True)
                assert len(df) == marker["n"]
                all_predictions[(dtw, mode, seed)] = df
                y, p = df.label.to_numpy(), df.prediction.to_numpy()
                good = y == p
                multi = df.first_low_confidence.to_numpy()
                acc = float(good.mean())
                f1 = f1_score(y, p, labels=list(range(k)), average="macro", zero_division=0)
                saved = read(run / "test/test_metrics.json")["aggregate"]
                assert np.isclose(acc, saved["accuracy"]) and np.isclose(f1, saved["macro_f1"])
                summary.append(dict(classes=k, dtw=dtw, mode=mode, seed=seed,
                    reused=marker["reuse"], n=len(df), accuracy=acc, macro_f1=f1,
                    mean_steps=float(df.steps.mean()), p95_steps=float(df.steps.quantile(.95)),
                    multi_n=int(multi.sum()), fixed_multi_accuracy=float(good[multi].mean()) if multi.any() else float("nan"),
                    wrong_elimination_rate=float(df.true_class_eliminated.mean())))
                prec, recall, scores, support = precision_recall_fscore_support(
                    y, p, labels=list(range(k)), zero_division=0)
                for c in range(k):
                    per_class.append(dict(dtw=dtw, mode=mode, seed=seed, class_id=c,
                        precision=prec[c], recall=recall[c], f1=scores[c], support=support[c]))
                for step in range(1, 8):
                    step_rows.append(dict(dtw=dtw, mode=mode, seed=seed, step=step,
                                          count=int((df.steps==step).sum()), cdf=float((df.steps<=step).mean())))
    if replay_errors:
        write_csv(dest / "REPLAY_MISMATCH.csv", replay_errors)
        print("[WARNING] CPU replay differs from recorded GPU decisions. Aggregate metrics use actual recorded predictions; do not cite unverified trajectories. See REPLAY_MISMATCH.csv.", flush=True)
    ref_cols = ["index", "initial_env", "sample_slot", "label", "first_low_confidence", "first_prediction"]
    for seed in SEEDS:
        for left, right in [
                (("full","baseline"),("full","no_mask")),
                (("full","baseline"),("full","fusion_mask")),
                (("full","no_mask"),("full","mef")),
                (("full","baseline"),("full","mef")),
                (("cband","baseline"),("cband","no_mask")),
                (("cband","no_mask"),("cband","mef")),
                (("cband","baseline"),("cband","mef")),
                (("full","baseline"),("cband","baseline")),
                (("full","no_mask"),("cband","no_mask")),
                (("full","fusion_mask"),("cband","fusion_mask")),
                (("full","mef"),("cband","mef")),
                (("full","baseline"),("cband","mef"))]:
            l, r = all_predictions[(*left,seed)], all_predictions[(*right,seed)]
            assert l[ref_cols].equals(r[ref_cols]), "Sample/probability alignment differs"
            lc, rc = l.prediction == l.label, r.prediction == r.label
            paired.append(dict(seed=seed, reference="/".join(left), method="/".join(right),
                helped=int((~lc & rc).sum()), harmed=int((lc & ~rc).sum()),
                net=int(rc.sum()-lc.sum()), accuracy_delta=float(rc.mean()-lc.mean()),
                steps_delta=float(r.steps.mean()-l.steps.mean())))
        for mode in ("no_mask", "fusion_mask", "mef"):
            for metric in ("accuracy", "macro_f1", "mean_steps", "fixed_multi_accuracy"):
                lookup = {(x["dtw"],x["mode"]):x[metric] for x in summary if x["seed"] == seed}
                delta = (lookup["cband",mode]-lookup["cband","baseline"]) - (
                    lookup["full",mode]-lookup["full","baseline"])
                interactions.append(dict(seed=seed, mode=mode, metric=metric, interaction=delta))
    write_csv(dest / "all_seed_metrics.csv", summary)
    write_csv(dest / "per_class.csv", per_class)
    write_csv(dest / "step_distribution.csv", step_rows)
    write_csv(dest / "paired_errors.csv", paired)
    write_csv(dest / "interaction_effects.csv", interactions)
    frame = pd.DataFrame(summary)
    metrics = ["accuracy","macro_f1","mean_steps","p95_steps","fixed_multi_accuracy","wrong_elimination_rate"]
    agg = frame.groupby(["dtw","mode"],sort=False)[metrics].agg(["mean","std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.reset_index().to_csv(dest / "main_results.csv", index=False)
    timings = read(root / "dtw_timings.json")
    times = []
    for mode, reps in timings.items():
        for i, val in enumerate(reps):
            times.append(dict(dtw=mode, repeat=i+1, **val))
    write_csv(dest / "dtw_efficiency.csv", times)
    stats = {mode:{key:float(np.median([r[key] for r in reps])) for key in ("wall_s","kernel_s")}
             for mode,reps in timings.items()}
    (dest / "efficiency_summary.json").write_text(json.dumps(stats, indent=2)+"\n")
    labels = [f"{d}\n{m}" for d,m in agg.index]
    for metric in ("accuracy","macro_f1","mean_steps"):
        fig, ax = plt.subplots(figsize=(11,4))
        ax.bar(np.arange(len(agg)), agg[metric+"_mean"], yerr=agg[metric+"_std"], capsize=3)
        ax.set_xticks(np.arange(len(agg)), labels)
        ax.set_ylabel(metric)
        ax.set_title(f"{k}CCs: mean and sample SD over 3 seeds")
        fig.tight_layout()
        fig.savefig(dest / f"{metric}.png", dpi=200)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,5))
    cdf = pd.DataFrame(step_rows).groupby(["dtw","mode","step"])["cdf"].mean()
    for (d,m), sub in cdf.groupby(level=[0,1]):
        ax.step(range(1,8), sub.to_numpy(), where="post", label=f"{d}/{m}")
    ax.set(xlabel="Probes",ylabel="Cumulative fraction",ylim=(0,1.03))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(dest / "probing_cdf.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,5))
    for (d,m), row in agg.iterrows():
        ax.scatter(row["mean_steps_mean"], row["accuracy_mean"])
        ax.annotate(f"{d}/{m}", (row["mean_steps_mean"],row["accuracy_mean"]), fontsize=7)
    ax.set(xlabel="Mean probes",ylabel="Accuracy")
    fig.tight_layout()
    fig.savefig(dest / "accuracy_vs_probes.png", dpi=200)
    plt.close(fig)
    print("[ANALYSIS] ALL PASS", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["validation","analysis"])
    p.add_argument("--classes", type=int, choices=[12,15], required=True)
    p.add_argument("--output", type=Path, default=LEGACY / "final-integration")
    a = p.parse_args()
    root = a.output.resolve() / f"{a.classes}ccs"
    torch.set_num_threads(1)
    if a.command == "validation":
        validation(root, a.classes)
    else:
        analyze(root, a.classes)
