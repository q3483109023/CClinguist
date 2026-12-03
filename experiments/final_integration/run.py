#!/usr/bin/env python3
"""Unified mean7 factorial experiment; original MEF engines remain unchanged."""
import argparse
import csv
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = Path.home() / "dl-workspace"
LEGACY = WORK / "experiment-results/CClinguist"
MODES = ("baseline", "no_mask", "fusion_mask", "mef")
SEEDS = (3402, 3403, 3404)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def stat_records(path):
    # Ordered file metadata, NOT a content hash. Original loader uses listdir.
    root = Path(path)
    rows = []
    for env in os.listdir(root):
        for name in os.listdir(root / env):
            p = root / env / name
            if p.is_file():
                s = p.stat()
                rows.append([env, name, s.st_size, s.st_mtime_ns])
    return rows


def stat_signature(path):
    return hashlib.sha256(json.dumps(stat_records(path)).encode()).hexdigest()


def setup(a):
    a.base = REPO / f"profile_generator_{a.classes}ccs"
    project = WORK / "projects" / ("CClinguist" if a.classes == 12 else "CClinguist-mef-15ccs")
    source = project / a.base.name
    train = "simulation_hk2jp_1201to1203" if a.classes == 12 else "simulation_pk2hk_15CCs"
    test = "simulation_pk2hk_12_20" if a.classes == 12 else "simulation_15CCs"
    model = "best_model_accuracy.pth.tar" if a.classes == 12 else "checkpoint_9000.pth.tar"
    for name, default in [
        ("train_data", source / f"data_{a.classes}ccs" / train),
        ("test_data", source / f"data_{a.classes}ccs" / test),
        ("classifier", source / "models" / model),
    ]:
        p = (getattr(a, name) or default).resolve()
        if not p.exists():
            raise FileNotFoundError(f"{name}: {p}; override --{name.replace('_','-')}")
        setattr(a, name, p)
    a.output = a.output.resolve()
    a.root = a.output / f"{a.classes}ccs"
    a.root.mkdir(parents=True, exist_ok=True)
    a.indices = list(range(9 if a.classes == 12 else 10))
    a.expected = (32 * 12 * 9) if a.classes == 12 else (16 * 15 * 10)
    a.archive = a.base / "experiments/mef"
    a.legacy = LEGACY / ("mef" if a.classes == 12 else "mef-15ccs")
    sys.path.insert(0, str(a.base))
    return a


def fingerprints(a):
    names = ["mef_experiment.py", "prepare_mef_dtw.py", "dtw_cal.py", "RL.py",
             "model_classify_unknown.py", "problem.py" if a.classes == 12 else "problem_newcca.py"]
    return {"classifier_sha256": sha(a.classifier),
            "train_path": str(a.train_data), "test_path": str(a.test_data),
            "train_stat_signature": stat_signature(a.train_data),
            "test_stat_signature": stat_signature(a.test_data),
            "sources": {name: sha(a.base / name) for name in names},
            "runner_sha256": sha(__file__),
            "kernel_sha256": {name: sha(HERE / name) for name in ("dtw_cband.py", "dtw_original.py")}}


def kernel_check():
    import numpy as np
    from dtw import dtw
    from dtw_cband import dtw_distance_cband
    rng = np.random.default_rng(3402)
    for n, m in [(8, 8), (20, 12), (12, 20), (41, 39), (30, 30)]:
        x, y = rng.normal(size=n), rng.normal(size=m)
        full = dtw(x, y, dist_method="euclidean", keep_internals=True).distance / max(n, m)
        band = dtw_distance_cband(x, y, .1)
        assert np.isfinite(band) and band >= full - 1e-8
        assert np.isclose(dtw_distance_cband(x, y, .999999), full, atol=1e-8)
    print("[CHECK] DTW kernel checks PASS", flush=True)


def prepare(a):
    import numpy as np
    from dtw_cband import dtw_distance_cband
    prep = importlib.import_module("prepare_mef_dtw")
    kernel_check()
    current = fingerprints(a)
    marker = a.root / "PREPARED.json"
    if marker.exists():
        old = read(marker)
        assert old["fingerprints"] == current, "Inputs changed; use a new --output"
        assert all(sha(a.root / name) == h for name, h in old["files"].items())
        print("[PREPARE] verified existing matrices", flush=True)
        return
    original = prep.dtw_similarity
    results = {}
    # Repeat alternating order to reduce systematic warm-up bias.
    for repeat in range(a.repeats):
        for mode in (("full", "cband") if repeat % 2 == 0 else ("cband", "full")):
            elapsed = [0.0, 0]
            def timed(x, y):
                start = time.perf_counter()
                d = original(x, y) if mode == "full" else dtw_distance_cband(x, y, .1)
                elapsed[0] += time.perf_counter() - start
                elapsed[1] += 1
                return d
            prep.dtw_similarity = timed
            target = a.root / f"dtw-{mode}"
            temp = a.root / f".dtw-{mode}-{repeat}"
            if temp.exists():
                shutil.rmtree(temp)
            start = time.perf_counter()
            try:
                prep.prepare(a.train_data, a.test_data, temp)
            finally:
                prep.dtw_similarity = original
            wall = time.perf_counter() - start
            meta = read(temp / "manifest.json")
            meta.update(dtw_mode=mode, band_ratio=.1 if mode == "cband" else None,
                        aggregation="mean of seven duration-rank-matched DTW distances")
            dump(temp / "manifest.json", meta)
            if target.exists():
                for f in ("train_dtw.txt", "test_dtw.txt"):
                    assert sha(temp / f) == sha(target / f), f"Non-reproducible {mode}: {f}"
                assert read(temp / "manifest.json") == read(target / "manifest.json")
                shutil.rmtree(temp)
            else:
                temp.rename(target)
            results.setdefault(mode, []).append({"wall_s": wall, "kernel_s": elapsed[0], "calls": elapsed[1]})
            print("[DTW]", mode, repeat, results[mode][-1], flush=True)
    for split in ("train", "test"):
        x = np.loadtxt(a.root / "dtw-full" / f"{split}_dtw.txt")
        y = np.loadtxt(a.root / "dtw-cband" / f"{split}_dtw.txt")
        assert np.array_equal(x[:, :3], y[:, :3])
        assert np.all(y[:, 3] >= x[:, 3] - 1e-8)
    hist = a.archive / "results" / ("shared" if a.classes == 12 else "dtw")
    if a.classes == 15:
        # Only checksum records, not the matrix files, were committed for 15CCs.
        with (hist / "checksums.csv").open(newline="") as f:
            historical_hashes = {row["file"]: row["sha256"] for row in csv.DictReader(f)}
    else:
        historical_hashes = {f: sha(hist / f) for f in ("train_dtw.txt", "test_dtw.txt")
                             if (hist / f).exists()}
    match = {f: historical_hashes.get(f) == sha(a.root / "dtw-full" / f)
             for f in ("train_dtw.txt", "test_dtw.txt")}
    files = {str(p.relative_to(a.root)): sha(p) for mode in ("full", "cband")
             for p in (a.root / f"dtw-{mode}").iterdir() if p.is_file()}
    dump(a.root / "dtw_timings.json", results)
    dump(a.root / "dataset_manifest.json", {"type": "ordered file metadata, not raw-content hashes",
        "columns": ["env", "filename", "bytes", "mtime_ns"],
        "train_path": str(a.train_data), "test_path": str(a.test_data),
        "train_files": stat_records(a.train_data), "test_files": stat_records(a.test_data)})
    for name in ("dtw_timings.json", "dataset_manifest.json"):
        files[name] = sha(a.root / name)
    dump(marker, {"fingerprints": current, "files": files, "historical_matrix_match": match,
                  "repeats": a.repeats, "commit": git("rev-parse", "HEAD")})
    print("[PREPARE] historical matrix match:", match, flush=True)


def engine():
    return importlib.import_module("mef_experiment")


def cache_args(a):
    return SimpleNamespace(train_data=a.train_data, test_data=a.test_data,
        classifier=a.classifier, shared=a.root / "dtw-full", batch_size=36,
        cache_dir=a.legacy / "cache")


def cache(a):
    import torch
    e = engine()
    assert torch.cuda.is_available(), "CUDA is required"
    prepared = read(a.root / "PREPARED.json")
    assert prepared["fingerprints"] == fingerprints(a)
    for name, h in prepared["files"].items():
        assert sha(a.root / name) == h
    target = a.root / "cache"
    target.mkdir(exist_ok=True)
    marker = target / "COMPLETE.json"
    if marker.exists():
        meta = read(marker)
        assert meta["fingerprints"] == prepared["fingerprints"]
        for name, h in meta["files"].items():
            assert sha(target / name) == h
        print("[CACHE] existing cache verified", flush=True)
        return
    e.seed_all(3402)
    dev = torch.device("cuda:0")
    common = cache_args(a)
    files = {}
    origins = {}
    for train, index in [(True, 0)] + [(False, i) for i in a.indices]:
        split = "train" if train else "test"
        data = a.train_data if train else a.test_data
        dtw, envs = e.load_dtw(common.shared, data, split, dev)
        name = "train.pt" if train else f"test-{index}.pt"
        origin = "recomputed"
        # Use the previously verified 15CCs cache if its strict metadata
        # (including dataset order, source and checkpoint hashes) still matches.
        if a.classes == 15 and (common.cache_dir / name).exists():
            try:
                old = importlib.import_module("mef_observation_cache")
                archived = read(a.archive / "results/cache/build_summary.json")
                expected_sha = next(row["sha256"] for row in archived if row["file"] == name)
                assert sha(common.cache_dir / name) == expected_sha, "Legacy cache SHA mismatch"
                probs, labels = old.read_cache(common, envs, dev, train, index)
                origin = "legacy_verified"
            except (AssertionError, RuntimeError, OSError, ValueError, KeyError, StopIteration) as exc:
                print("[CACHE] legacy miss:", exc, flush=True)
                probs, labels = e.load_observations_uncached(common, dtw, envs, dev, train, index)
        else:
            loader = e.load_observations if a.classes == 12 else e.load_observations_uncached
            probs, labels = loader(common, dtw, envs, dev, train, index)
        probs, labels = probs.detach().cpu(), labels.detach().cpu()
        assert probs.shape == (len(envs), a.classes * (7 if train else 1), a.classes)
        assert labels.shape == (probs.shape[1],)
        assert torch.isfinite(probs).all() and (probs >= 0).all()
        assert torch.allclose(probs.sum(-1), torch.ones_like(probs[..., 0]), atol=1e-5)
        assert torch.bincount(labels, minlength=a.classes).tolist() == [7 if train else 1] * a.classes
        tmp = target / (name + ".tmp")
        torch.save(dict(probs=probs, labels=labels, envs=envs), tmp)
        tmp.replace(target / name)
        check = torch.load(target / name, map_location="cpu", weights_only=True)
        assert torch.equal(check["probs"], probs) and torch.equal(check["labels"], labels)
        files[name] = sha(target / name)
        origins[name] = origin
        print("[CACHE]", name, origin, tuple(probs.shape), flush=True)
    dump(marker, {"fingerprints": prepared["fingerprints"], "files": files, "origins": origins,
                  "torch": str(torch.__version__), "cuda": torch.version.cuda})
    print("[CACHE] ALL PASS", flush=True)


def cached_observations(a):
    import torch
    marker = read(a.root / "cache/COMPLETE.json")
    def load(args, dtw, envs, device, training, index):
        name = "train.pt" if training else f"test-{index}.pt"
        path = a.root / "cache" / name
        assert sha(path) == marker["files"][name]
        data = torch.load(path, map_location="cpu", weights_only=True)
        assert data["envs"] == envs
        return data["probs"].to(device), data["labels"].to(device)
    return load


def worker(a):
    # No changes to original policy, model, optimizer or reward.
    import torch
    e = engine()
    meta = read(a.root / "cache/COMPLETE.json")
    assert meta["torch"] == str(torch.__version__) and meta["cuda"] == torch.version.cuda, "Cache runtime differs"
    e.load_observations = cached_observations(a)
    args = SimpleNamespace(
        phase=a.phase, mode=a.mode, train_data=a.train_data,
        test_data=a.test_data, classifier=a.classifier,
        shared=a.root / f"dtw-{a.dtw}", out=a.run_dir,
        checkpoint=a.checkpoint, seed=a.seed, epochs=1 if a.smoke else 5,
        batch_size=36, k_epochs=1 if a.smoke else 10,
        max_steps=7, max_batches=1 if a.smoke else 0,
        decay=.5, threshold=.7, indices=[0] if a.smoke else a.indices)
    e.main(args)
    dump(a.run_dir / "runtime.json", {"commit": git("rev-parse", "HEAD"),
        "python": sys.version, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "visible": os.environ.get("CUDA_VISIBLE_DEVICES")})


def launch(a, phase, dtw, mode, seed, path, checkpoint=None, smoke=False):
    path.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, "-u", str(__file__), "worker", "--classes", str(a.classes),
        "--output", str(a.output), "--train-data", str(a.train_data), "--test-data", str(a.test_data),
        "--classifier", str(a.classifier), "--dtw", dtw, "--mode", mode, "--seed", str(seed),
        "--phase", phase, "--run-dir", str(path)]
    if checkpoint is not None:
        cmd += ["--checkpoint", str(checkpoint)]
    if smoke:
        cmd += ["--smoke"]
    print("[RUN]", dtw, mode, seed, phase, path, flush=True)
    with (path / "console.log").open("w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=a.base)
    if result.returncode:
        print((path / "console.log").read_text()[-8000:], flush=True)
        raise RuntimeError(f"Failed {phase}: {path}")


def archived_run(a, mode, seed):
    if a.classes == 12:
        archive = a.archive / "results" / ("seed3402" if seed == 3402 else f"multiseed/seed-{seed}")
        relative = Path("train-20261127-113059" if seed == 3402 else f"multiseed/seed-{seed}") / mode / "epoch-5.pt"
        ckpt = a.legacy / relative
        with (a.archive / "checkpoint_manifest.csv").open(newline="") as f:
            matches = [r for r in csv.DictReader(f) if r["file"] == str(relative)]
    else:
        archive = a.archive / "results" / f"seed-{seed}"
        ckpt = a.legacy / "full" / f"seed-{seed}" / mode / "epoch-5.pt"
        with (a.archive / "checkpoint_manifest.csv").open(newline="") as f:
            matches = [r for r in csv.DictReader(f)
                       if int(r["seed"]) == seed and r["mode"] == mode and int(r["epoch"]) == 5]
    assert len(matches) == 1, "Historical checkpoint manifest mismatch"
    assert sha(ckpt) == matches[0]["sha256"], "Historical checkpoint hash mismatch"
    return archive / "test" / mode, ckpt


def records(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def reuse(a, mode, seed, run):
    import torch
    match = read(a.root / "PREPARED.json")["historical_matrix_match"]
    assert all(match.values()), "Historical full DTW tables differ"
    archive, ckpt = archived_run(a, mode, seed)
    old = torch.load(ckpt, map_location="cpu", weights_only=False)
    expected = dict(mode=mode, seed=seed, epochs=5, batch_size=36, k_epochs=10,
                    max_steps=7, max_batches=0, decay=.5, threshold=.7,
                    classifier_sha256=sha(a.classifier),
                    dtw_sha256=sha(a.root / "dtw-full/train_dtw.txt"))
    assert old["mode"] == mode
    for key, val in expected.items():
        assert old["config"].get(key) == val, f"Historical config mismatch: {key}"
    assert old["config"]["indices"] == a.indices
    assert len(read(ckpt.parent / "history.json")) == 5, "Historical training history incomplete"
    launch(a, "test", "full", mode, seed, run / "test", ckpt)
    for idx in a.indices:
        name = f"test-{idx}.csv"
        assert records(archive / name) == records(run / "test" / name), f"Historical predictions differ: {name}"
    assert read(archive / "test_metrics.json") == read(run / "test/test_metrics.json")
    train = run / "train"
    shutil.copytree(ckpt.parent, train, ignore=shutil.ignore_patterns("*.pt"))
    shutil.copy2(ckpt, train / "epoch-5.pt")
    dump(run / "REUSE.json", {"source": str(ckpt), "sha256": sha(ckpt),
        "archive": str(archive), "exact_prediction_match": True,
        "limitation": "Historical raw training data content hashes not recorded."})


def finish(a, run, dtw, mode, seed, smoke):
    test = run / "test"
    train = run / "train"
    metrics = read(test / "test_metrics.json")["aggregate"]
    expected = a.classes * (32 if a.classes == 12 else 16) if smoke else a.expected
    assert metrics["n"] == expected
    assert len(read(train / "history.json")) == (1 if smoke else 5)
    for idx in ([0] if smoke else a.indices):
        rows = records(test / f"test-{idx}.csv")
        assert len(rows) == a.classes * (32 if a.classes == 12 else 16)
        keys = {(r["initial_env"], r["sample_slot"]) for r in rows}
        assert len(keys) == len(rows)
        assert all(len(r["actions"].split()) == int(r["steps"]) for r in rows)
    files = {str(p.relative_to(run)): sha(p) for p in run.rglob("*") if p.is_file() and p.name != "COMPLETE.json"}
    dump(run / "COMPLETE.json", {"dtw": dtw, "mode": mode, "seed": seed, "smoke": smoke,
        "reuse": (run / "REUSE.json").exists(), "n": expected, "commit": git("rev-parse", "HEAD"),
        "prepared_sha256": sha(a.root / "PREPARED.json"), "cache_sha256": sha(a.root / "cache/COMPLETE.json"),
        "files": files})
    print("[COMPLETE]", run, metrics, flush=True)


def run_all(a, smoke=False):
    prepared = read(a.root / "PREPARED.json")
    cache_meta = read(a.root / "cache/COMPLETE.json")
    assert prepared["fingerprints"] == cache_meta["fingerprints"] == fingerprints(a)
    for name, h in prepared["files"].items():
        assert sha(a.root / name) == h
    for name, h in cache_meta["files"].items():
        assert sha(a.root / "cache" / name) == h
    if not smoke:
        for dtw in ("full", "cband"):
            for mode in MODES:
                p = a.root / "smoke" / dtw / mode / "seed-3402/COMPLETE.json"
                check = read(p)
                assert check["smoke"] and check["prepared_sha256"] == sha(a.root / "PREPARED.json")
                assert check["cache_sha256"] == sha(a.root / "cache/COMPLETE.json")
    # Smoke uses all four decision modes across both DTW types, one batch/epoch,
    # one test index; never included in the formal analysis.
    modes = MODES if smoke else a.modes
    seeds = (3402,) if smoke else a.seeds
    for seed in seeds:
        for dtw in ("full", "cband") if smoke else a.dtws:
            for mode in modes:
                run = a.root / ("smoke" if smoke else "runs") / dtw / mode / f"seed-{seed}"
                marker = run / "COMPLETE.json"
                if marker.exists():
                    old = read(marker)
                    assert old["prepared_sha256"] == sha(a.root / "PREPARED.json")
                    assert old["cache_sha256"] == sha(a.root / "cache/COMPLETE.json")
                    assert all(sha(run / f) == h for f, h in old["files"].items())
                    print("[SKIP verified]", run, flush=True)
                    continue
                if run.exists():
                    # Preserve interrupted/failed work, never overwrite.
                    run.rename(run.with_name(run.name + f".incomplete-{time.time_ns()}"))
                run.mkdir(parents=True)
                reused = False
                if not smoke and dtw == "full" and a.reuse_full:
                    try:
                        reuse(a, mode, seed, run)
                        reused = True
                    except (AssertionError, OSError, KeyError, ValueError, RuntimeError) as exc:
                        failed = run.with_name(run.name + f".reuse-rejected-{time.time_ns()}")
                        run.rename(failed)
                        run.mkdir()
                        dump(run / "REUSE_REJECTED.json", {"reason": str(exc), "preserved": str(failed)})
                        print("[REUSE rejected; retraining]", exc, flush=True)
                if not reused:
                    launch(a, "train", dtw, mode, seed, run / "train", smoke=smoke)
                    launch(a, "test", dtw, mode, seed, run / "test",
                           run / "train" / ("epoch-1.pt" if smoke else "epoch-5.pt"), smoke)
                finish(a, run, dtw, mode, seed, smoke)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "cache", "smoke", "run", "worker"])
    p.add_argument("--classes", type=int, required=True, choices=[12, 15])
    p.add_argument("--output", type=Path, default=LEGACY / "final-integration")
    for key in ("train-data", "test-data", "classifier"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--dtws", nargs="+", choices=["full", "cband"], default=["full", "cband"])
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    p.add_argument("--reuse-full", action="store_true")
    p.add_argument("--phase", choices=["train", "test"])
    p.add_argument("--dtw", choices=["full", "cband"])
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--seed", type=int, default=3402)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = setup(parse())
    if a.command == "prepare":
        assert a.repeats >= 1
        prepare(a)
    elif a.command == "cache":
        cache(a)
    elif a.command == "smoke":
        run_all(a, True)
    elif a.command == "run":
        run_all(a)
    else:
        worker(a)
