#!/usr/bin/env python3
"""Export verified, Git-friendly results; raw datasets and weights stay on server."""
import argparse
import csv
import shutil
from pathlib import Path
from run import HERE, LEGACY, MODES, SEEDS, read, sha, dump, git


def verify_marker(path):
    meta = read(path)
    for name,h in meta.get("files",{}).items():
        assert sha(path.parent/name)==h, f"Artifact hash mismatch: {path.parent/name}"
    return meta


def export(a, k):
    root = a.output.resolve()/f"{k}ccs"
    dst = a.dest.resolve()/a.snapshot/f"{k}ccs"
    dst.mkdir(parents=True, exist_ok=True)
    prepared=verify_marker(root/"PREPARED.json")
    cached=verify_marker(root/"cache/COMPLETE.json")
    assert prepared["fingerprints"]==cached["fingerprints"]
    manifest=[]
    def record(p, include=True):
        if not p.is_file():
            raise FileNotFoundError(p)
        rel=p.relative_to(root)
        size=p.stat().st_size
        digest=sha(p)
        include=include and size<=40*1024**2
        row={"relative_path":str(rel),"server_path":str(p),"bytes":size,
             "sha256":digest,"included_in_git_export":include}
        manifest.append(row)
        if include:
            out=dst/rel
            out.parent.mkdir(parents=True,exist_ok=True)
            if out.exists():
                assert sha(out)==digest,f"Export exists with different content: {out}; choose new --snapshot"
            else:
                shutil.copy2(p,out)
    for name in ("PREPARED.json","dataset_manifest.json","dtw_timings.json","cache/COMPLETE.json"):
        record(root/name)
    for mode in ("full","cband"):
        for name in ("manifest.json","train_dtw.txt","test_dtw.txt"):
            record(root/f"dtw-{mode}"/name)
    for name in cached["files"]:
        record(root/"cache"/name,False)
    groups=[("smoke",(3402,))]
    if a.stage=="formal":
        groups.append(("runs",SEEDS))
    for group,seeds in groups:
        for mode in ("full","cband"):
            for decision in MODES:
                for seed in seeds:
                    run=root/group/mode/decision/f"seed-{seed}"
                    meta=verify_marker(run/"COMPLETE.json")
                    assert meta["smoke"]==(group=="smoke")
                    assert meta["prepared_sha256"]==sha(root/"PREPARED.json")
                    assert meta["cache_sha256"]==sha(root/"cache/COMPLETE.json")
                    record(run/"COMPLETE.json")
                    for name in sorted(meta["files"]):
                        p=run/name
                        # Preserve full hashes, while keeping all bulky model
                        # weights and per-epoch training sample rows on server.
                        include=p.suffix!=".pt" and not (
                            p.parent.name=="train" and p.name.startswith("epoch-") and p.suffix==".csv")
                        record(p,include)
    for alpha in (0., .1, .25, .5, .75, 1.):
        val = root/"policy_validation"/f"alpha-{alpha:g}"
        vm = read(val/"COMPLETE.json")
        assert sha(val/"train/epoch-5.pt")==vm["checkpoint_sha256"]
        assert sha(val/"thresholds.csv")==vm["thresholds_sha256"]
    for name in ("validation_fixed_path","policy_validation","analysis","logs"):
        if name=="analysis" and a.stage!="formal":
            continue
        folder=root/name
        if not folder.exists():
            if name=="analysis":
                raise FileNotFoundError(folder)
            continue
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or any(".incomplete-" in part for part in p.parts):
                continue
            include=p.suffix!=".pt" and not (
                p.parent.name=="train" and p.name.startswith("epoch-") and p.suffix==".csv")
            record(p,include)
    with (dst/"artifact_manifest.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    dump(dst/"EXPORT.json",{"stage":a.stage,"classes":k,
        "experiment_commit":prepared["commit"],"export_commit":git("rev-parse","HEAD"),
        "files_included":sum(r["included_in_git_export"] for r in manifest),
        "files_server_only":sum(not r["included_in_git_export"] for r in manifest),
        "manifest_sha256":sha(dst/"artifact_manifest.csv")})
    print("[ARCHIVE] ALL PASS",dst,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--classes",type=int,nargs="+",choices=[12,15],default=[12,15])
    p.add_argument("--output",type=Path,default=LEGACY/"final-integration")
    p.add_argument("--dest",type=Path,default=HERE/"archives")
    p.add_argument("--stage",choices=["preflight","formal"],required=True)
    p.add_argument("--snapshot",required=True)
    a=p.parse_args()
    assert Path(a.snapshot).name==a.snapshot and a.snapshot not in (".","..")
    for k in a.classes:
        export(a,k)
