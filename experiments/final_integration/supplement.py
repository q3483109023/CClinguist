#!/usr/bin/env python3
"""Post-factorial diagnostics: fixed-root voting and exploratory DTW windows."""
import argparse
import csv
import json
import os
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import f1_score
from run import HERE, LEGACY, MODES, SEEDS, setup, engine, sha, read, dump, git, fingerprints, cached_observations
from diagnostics import load_cache, load_records, write_csv
from dtw_cband import dtw_distance_cband

WINDOWS = (.05, .1, .2, .5)
EXTRA = (.05, .2, .5)
SEED = 3402


def verify(a):
    prepared = read(a.root/"PREPARED.json")
    cached = read(a.root/"cache/COMPLETE.json")
    assert prepared["fingerprints"] == cached["fingerprints"] == fingerprints(a)
    for name,h in prepared["files"].items():
        assert sha(a.root/name)==h
    for name,h in cached["files"].items():
        assert sha(a.root/"cache"/name)==h
    for d in ("full","cband"):
        for m in MODES:
            for s in SEEDS:
                folder=a.root/"runs"/d/m/f"seed-{s}"
                marker=read(folder/"COMPLETE.json")
                assert (marker["dtw"],marker["mode"],marker["seed"])==(d,m,s)
                assert not marker["smoke"]
                assert marker["prepared_sha256"]==sha(a.root/"PREPARED.json")
                assert marker["cache_sha256"]==sha(a.root/"cache/COMPLETE.json")
                for name,h in marker["files"].items():
                    assert sha(folder/name)==h


def root_vote(a,dest):
    # Select three common roots by class-balanced held-out first-observation
    # accuracy, before reading any test predictions. All methods share roots.
    train=load_cache(a.root,"train.pt")
    split=read(a.root/"policy_validation/split.json")
    labels=train["labels"]
    slots=torch.tensor(split["val_slots"],dtype=torch.long)
    assert len(slots)==2*a.classes
    assert torch.bincount(labels[slots],minlength=a.classes).tolist()==[2]*a.classes
    envs=train["envs"]
    manifest=read(a.root/"dtw-full/manifest.json")
    assert envs==manifest["train_envs"]==split["envs"]
    test_envs=manifest["test_envs"]
    ranking=[]
    for name in test_envs:
        p=train["probs"][envs.index(name),slots]
        score=float((p.argmax(-1)==labels[slots]).double().mean())
        ranking.append({"profile":name,"validation_accuracy":score,"test_root_id":test_envs.index(name)+1})
    ranking.sort(key=lambda row:(-row["validation_accuracy"],row["profile"]))
    roots=[r["test_root_id"] for r in ranking[:3]]
    write_csv(dest/"root_ranking.csv",ranking)
    dump(dest/"root_selection.json",{"rule":"common three roots ranked on held-out training first-probe accuracy; lexical tie",
        "roots":ranking[:3],"test_labels_used_for_selection":False,
        "training_cache_sha256":sha(a.root/"cache/train.pt"),
        "split_sha256":sha(a.root/"policy_validation/split.json"),
        "limitations":"E1-style offline adaptation; rank-matched repeated slots, not live connection identity; 9/10 available trials per class."})
    results=[]
    all_votes=[]
    for d in ("full","cband"):
        for mode in MODES:
            for seed in SEEDS:
                y,p,steps=[],[],[]
                for index in a.indices:
                    rows=load_records(a.root/"runs"/d/mode/f"seed-{seed}"/"test"/f"test-{index}.csv")
                    lookup={(int(r["initial_env"]),int(r["sample_slot"])):r for r in rows}
                    for slot in range(a.classes):
                        selected=[lookup[(r,slot)] for r in roots]
                        truth=int(selected[0]["label"])
                        assert all(int(r["label"])==truth for r in selected)
                        votes=[int(r["prediction"]) for r in selected]
                        # 3-way tie: use the prediction of the validation-ranked first root.
                        count=Counter(votes)
                        pred=max(votes,key=lambda v:count[v])
                        cost=sum(int(r["steps"]) for r in selected)
                        y.append(truth); p.append(pred); steps.append(cost)
                        all_votes.append(dict(dtw=d,mode=mode,seed=seed,index=index,slot=slot,label=truth,
                            prediction=pred,votes=" ".join(map(str,votes)),total_probes=cost))
                results.append(dict(dtw=d,mode=mode,seed=seed,n=len(y),
                    accuracy=float(np.mean(np.array(y)==np.array(p))),
                    macro_f1=f1_score(y,p,labels=list(range(a.classes)),average="macro",zero_division=0),
                    mean_total_probes=float(np.mean(steps))))
    write_csv(dest/"three_root_votes.csv",all_votes)
    write_csv(dest/"three_root_metrics.csv",results)
    summary=[]
    for d in ("full","cband"):
        for mode in MODES:
            selected=[r for r in results if r["dtw"]==d and r["mode"]==mode]
            record=dict(dtw=d,mode=mode)
            for metric in ("accuracy","macro_f1","mean_total_probes"):
                v=[r[metric] for r in selected]
                record[metric+"_mean"]=float(np.mean(v))
                record[metric+"_std"]=float(np.std(v,ddof=1))
            summary.append(record)
    write_csv(dest/"three_root_summary.csv",summary)
    print("[ROOT VOTE] ALL PASS",roots,flush=True)


def table(path,mat):
    rows=[(e+1,i,j,m[i,j]) for e,m in enumerate(mat)
          for i in range(mat.shape[1]) for j in range(i,mat.shape[1])]
    np.savetxt(path,np.array(rows),delimiter="\t",fmt=["%d","%d","%d","%.17g"])


def prepare_windows(a,dest):
    marker=dest/"MATRICES.json"
    if marker.exists():
        meta=read(marker)
        assert meta["prepared_sha256"]==sha(a.root/"PREPARED.json")
        for name,h in meta["files"].items():
            assert sha(dest/name)==h
        return
    e=engine()
    from dtw_cal import dtw_similarity
    manifest=read(a.root/"dtw-full/manifest.json")
    train_envs,test_envs=manifest["train_envs"],manifest["test_envs"]
    start=time.perf_counter()
    ds=e.Dataset(36,str(a.train_data),None,[0])
    kwargs={"num_cluster":a.classes} if a.classes==15 else {}
    ds.make_dataset_1209(36,train=True,train_data_num=7,**kwargs)
    assert os.listdir(a.train_data)==train_envs
    assert ds.input_data_num==7
    assert len(ds.x_trace)==len(ds.y)==len(ds.x_env_id)==len(train_envs)*a.classes*7
    by_class=defaultdict(list)
    for trace,label,env in zip(ds.x_trace,ds.y,ds.x_env_id):
        v=np.asarray(trace,dtype=np.float64)[:,1]
        assert len(v) and np.isfinite(v).all()
        by_class[int(env[0]),int(label[0])].append(v)
    load_s=time.perf_counter()-start
    k=a.classes
    full=np.loadtxt(a.root/"dtw-full/train_dtw.txt")
    full_dist=full[:,3]
    results=[]
    files={}
    # Common preloaded traces: one diagnostic timing per ratio (not the
    # primary three-repetition end-to-end timing benchmark).
    for ratio in (None,*WINDOWS):
        name="full" if ratio is None else f"band-{ratio:g}"
        folder=dest/name
        folder.mkdir(exist_ok=True)
        mat=np.zeros((len(train_envs),k,k),dtype=np.float64)
        calls=0
        elapsed=0.
        start=time.perf_counter()
        for env in range(1,len(train_envs)+1):
            for i in range(k):
                for j in range(i+1,k):
                    x,y=by_class[env,i],by_class[env,j]
                    assert len(x)==len(y)==7
                    vals=[]
                    for v,w in zip(x,y):
                        t=time.perf_counter()
                        d=dtw_similarity(v,w) if ratio is None else dtw_distance_cband(v,w,ratio)
                        elapsed+=time.perf_counter()-t
                        calls+=1
                        vals.append(d)
                    mat[env-1,i,j]=mat[env-1,j,i]=np.mean(vals)
        assert np.isfinite(mat).all() and (mat>=0).all()
        table(folder/"train_dtw.txt",mat)
        table(folder/"test_dtw.txt",mat[[train_envs.index(x) for x in test_envs]])
        wall=time.perf_counter()-start
        current=np.loadtxt(folder/"train_dtw.txt")
        assert np.array_equal(current[:,:3],full[:,:3])
        delta=current[:,3]-full_dist
        assert (delta>=-1e-8).all()
        non_diag=full[:,1]!=full[:,2]
        rel=np.abs(delta[non_diag])/np.maximum(full_dist[non_diag],1e-12)
        results.append(dict(window=name,ratio="full" if ratio is None else ratio,calls=calls,
            kernel_s=elapsed,preloaded_matrix_s=wall,shared_trace_load_s=load_s,
            changed_fraction=float(np.mean(np.abs(delta[non_diag])>1e-8)),
            mean_absolute_delta=float(np.abs(delta[non_diag]).mean()),
            median_relative_delta=float(np.median(rel)),p95_relative_delta=float(np.quantile(rel,.95))))
        if ratio is None or ratio==.1:
            reference=a.root/("dtw-full" if ratio is None else "dtw-cband")
            for f in ("train_dtw.txt","test_dtw.txt"):
                assert sha(folder/f)==sha(reference/f),f"matrix reference mismatch {name}/{f}"
        dump(folder/"manifest.json",{**manifest,"dtw_mode":"full" if ratio is None else "cband",
             "band_ratio":ratio,"aggregation":"mean7","test_traces_used":False})
        for f in ("train_dtw.txt","test_dtw.txt","manifest.json"):
            files[str((folder/f).relative_to(dest))]=sha(folder/f)
        print("[WINDOW]",results[-1],flush=True)
    write_csv(dest/"matrix_sensitivity.csv",results)
    files["matrix_sensitivity.csv"]=sha(dest/"matrix_sensitivity.csv")
    dump(marker,{"prepared_sha256":sha(a.root/"PREPARED.json"),"files":files})


def window_runs(a,dest):
    e=engine()
    e.load_observations=cached_observations(a)
    output=[]
    for ratio in (None,*WINDOWS):
        name="full" if ratio is None else f"band-{ratio:g}"
        if ratio in (None,.1):
            ref=a.root/"runs"/("full" if ratio is None else "cband")/"mef"/f"seed-{SEED}"
            metrics=read(ref/"test/test_metrics.json")["aggregate"]
            origin="formal_reference"
        else:
            run=dest/name/"seed-3402"
            marker=run/"COMPLETE.json"
            if marker.exists():
                meta=read(marker)
                assert meta["matrices_sha256"]==sha(dest/"MATRICES.json")
                assert meta["cache_sha256"]==sha(a.root/"cache/COMPLETE.json")
                for p,h in meta["files"].items():
                    assert sha(run/p)==h
            else:
                if run.exists():
                    run.rename(run.with_name(run.name+f".incomplete-{time.time_ns()}"))
                run.mkdir()
                args=SimpleNamespace(phase="train",mode="mef",train_data=a.train_data,test_data=a.test_data,
                    classifier=a.classifier,shared=dest/name,out=run/"train",checkpoint=None,
                    seed=SEED,epochs=5,batch_size=36,k_epochs=10,max_steps=7,max_batches=0,
                    decay=.5,threshold=.7,indices=a.indices)
                print("[WINDOW TRAIN]",name,flush=True)
                e.main(args)
                args.phase="test"
                args.out=run/"test"
                args.checkpoint=run/"train/epoch-5.pt"
                e.main(args)
                assert len(read(run/"train/history.json"))==5
                assert read(run/"test/test_metrics.json")["aggregate"]["n"]==a.expected
                files={str(p.relative_to(run)):sha(p) for p in run.rglob("*") if p.is_file()}
                dump(marker,{"matrices_sha256":sha(dest/"MATRICES.json"),
                    "cache_sha256":sha(a.root/"cache/COMPLETE.json"),"files":files})
            metrics=read(run/"test/test_metrics.json")["aggregate"]
            origin="new_training"
        output.append(dict(window=name,seed=SEED,origin=origin,n=metrics["n"],
            accuracy=metrics["accuracy"],macro_f1=metrics["macro_f1"],mean_steps=metrics["mean_steps"],
            multi_accuracy=metrics["multi_accuracy"]))
    write_csv(dest/"window_policy_results.csv",output)


def run(a):
    a=setup(a)
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    verify(a)
    dest=a.root/"supplement"
    dest.mkdir(exist_ok=True)
    root_vote(a,dest)
    windows=dest/"windows"
    windows.mkdir(exist_ok=True)
    prepare_windows(a,windows)
    window_runs(a,windows)
    files={str(p.relative_to(dest)):sha(p) for p in dest.rglob("*") if p.is_file()
           and p!=dest/"COMPLETE.json" and not any(".incomplete-" in x for x in p.parts)}
    dump(dest/"COMPLETE.json",{"commit":git("rev-parse","HEAD"),"files":files,
        "formal_prepared_sha256":sha(a.root/"PREPARED.json"),
        "limitations":"E1-style offline common roots, not exact official reproduction; window policy sweep one seed, exploratory only."})
    print("[SUPPLEMENT] ALL PASS",a.classes,flush=True)


def export(a):
    for k in (12,15):
        src=a.output.resolve()/f"{k}ccs/supplement"
        meta=read(src/"COMPLETE.json")
        dst=HERE/"archives"/"supplement-v1"/f"{k}ccs"
        dst.mkdir(parents=True,exist_ok=True)
        manifest=[]
        for name,h in {**meta["files"],"COMPLETE.json":sha(src/"COMPLETE.json")}.items():
            p=src/name
            assert sha(p)==h
            include=p.suffix!=".pt" and not (p.parent.name=="train" and p.name.startswith("epoch-") and p.suffix==".csv")
            if include:
                out=dst/name
                out.parent.mkdir(parents=True,exist_ok=True)
                if out.exists():
                    assert sha(out)==h
                else:
                    shutil.copy2(p,out)
            manifest.append(dict(relative_path=name,server_path=str(p),bytes=p.stat().st_size,sha256=h,included=include))
        write_csv(dst/"artifact_manifest.csv",manifest)
        print("[SUPPLEMENT EXPORT] ALL PASS",k,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["run","export"])
    p.add_argument("--classes",type=int,choices=[12,15])
    p.add_argument("--output",type=Path,default=LEGACY/"final-integration")
    for key in ("train-data","test-data","classifier"):
        p.add_argument("--"+key,type=Path)
    a=p.parse_args()
    if a.command=="run":
        if a.classes is None:
            p.error("--classes required for run")
        run(a)
    else:
        export(a)
