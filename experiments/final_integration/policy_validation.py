#!/usr/bin/env python3
"""Train-derived, policy-disjoint validation; never use final test observations."""
import argparse
import csv
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from run import LEGACY, setup, engine, sha, read, dump, git, stat_signature
from diagnostics import load_cache, write_csv, DECAYS, THRESHOLDS

# Ranks among the seven original training traces, chosen before results.
FIT_RANKS = [0, 2, 3, 4, 6]
VAL_RANKS = [1, 5]


def slots_for(labels, ranks):
    return torch.cat([torch.where(labels == c)[0][ranks] for c in range(int(labels.max())+1)]).sort().values


def prepare(a, probs, labels, envs, target):
    e = engine()
    # Re-read only the original training traces. The final test directory
    # is not consulted to form the validation DTW matrix or observations.
    ds = e.Dataset(36, str(a.train_data), None, [0])
    kwargs = {"num_cluster": a.classes, "only_newcca": False} if a.classes == 15 else {}
    ds.make_dataset_1209(36, train=True, train_data_num=7, **kwargs)
    k, n = a.classes, len(envs)
    assert os.listdir(a.train_data) == envs
    actual_labels = np.asarray(ds.y).reshape(n, k*7)
    assert np.array_equal(actual_labels, np.broadcast_to(labels.numpy(), actual_labels.shape))
    assert np.array_equal(np.asarray(ds.x_env_id).reshape(n,k*7),
                          np.broadcast_to(np.arange(1,n+1)[:,None], (n,k*7)))
    from dtw_cal import dtw_similarity
    full = np.zeros((n,k,k), dtype=np.float64)
    for env in range(n):
        raw = [np.asarray(t,dtype=np.float64)[:,1] for t in ds.x_trace[env*k*7:(env+1)*k*7]]
        for i in range(k):
            si = np.flatnonzero(actual_labels[env]==i)[FIT_RANKS]
            for j in range(i+1,k):
                sj = np.flatnonzero(actual_labels[env]==j)[FIT_RANKS]
                d = np.mean([dtw_similarity(raw[x],raw[y]) for x,y in zip(si,sj)])
                full[env,i,j] = full[env,j,i] = d
        print("[VAL DTW]", env+1, n, flush=True)
    assert np.isfinite(full).all() and (full>=0).all()
    target.mkdir(parents=True,exist_ok=False)
    rows = [(env+1,i,j,full[env,i,j]) for env in range(n) for i in range(k) for j in range(i,k)]
    for split in ("train","test"):
        np.savetxt(target/f"{split}_dtw.txt",np.array(rows),delimiter="\t",
                   fmt=["%d","%d","%d","%.17g"])
    source = read(a.root/"dtw-full/manifest.json")
    dump(target/"manifest.json", {
        "train_envs":envs, "test_envs":envs,
        "train_path":str(a.train_data), "test_path":str(a.train_data),
        "class_names_by_id":source["class_names_by_id"], "samples_per_class":5,
        "aggregation":"mean of five duration-rank-matched FIT traces only",
        "test_traces_used":False, "fit_ranks":FIT_RANKS, "validation_ranks":VAL_RANKS,
        "training_cache_sha256":sha(a.root/"cache/train.pt"),
        "train_stat_signature":stat_signature(a.train_data),
        "files":{name:sha(target/name) for name in ("train_dtw.txt","test_dtw.txt")}})


def main(a):
    a = setup(a)
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    e = engine()
    data = load_cache(a.root,"train.pt")
    probs, labels, envs = data["probs"],data["labels"],data["envs"]
    fit, val = slots_for(labels,FIT_RANKS),slots_for(labels,VAL_RANKS)
    assert len(fit)==a.classes*5 and len(val)==a.classes*2
    assert not set(fit.tolist()) & set(val.tolist())
    dest = a.root/"policy_validation"
    dest.mkdir(exist_ok=True)
    shared = dest/"dtw-fit5"
    if not shared.exists():
        prepare(a,probs,labels,envs,shared)
    m = read(shared/"manifest.json")
    assert m["training_cache_sha256"]==sha(a.root/"cache/train.pt")
    assert m["train_stat_signature"]==stat_signature(a.train_data)
    assert m["fit_ranks"]==FIT_RANKS and m["validation_ranks"]==VAL_RANKS
    for name,h in m["files"].items():
        assert sha(shared/name)==h
    dump(dest/"split.json",{"fit_slots":fit.tolist(),"val_slots":val.tolist(),
        "fit_ranks":FIT_RANKS,"val_ranks":VAL_RANKS,"envs":envs,
        "fit_n":len(envs)*len(fit),"val_n":len(envs)*len(val),
        "classifier_limit":"Frozen original classifier may have seen validation traces; only PPO/DTW holdout.",
        "padding_limit":"Frozen probabilities retain original dataset-wide padding.",
        "commit":git("rev-parse","HEAD")})
    def observations(args, dtw, expected_envs, device, training, index):
        assert expected_envs == envs
        ids = fit if training else val
        return probs[:,ids].to(device), labels[ids].to(device)
    e.load_observations = observations
    dtw, _ = e.load_dtw(shared,a.train_data,"test",device)
    vp, vl = probs[:,val].to(device),labels[val].to(device)
    ids = torch.arange(vp.shape[0]*vp.shape[1],device=device)
    results = []
    for alpha in DECAYS:
        mode = "no_mask" if alpha==0 else "mef"
        name = f"alpha-{alpha:g}"
        run = dest/name
        if (run/"COMPLETE.json").exists():
            saved=read(run/"COMPLETE.json")
            assert saved["matrix_sha256"]==sha(shared/"train_dtw.txt")
            assert saved["training_cache_sha256"]==sha(a.root/"cache/train.pt")
            assert sha(run/"train/epoch-5.pt")==saved["checkpoint_sha256"]
            assert sha(run/"thresholds.csv")==saved["thresholds_sha256"]
            with (run/"thresholds.csv").open(newline="") as f:
                results.extend(list(csv.DictReader(f)))
            continue
        args=SimpleNamespace(phase="train",mode=mode,train_data=a.train_data,test_data=a.train_data,
            shared=shared,classifier=a.classifier,out=run/"train",checkpoint=None,seed=3402,
            epochs=5,batch_size=36,k_epochs=10,max_steps=7,max_batches=0,decay=alpha,
            threshold=.7,indices=[0])
        ckpt=run/"train/epoch-5.pt"
        recovered=False
        if run.exists():
            try:
                payload=torch.load(ckpt,map_location="cpu",weights_only=False)
                expected={key: str(value) if isinstance(value,Path) else value
                          for key,value in vars(args).items()}
                expected.update(classifier_sha256=sha(a.classifier),
                                dtw_sha256=sha(shared/"train_dtw.txt"))
                assert payload["mode"]==mode
                assert all(payload["config"].get(key)==value for key,value in expected.items())
                assert read(run/"train/config.json")==payload["config"]
                history=read(run/"train/history.json")
                assert [row["epoch"] for row in history]==list(range(1,6))
                assert all(row["n"]==len(envs)*len(fit) for row in history)
                assert all((run/"train"/f"epoch-{i}.csv").is_file() for i in range(1,6))
                recovered=True
                print("[VAL RESUME] Reusing completed training:",ckpt,flush=True)
            except (OSError,RuntimeError,EOFError,AssertionError,KeyError,ValueError,TypeError) as exc:
                old=run.with_name(run.name+f".incomplete-{time.time_ns()}")
                run.rename(old)
                print("[VAL RESUME] Incomplete training preserved:",old,str(exc),flush=True)
        if not recovered:
            run.mkdir()
            e.main(args)
        payload=torch.load(ckpt,map_location=device,weights_only=False)
        policy=e.make_policy(device)
        policy.load_state_dict(payload["policy"])
        # Legacy ActorCritic assigns self.train = opts.train (a bool),
        # shadowing nn.Module.train(). Calling policy.eval() therefore fails.
        # Use the base method explicitly; the child modules implement train().
        # Preserve the legacy attribute and original MEF model source hashes.
        torch.nn.Module.train(policy, False)
        output=[]
        # Test-time threshold sensitivity: the PPO policy was trained at .7;
        # threshold sweep is a fixed-policy diagnostic, not retraining.
        for threshold in THRESHOLDS:
            args.threshold=threshold
            rows, actions=[],[]
            for batch in ids.split(36):
                _,r,act=e.rollout(policy,dtw,vp,vl,batch,args,False)
                rows.append(r); actions.append(act)
            rows,actions=np.concatenate(rows),np.concatenate(actions)
            assert len(rows)==len(envs)*len(val)
            metrics=e.metrics(rows)
            metrics.pop("voting_accuracy",None)
            output.append({"alpha":alpha,"mode":mode,"threshold":threshold,**metrics})
            e.save_rows(run/f"val-threshold-{threshold:g}.csv",rows,actions)
        write_csv(run/"thresholds.csv",output)
        dump(run/"COMPLETE.json",{"matrix_sha256":sha(shared/"train_dtw.txt"),
            "training_cache_sha256":sha(a.root/"cache/train.pt"),
            "checkpoint_sha256":sha(ckpt),"thresholds_sha256":sha(run/"thresholds.csv")})
        results.extend(output)
    write_csv(dest/"alpha_threshold_results.csv",results)
    print("[POLICY VALIDATION] ALL PASS",dest,flush=True)
    print("Primary factorial remains alpha=.5, threshold=.7; these results may justify a separately frozen follow-up.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--classes",type=int,choices=[12,15],required=True)
    p.add_argument("--output",type=Path,default=LEGACY/"final-integration")
    for key in ("train-data","test-data","classifier"):
        p.add_argument("--"+key,type=Path)
    main(p.parse_args())
