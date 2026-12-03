# CClinguist final integration

Read EXPERIMENT_PROTOCOL.md before running. This directory adds a controlled
experiment around the unchanged 12CCs/15CCs MEF engines. Historical DTW v2
median1 results must not be inserted into the mean7 factorial table.

## Server quick start

Activate the original experiment Python/CUDA environment first. Defaults use
the existing CClinguist and CClinguist-mef-15ccs project directories for data
and original classifier weights. A separate worktree avoids disturbing them.

```bash
cd ~/dl-workspace/projects/CClinguist
git fetch origin
git worktree add --track -b experiment/final-integration \
    ../CClinguist-final-integration origin/experiment/final-integration
cd ../CClinguist-final-integration
nvidia-smi
```

Run the following two commands in separate terminals only if both GPUs are
available (otherwise run sequentially on the available device).

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/final_integration/launch.sh preflight 12
CUDA_VISIBLE_DEVICES=1 bash experiments/final_integration/launch.sh preflight 15
```

Preflight runs py_compile, three paired DTW timing repetitions, a verified
classifier observation cache, all eight smoke configurations, fixed-path
replay, and policy-disjoint 5/2 training-derived validation with six alpha
values and five fixed-policy stopping thresholds. A failed step stops the
pipeline. Review the validation results before starting formal runs.

```bash
python experiments/final_integration/archive.py --stage preflight --snapshot preflight-v1
git add -f experiments/final_integration/archives/preflight-v1
git commit -m "Archive integration preflight and held-out validation results"
git push origin HEAD
```

The primary factorial protocol uses the frozen alpha=.5, threshold=.7 and
mean7 matrices, irrespective of exploratory validation outcomes. Do not
post-hoc tune on the already examined final test datasets. If a new method
is justified, preregister a separate experiment and preserve the primary
factorial comparison.

After both preflights pass:

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/final_integration/launch.sh formal 12
CUDA_VISIBLE_DEVICES=1 bash experiments/final_integration/launch.sh formal 15
python experiments/final_integration/archive.py --stage formal --snapshot formal-v1
git add -f experiments/final_integration/archives/formal-v1
git commit -m "Archive unified factorial experiments and analysis"
git push origin HEAD
```

The formal script runs 24 configurations per dataset (8 x 3 seeds), attempts
strict reuse of Full DTW epoch-5 checkpoints with exact prediction replay,
and retrains if reuse is rejected. Reruns skip verified COMPLETE markers;
failed attempts are preserved separately. Only one runner per dataset/output
root should be active at a time. Set OUTPUT to a new directory if code/input
fingerprints change, rather than deleting prior results. Set PYTHON_BIN to
override Python. If default data or classifier paths do not exist, pass
--train-data /path --test-data /path --classifier /path to launch.sh and
use identical overrides throughout. When OUTPUT is overridden, pass the same
path to archive.py --output.

## Result locations

Default server root:
`~/dl-workspace/experiment-results/CClinguist/final-integration`.

Per dataset: PREPARED.json, dataset_manifest.json, dtw_timings.json, dtw-full,
dtw-cband, cache, smoke, policy_validation, validation_fixed_path, runs,
analysis, logs. The archive exports prediction CSVs, metrics, logs, plots,
DTW matrices and metadata, trajectory gzip files, and artifact SHA256s.
Raw datasets, classifier weights, PPO checkpoints and cache tensors remain
on the server. Dataset file signatures use names, sizes and mtimes, not full
raw-content hashes. Replay trajectories are reconstructed from recorded paths
and cached probabilities; inspect REPLAY_MISMATCH.csv if present and do not
use unverified traces as evidence.

## Status at code delivery

- Stage 1: branch and primary protocol established, archive evidence inspected;
  historical reuse still requires server replay and hash verification.
- Stage 2: joint implementation and checks committed; runtime smoke pending.
- Stage 3: training-derived split, alpha/threshold sweeps and fixed-path replay
  code committed; results pending. Frozen classifier may have seen these
  traces, so this is PPO-level holdout, not an independent classifier test.
- Stages 4, 6, 7: formal runner, export and analysis code ready for server;
  no new empirical results claimed.
- Stage 5: mean7 DTW timing and threshold diagnostic implemented. Additional
  band-width sensitivity and original-paper protocol evaluation require
  separate experimental design and evidence; historical label-selected Top-3
  diagnostics are not valid deployment accuracy.
- Stage 8: paper and report conclusions depend on verified results. Preserve
  negative results and distinguish official CClinguist from corrected baseline.

No server/GPU execution has been performed by the GitHub connector.
