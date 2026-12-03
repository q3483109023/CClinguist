# Final experiment freeze (2026-12-03)

## Evidence and status
Read archives/preflight-v1, formal-v1 and supplement-v1 for both 12CCs and 15CCs.
Preflight: 8 smoke + 6 policy-validation runs per dataset. Formal: 24 per dataset (12 historical Full verified replays, 12 new CBand runs). Supplement: 3 new window policies per dataset, each COMPLETE plus dataset COMPLETE and SHA256 manifest. All required archive markers observed. This is a remote archive review, not an independent rerun or recomputation of every server-only weight hash.
No further GPU experiments required for the defined course scope. Freeze Mean7, CBand ratio .10, MEF decay .5, confidence .7, maximum 7 probes; retain all eight cells and negative results. No test-based re-tuning. The selected method is a comparative winner of the fixed factorial, not an untouched confirmation set.

## Supplement
Three common roots selected from training-derived held-out first-probe accuracy; tie by lexical profile name. 12CCs: RTT 120 ms, BW 1000/400/600 Kbps; 15CCs: RTT 160/200/120 ms, BW 600 Kbps. All eight methods share roots; final test labels not used to select roots. Vote over same rank-matched class/trial slots; not necessarily same real connection. 108/150 votes per seed, 3 seeds. Three-way ties resolved by highest-ranked root prediction.
| Method | 12 Accuracy mean +/- SD (%) | 15 Accuracy mean +/- SD (%) |
|---|---:|---:|
| Full Baseline | 84.57 +/- 1.07 | 75.78 +/- 2.52 |
| Full No Mask | 83.02 +/- 1.93 | 75.33 +/- 1.33 |
| Full Fusion Mask | 85.19 +/- 0.00 | 79.33 +/- 4.16 |
| Full MEF | 86.11 +/- 0.93 | 76.22 +/- 6.30 |
| CBand Baseline | 85.49 +/- 0.53 | 82.00 +/- 0.00 |
| CBand No Mask | 84.26 +/- 1.60 | 79.33 +/- 2.31 |
| CBand Fusion Mask | 86.11 +/- 0.00 | 83.33 +/- 1.15 |
| CBand MEF | 85.80 +/- 0.53 | 86.67 +/- 0.00 |

Joint vs Full Baseline: +1.23/+10.89 pp, Macro-F1 84.16->85.65/74.43->86.53%, mean total probes 3.2994->3.2377/4.6378->4.7156. 12 joint not best (0.31 pp below two tied best); 15 joint best, 130/150 votes correct each seed. Zero accuracy SD does not mean identical predictions or zero generalization uncertainty. This is an E1-style offline adaptation, not exact original E1; original root selection/testbed differs and 12 has 9 trials/class rather than 10.

Window sweep: independently trained MEF at 5/20/50%, reused formal Full/10%, seed 3402 only. Same training curves, frozen classifier, policy settings. Preloaded curves and one timing per ratio.
| Window | 12 Accuracy (%) | 12 kernel s | 15 Accuracy (%) | 15 kernel s |
|---|---:|---:|---:|---:|
| 5% | 57.23 | 63.60 | 81.21 | 22.99 |
| 10% | 64.29 | 67.08 | 81.83 | 23.98 |
| 20% | 62.67 | 74.88 | 82.04 | 26.37 |
| 50% | 63.28 | 92.25 | 78.83 | 31.76 |
| Full | 63.86 | 98.50 | 75.08 | 32.81 |
5% loses substantial 12CCs accuracy; 20% adds 0.21 pp on 15CCs but ~10% kernel time relative to .1. Retain pre-frozen .1, not a claim of universal optimality. At .1, 99.58%/99.29% off-diagonal class distances change; median relative change 55.31%/87.60%; CBand is a modified distance, not a numerically equivalent acceleration. The large relative differences may reflect small denominators; improved classification does not establish that distances themselves are better. .05/.2/.5 are exploratory test-set results, not a hyperparameter search to select another winner.

## Concrete archived paired cases (seed 3402, index 0)
Source: formal-v1/{12,15}ccs/runs/{full/baseline,cband/mef}/seed-3402/test/test-0.csv. Class IDs from train DTW manifest; profile IDs local to dataset, 1-based.
- 12CCs root 1 slot 8, true vegas (2), first prediction veno (6). Full baseline final veno, actions 1 4 18, true class eliminated. Joint final vegas, actions 1 26, no elimination.
- 15CCs root 1 slot 4, true highspeed (5), first prediction highspeed (5). Full baseline final veno (6), actions 1 9 13 15 3, true class eliminated. Joint final highspeed, actions 1 15 13 2 3, no elimination.
- 12CCs root 2 slot 6, true reno (7), first prediction highspeed (5); Full baseline correct (2 4), joint predicts illinois (9) (2 26). Neither hard-eliminated true class. Illustrates changed path and remaining errors, not proof of causal mechanism.
- 15CCs root 11 slot 3, true cubic (11), first prediction cubic. Full baseline correct (11 16), joint predicts illinois (9) (11 15). Neither hard-eliminated true class.
These are paired prediction/action records; do not infer unobserved per-step probability values or attribute individual improvement solely to one module when both change.

## Writing boundaries
Original CClinguist: Li et al., ACM SIGCOMM 2025, DOI 10.1145/3718958.3750485. Distinguish corrected local baseline from original paper. Do not claim novel DTW algorithm, new congestion-control algorithm, exact E1 reproduction, demonstrated open-set identification, online runtime improvement or statistically significant superiority. Report 3-seed variation, verified historical reuse limits, fixed classifier possible overlap with validation, rank-matched offline traces and single-seed windows.
