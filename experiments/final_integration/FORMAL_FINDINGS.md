# Formal factorial results and supplementary evaluation decision

Evidence: archives/formal-v1/{12,15}ccs/analysis/{main_results,all_seed_metrics,paired_errors,interaction_effects,per_class}.csv and artifact_manifest.csv. Both manifests list 24 formal COMPLETE markers, all 12 Full runs per dataset marked reused and all 12 CBand runs newly trained. No REPLAY_MISMATCH.csv was present. This review reads committed results, not a fresh GPU rerun.

## Main results
Mean +/- sample SD of three paired seeds (3402/3403/3404). Accuracy and Macro-F1 in percent.
| DTW | Decision | 12 Accuracy | 12 Macro-F1 | 15 Accuracy | 15 Macro-F1 |
|---|---|---:|---:|---:|---:|
| Full | Baseline | 60.00 +/- 4.45 | 59.53 +/- 5.05 | 74.79 +/- 2.20 | 73.82 +/- 2.66 |
| Full | No Mask | 62.36 +/- 0.49 | 61.91 +/- 0.54 | 77.32 +/- 0.80 | 76.64 +/- 0.79 |
| Full | Fusion Mask | 62.02 +/- 0.99 | 61.86 +/- 1.06 | 75.50 +/- 4.27 | 74.75 +/- 4.43 |
| Full | MEF | 63.38 +/- 0.42 | 63.08 +/- 0.48 | 75.86 +/- 2.95 | 74.61 +/- 3.56 |
| CBand | Baseline | 62.35 +/- 0.30 | 62.18 +/- 0.38 | 80.36 +/- 0.32 | 79.90 +/- 0.36 |
| CBand | No Mask | 63.59 +/- 0.35 | 63.13 +/- 0.36 | 77.54 +/- 2.31 | 76.18 +/- 2.88 |
| CBand | Fusion Mask | 62.51 +/- 0.26 | 62.37 +/- 0.27 | 80.31 +/- 0.40 | 79.85 +/- 0.49 |
| CBand | MEF | 64.42 +/- 0.24 | 64.18 +/- 0.27 | 81.65 +/- 0.17 | 81.11 +/- 0.24 |

CBand+MEF vs corrected Full baseline:
- 12CCs +4.4174 pp accuracy, +4.6455 pp Macro-F1, +23.6326 pp first-low-confidence subset accuracy (646 per seed), 1.31983 -> 1.19647 probes (-9.35%); zero hard true-class elimination by design (baseline 3.55%).
- 15CCs +6.8611 pp accuracy, +7.2929 pp Macro-F1, +14.5852 pp first-low-confidence subset accuracy (1129 per seed), 1.7550 -> 1.75444 probes (essentially unchanged); zero hard elimination (baseline 5.57%).
- Seed-wise gains: 12 +1.2731/+9.8090/+2.1701 pp; 15 +8.6667/+7.5833/+4.3333 pp. 12 mean is influenced by weak Full baseline seed 3403. CBand+MEF also beats CBand baseline every seed on both datasets (+1.6493/+2.3438/+2.2280 and +1.8333/+0.9167/+1.1250 pp).
- Paired error transitions: 12 corrected 601, introduced 143, net +458; 15 corrected 752, introduced 258, net +494. Counts are repeated evaluations of the same test observations across seeds, not independent samples.
- CBand reduces mean7 DTW kernel time 26.51%/26.57%, complete construction wall time 5.19%/6.24%; not online latency.

## Factorial interpretation
CBand alone: +2.34/+5.57 pp. MEF with Full: +3.38/+1.07 pp. MEF with CBand: +2.07/+1.29 pp. CBand with MEF: +1.04/+5.79 pp. The difference-in-differences (H-E)-(D-A) is -1.30/+0.22 pp, not consistently positive synergy; 12 negative mean strongly influenced by seed 3403 (-5.84 pp). Do not sum gains or claim universally synergistic effects.
No Mask alone with CBand improves 12 (+1.24 pp) but hurts 15 (-2.82 pp). MEF vs No Mask with CBand +0.83/+4.11 pp; both improve every paired seed. Removing pruning alone is not universally sufficient; fusion effect depends on DTW/policy context.
DTW matrices enter both policy representation and reward. Retrained PPO can select different profiles; changed distances are not proven to be intrinsically more discriminative. Further matrix/path analysis is diagnostic rather than causal proof.

## Class-level and limitations
Largest 12 recall gains: yeah +14.81 pp, vegas +11.34; htcp -5.67 pp. 15 gains: htcp +39.38, highspeed +22.08, pccLoss +16.04; losses: veno -9.79, cubic -3.13. Keep negative outcomes.
Three seeds do not establish statistical significance. Full baselines are verified historical checkpoint replays, not prospective retraining; historical training data content hashes unavailable. Test paths are all-root offline single-path evaluation, not original paper's top-three-root voting, and 15CCs is closed-set, not unknown discovery. Do not compare these accuracy numbers directly to SIGCOMM paper 97.33% or 88.33%.
The final selected course-project configuration is CBand(10%)+MEF(alpha=.5), threshold=.7, mean7; selection based on completed controlled factorial results. This is not a new untouched test-set confirmation of the selected winner. No further adaptive module is justified by current evidence.

## Remaining evaluation
Use a separately documented, label-independent fixed-root three-tree offline vote, same roots across all methods, chosen on training-derived held-out probabilities only. This is an E1-style local adaptation, not an exact reproduction of the original testbed or 10-test protocol on 12CCs (9 available indices). Add exploratory window sensitivity at 5/20/50% with one seed, preserve .1 and Full as references; do not tune the frozen main method on test outcomes. Report matched training/evaluation conditions and no significance claim. Complete course report and short paper after supplement.
