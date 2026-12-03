# Preflight findings and formal experiment decision (2026-12-03)

Evidence: `archives/preflight-v1/{12,15}ccs/`, especially EXPORT.json,
PREPARED.json, dtw_timings.json, cache/COMPLETE.json,
policy_validation/alpha_threshold_results.csv, validation_fixed_path/alpha_by_round.csv,
and artifact_manifest.csv. Both archives list all eight smoke and six policy
validation COMPLETE markers. Server-side hashes are recorded in the export;
this review did not independently rerun GPU jobs.

## 1. Readiness and historical reuse

Both datasets: full train/test DTW matrix SHA256 matches historical MEF
matrices. 12CCs recomputed all ten probability tensors, 15CCs verified and
reused all eleven historical tensors. Each formal full run must still pass
the per-run checkpoint/config/archived prediction replay gate. If rejected,
retrain the run; retain the reason. Historical raw data content hashes are
not available, so this is retrospective equivalence evidence, not a proof
of identical training inputs. Record actual reuse and hardware/runtime.

## 2. Efficiency: mean7, matched computation counts

Three repeated measurements; median seconds:
| Dataset | Kernel full | Kernel cband | Reduction | Wall full | Wall cband | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| 12CCs | 91.8975 | 67.5325 | 26.51% | 366.8166 | 347.7822 | 5.19% |
| 15CCs | 32.8092 | 24.0913 | 26.57% | 145.5418 | 136.4546 | 6.24% |

Kernel speedup 1.361x/1.362x. Calls per repetition 19866/11760.
This is DTW matrix preprocessing, not online identification latency.
The two pipelines were run concurrently; wall time includes loading and
other overhead. Do not claim total-system speedup or equivalent accuracy
before formal evaluation.

## 3. Policy-level held-out validation (seed 3402, full DTW, threshold .7)

5 fit traces and 2 held-out traces per class/profile. The original frozen
classifier may have seen held-out traces; these are not independent
classifier test sets. Fit/validation counts: 2580/1032 and 1200/480.

| Alpha | 12CCs accuracy (%) | Macro-F1 (%) | Probes | 15CCs accuracy (%) | Macro-F1 (%) | Probes |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 98.26 | 98.26 | 1.2597 | 92.50 | 91.18 | 1.6646 |
| .1 | 98.35 | 98.36 | 1.2558 | 92.29 | 90.57 | 1.5271 |
| .25 | 98.35 | 98.36 | 1.2393 | 93.96 | 93.18 | 1.6333 |
| .5 | 98.35 | 98.36 | 1.2384 | 92.92 | 91.96 | 1.5375 |
| .75 | 98.35 | 98.36 | 1.2587 | 92.08 | 90.93 | 1.5583 |
| 1 | 98.35 | 98.36 | 1.2393 | 92.92 | 91.71 | 1.4958 |

At .7, all nonzero alpha settings on 12CCs improve by exactly one correct
prediction relative to No Mask; .5 has the fewest probes. 15CCs .25
improves 7/480 predictions over No Mask; .5 improves 2/480 and reduces
mean probes by 7.63%; alpha 1 has the same accuracy and fewer probes than
.5 but lower Macro-F1. Do not claim .5 is uniquely optimal.
Only one PPO seed; separately trained policies and reused trace slots across
roots limit statistical interpretation.

Fixed-path replay forces up to seven observations along common random paths,
not learned PPO/early-stopping evaluation. Round 7 accuracy for No Mask
vs MEF(.5): 87.69% vs 98.93% on 12CCs; 72.29% vs 88.96% on 15CCs.
This supports evidence accumulation under the diagnostic paths, but not
an unconditional improvement under the operational stopping policy.

At alpha .5, raising threshold .7 to .9 changes 12CCs accuracy 98.35->99.32%
and probes 1.2384->1.2888; 15CCs 92.92->93.96% and probes 1.5375->2.4208.
Fixed-policy threshold sweeps, not separately retrained policies.

## 4. Decision

Proceed with the frozen 2x2x2 primary factorial on both datasets,
seeds 3402/3403/3404, alpha=.5, confidence=.7, band=.1, mean7.
Retain No Mask as a strong alternative. No adaptive fusion added now:
the current validation does not establish a reliable adaptive rule.
Do not choose a new alpha based on final test results. Any follow-up
variant must be separately specified and reported as exploratory.
No changes to run.py, engines, kernels or preflight fingerprints.
Formal accuracy, interaction, and actual reuse are still pending.
Original paper evaluation protocol and band-width sensitivity remain
separate outstanding work.
