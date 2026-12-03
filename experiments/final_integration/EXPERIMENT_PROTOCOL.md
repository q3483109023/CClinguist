# Final integration protocol v1 (frozen before new test evaluation)

Base: experiment/mef-15ccs at c3efd87cecf919404b91b35cc447fbb1122457bf.
DTW kernel source: experiment/dtw-opt-v2, 5474b487c3b217badd7c91b77d122d75438a8ac3.
Do not overwrite historical branches or their results.

## Primary factorial experiment
- Datasets: 12CCs (43 train/32 test profiles; 3612 train observations; 3456 test observations, indices 0..8); 15CCs (16/16; 1680 train; 2400 test, indices 0..9).
- Frozen original classifiers: 12CCs models/best_model_accuracy.pth.tar; 15CCs models/checkpoint_9000.pth.tar. Verify checkpoint SHA256 against historical epoch-5 config and record it.
- DTW: training traces only; explicit class IDs; same seven duration-ranked pairs averaged, same normalization and symmetric2 step pattern. Test profile names map to training tables; no test traces or labels used in DTW.
- DTW factor: full vs Sakoe-Chiba band (ratio .10; radius max(ceil(.10*max(n,m)), abs(n-m),1)); both use dtw library with keep_internals=True. The matrix is used in policy input AND reward. Compare the same aggregation, not the old median1 DTW experiment.
- Decision factor: baseline, no_mask, fusion_mask, mef (history decay .5).
- Seed 3402,3403,3404. Independently train each PPO policy; 5 epochs, batch 36, PPO update 10, max 7 probes, confidence .7, unchanged reward/optimizer/architecture from MEF. Final epoch fixed; no test-based checkpoint selection.
- All initial profiles evaluated; first probe forced, subsequent greedy policy at test. No test label used for action/stop. No repeated profiles. Closed-set evaluation, not open-set discovery.
- Primary: Accuracy, Macro-F1, mean probes; secondary: first-probe and fixed first-low-confidence subset accuracy, per-class, wrong elimination, per-seed paired differences and matrix wall/kernel times. Report mean and sample SD; no claim of significance from three seeds.
- Original paper protocol (root profiles and voting) is separate; historical label-selected Top-3/voting diagnostics are NOT deployment metrics.
- Fixed primary configuration is not tuned on test. Any alpha/threshold/window search must use training-derived validation or a new independent validation set, then freeze before additional evaluation; do not replace the primary table post hoc.

## Reuse gate
Historical full runs are candidates, not automatically certified. Compare regenerated full matrices (exact file hashes), archived epoch-5 checkpoint hashes and embedded settings/classifier hash; evaluate with current frozen observations and require exact historical test CSV records for each run. If gate fails, keep the run separate and retrain on the unified protocol. Record reason. Historical data content hashes were not necessarily recorded, so retrospective equivalence of training inputs cannot be proven solely from summary metrics. The new runner records current data signatures; for strict prospective comparison use all 48 newly trained policies. Never combine historical median1 DTW outcomes with mean7 factorial cells.

## Boundaries
CPU kernel timings are not online latency. No Mask is a strong alternative, not inferior by assumption. 15CCs is a closed-set extension. Original CClinguist vs corrected baseline comparison requires separately aligned protocol. Fixed-path replay measures evidence updates on identical observed sequences, not the effect of a policy changing its future actions.
