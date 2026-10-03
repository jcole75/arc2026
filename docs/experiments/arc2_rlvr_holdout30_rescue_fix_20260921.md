# Fresh checkpoint evaluation after scheduler rescue fix

The aborted c3 comparison and the subsequent c15 run are excluded from checkpoint-quality comparisons. The latter produced missing predictions; this does not establish model collapse. Earlier training rollouts and dev8 results demonstrate executable candidate production.

Verified defect: `_bounded_worker_args` compared `configured_stage + configured_rescue` with a finite scheduler window. Infinite configured rescue therefore became zero. A six-step unchanged-source guard could terminate the initial stage without the intended rescue. Some tasks instead consumed their full 1,200-second budget; it was incorrect to assert every task was stopped by the six-step guard.

The fix preserves rescue within a finite shared task budget, clamped to the remaining scheduler time. The existing per-stage helper uses the time actually remaining when rescue begins, so this is not an extra 1,200 seconds after the solver stage. All 27 fallback-runner tests passed, including three focused budget checks, including infinite rescue plus finite scheduler; the deployed frozen-copy function also passed an isolated contract check.

Fresh sequential evaluations: checkpoints 12, 19, 34, 48, c15 each, holdout30 (30 tasks/50 queries), separate one-hour clocks, 1,200-second task caps. BF16 LoRA serving differs from historical NVFP4 serving; these are matched checkpoint evaluations, not directly interchangeable historical throughput results. Frozen bundle: `/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_holdout30_rescue_fixed_20260921/bundle`.

Queue unit: `arc-rlvr-holdout30-c15-fixed-20260921.service`. Run roots: `arc2_rlvr_harness_checkpoint_STEP_holdout30_c15_1h_fixed_20260921` under the NFS runs directory. Old predictions are not resumed.

A lightweight remote watcher checks every 30 seconds for the specific missing-rescue contract violation after early stub termination. It does not stop on low correctness or lack of training passes. An hourly agent follow-up inspects completion/failure and investigates actionable faults instead of merely reporting them.

## Interim result: checkpoint 12

Checkpoint 12 completed cleanly in 2,624 seconds of startup-through-cleanup wall time. It returned all 30 tasks / 50 queries and recorded 3,907,242 tokens (3,569,014 prompt; 338,228 completion). Eighteen tasks entered no-write rescue, eleven wrote non-stub solver sources, and none passed the training verifier. Consequently there were no eligible query predictions and the full-panel official top-1 and top-2 scores were both 0.0/30. This is a valid result for this frozen BF16/c15/1,200-second-task-cap evaluation, but it is not evidence that the checkpoint cannot produce executable programs in other configurations; prior training and dev8 evidence remains separate. Checkpoint 19 started normally and has already produced live rescue traces.

Checkpoint 19 completed cleanly in 2,544 seconds. It returned all 30 tasks / 50 queries and recorded 4,346,677 tokens (3,847,762 prompt; 498,915 completion). Twenty-one tasks entered rescue, thirteen wrote non-stub sources, and one task (`d35bdbdc`, three queries) passed final training verification and produced eligible predictions. Those predictions were wrong on the queries, so full-panel official top-1 and top-2 remained 0.0/30. Checkpoint 34 is running normally with the same rescue contract.

## Terminal comparison

All four processes exited cleanly and the queue reached its terminal marker. The remote contract watcher found no missing-rescue violation.

| Checkpoint | Wall seconds | Total tokens | Rescue tasks | Non-stub sources | Training-perfect tasks | Official top-1 | Official top-2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 2,624 | 3,907,242 | 18 | 11 | 0 | 0.0/30 | 0.0/30 |
| 19 | 2,544 | 4,346,677 | 21 | 13 | 1 | 0.0/30 | 0.0/30 |
| 34 | 2,559 | 3,390,029 | 12 | 12 | 0 | 0.0/30 | 0.0/30 |
| 48 | 2,553 | 3,669,735 | 13 | 7 | 0 | 0.0/30 | 0.0/30 |

The adapters therefore show no improvement on this BF16, c15, 1,200-second-task-cap holdout30 evaluation. Checkpoint 19 is the only arm that produced a training-perfect solver, and its three test outputs were wrong. These results do not reproduce the earlier checkpoint-12 dev8 gain. The changed panel, much higher per-arm concurrency, and BF16 LoRA serving make this a useful negative transfer/runtime result rather than a clean contradiction of that small-panel finding.
