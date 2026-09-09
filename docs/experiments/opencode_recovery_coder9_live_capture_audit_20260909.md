# Coder9: an intermediate prediction delivered an extra solve early

At the 2026-09-09 10:20 UTC observation, saved intermediate predictions scored
**3/15 official-equivalent top-1 and top-2**, while the normal completed-task
checkpoints still scored **2/15**. The additional task, `8f3a5a89`, had a correct
prediction saved **576.20 seconds after coder startup** and still had no normal
completed-task query result at the observation.

This demonstrates one early available solve in this run. It is not a final 9B
score, proof that the canonical solver eventually reused that prediction, or
proof of the overall runtime target. The full teacher charge remains about
66 minutes, and the banked score is only 20%.

## Timing evidence

All times below are host-observed durable prediction times. They are not
backdated to source-file modification times. The two original points were
already available from the canonical observer at Unix `1788948011.2371876`.
The sidecar published those two points slightly later, then added a third.

| Correct task, query 0 | First saved prediction, Unix seconds | Coder startup-inclusive seconds | Relationship to normal checkpoints |
|---|---:|---:|---|
| `58490d8a` | 1788948048.314610 | 323.36 | Already solved in the earlier canonical checkpoint |
| `981571dc` | 1788948055.813839 | 330.86 | Already solved in the earlier canonical checkpoint |
| `8f3a5a89` | 1788948301.151666 | 576.20 | Additional point; normal query result still pending |

The next canonical checkpoint after the extra prediction was observed at Unix
`1788948332.4899542` and still had two points. By the latest audited checkpoint,
the canonical observer had records for 12 tasks and 18 queries, but no completed
query for `8f3a5a89`. This comparison concerns available predictions, not an
inference about that task's process state.

Teacher cost is explicit: the sidecar's container-start-invocation basis charges
**3964.850054502487 seconds**. The canonical observer uses a slightly earlier
clock and charges **3964.9109160900116 seconds**. Adding the teacher to the third
saved solve gives approximately **4541 seconds (75.7 minutes)**. Neither basis
meets the matched total-runtime goal.

## Protocol and limitations

The capture process reads source uniformly across the fixed eligible cohort.
It executes and selects candidates using training checks only. A separate host
scorer reads query solutions after prediction publication; no score or answer
is sent to generation, candidate selection, or scheduling. The original
15-task denominator is retained, including the excluded task as zero.

The observed sidecar contained 26 immutable snapshots, 18 unique submission
hashes, and ten available queries out of 23. Its task terminality remains
unknown. Whole-submission equality is too strict for this timing comparison
because checkpoints differ in coverage and attempt slots. The useful comparison
is the specific task/query prediction and its independently scored receipt.

## Reproduction evidence

The extra solve first appeared in prediction snapshot
`8c6ed8f88d8b237bf46c2c291e5be9e516e8751ad2166586d4c6be238f66da1f`.
Its immutable host score receipt has SHA256
`2fd00f9ca57e062110afd2d5290dac535651a51e764187f9648cd7f30c0ad248`.

The [machine-readable audit](opencode_recovery_coder9_live_capture_audit_20260909.json)
contains the exact paths, checkpoint timestamps, score bindings, query comparison,
and input hashes. Prediction artifacts are under
`/media/jcole75/8T/arc2026-runs/opencode_recovery_live_candidate_capture_20260909/coder9/executions/driver_start_v3/`.
Canonical checkpoints are under
`/media/jcole75/8T/arc2026-runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909/host_observer/live_score/checkpoints/coder9/`.
