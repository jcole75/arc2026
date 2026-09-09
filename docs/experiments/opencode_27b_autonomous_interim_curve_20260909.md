# Autonomous 27B: interim score versus wall time

This audit uses the first 11 immutable host-scored prediction checkpoints of
`opencode_rlm_27b_autonomous_random15_20260908`. The run is still active; these
are banked points, not final results. Startup time is included throughout.

| Measurement boundary | Official top-2 points / 15 | Completed tasks |
| --- | ---: | ---: |
| Goal time: 1,050.266 seconds | 2.0 / 15 | 2 |
| Matched original completion time: 2,100.533 seconds | 3.5 / 15 | 4 |
| One hour | 5.0 / 15 | 7 |
| First checkpoint reaching 40%: 3,943.989 seconds | 6.0 / 15 | 8 |
| Latest audited checkpoint: 4,796.202 seconds | 7.0 / 15 | 10 |

The original matched run finished at 3.0/15 in 2,100.533 seconds. This
treatment has already banked slightly more score at that time boundary, but
it needs approximately 3.76 times the target wall time just to reach six
points. It has not demonstrated the required completion time, and five tasks
remain unfinished at this audit boundary.

Completed-task token accounting at checkpoint 11 is at least 8,276,222 total
tokens. It excludes unfinished trajectories and is not complete server-wide
compute accounting. Official top-1 equals top-2 at every audited checkpoint.

The next delivery ablation should measure both score at the fixed target
deadline and actual uncapped completion time. Faster first code is a mechanism
diagnostic; it cannot substitute for either the accuracy or runtime target.

Provenance: public ARC-AGI-2 uniform random15, 15 tasks / 23 queries, challenge
SHA256 `d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`.
This panel has prior evaluation history and six task IDs previously present in
training collections; this is not untouched confirmation evidence. Host scores
are not returned to generation, candidate selection or scheduling.

The exact checkpoint paths, hashes and values are preserved in
`/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_autonomous_random15_20260908/ROOT_CHECKPOINT_CURVE_AUDIT_20260909.json`.
