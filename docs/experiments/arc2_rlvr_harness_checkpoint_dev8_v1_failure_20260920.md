# Checkpoint dev8 v1 setup failure

The first base/checkpoint-4/8/12 dev8 dispatch terminated after 147 seconds
without starting an ARC task. It is setup evidence only and must not be scored
or compared as a model result.

All four arms failed closed for the same two launcher-interface mismatches:

1. The frozen harness bundle contained an older capture proxy that did not
   accept `--include-usage`.
2. The runner rejects `--no-task-timeout` when `--deadline-seconds` is nonzero;
   the launcher specified both no timeout and a 3,600-second outer deadline.

The failed root remains immutable at
`/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r16_dev8_checkpoints_20260920`.
It contains no records, scores, requests, or token usage. Version 2 uses the
current usage-capture proxy and the preregistered bounded 1,200-second task
timeout under the 3,600-second outer deadline. The panel, seeds, models,
checkpoints, sampling policy, and scoring contract are unchanged.
