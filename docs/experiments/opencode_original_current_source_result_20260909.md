# Fresh original OpenCode: current-source public random15

The original-policy baseline completed on the GH200 with **6.0/15 official top-1 and top-2 points (40%) in 2,098.09 seconds (34.97 minutes)**, including model startup. All 15 tasks have complete query records; the generation exit code is zero and all arms are frozen. This is 10.30 official score points per startup-inclusive hour. It is a host-scored research-panel result, not a Kaggle leaderboard score.

The frozen random public-evaluation panel has 15 tasks and 23 queries, challenge SHA-256 `d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`. This panel has disclosed prior evaluation and training/collection exposure and is not the reserved confirmation panel. The run uses seed `20260910`, concurrency 15, digits, Qwen3.8-27B NVFP4, the current source snapshot, original stage/rescue policy, and no outer run deadline. Model-request reasoning/output allowances were preserved.

Reported completed-task tokens total **3,698,701**: 2,734,153 prompt tokens and 964,548 completion tokens, or about 246,580 per task. These counts are explicitly a lower bound pending final HTTP/helper accounting and must not be presented as exact total compute.

The first observed five-point checkpoint was about 21.04 minutes. Final completion added the sixth point. The early-hypothesis treatment on the same panel and seed reached six points at 1,514.65 seconds (25.24 minutes), approximately 72.2% of this original baseline's completion time. That is useful threshold evidence, but it misses the half-time target of **1,049.05 seconds (17.48 minutes)**. Its 100-minute externally stopped final result is not a natural completion-time comparison.

The root controller cleaned up its owned model, and the existing single-call teacher/coder queue advanced automatically. No frozen solver settings or predictions were changed to obtain this result.

Authoritative evidence:

- `eval_out/opencode_original_current_source_random15_20260909/live_score/LIVE_SCORE.json`: run terminal, all arms frozen, 15 completed tasks, 6.0 points, startup-inclusive clock.
- `eval_out/opencode_original_current_source_random15_20260909/live_score/checkpoints/original/`: immutable observed checkpoints, including gaps where two rapid completions occurred between observations.
- `/media/jcole75/8T/arc2026-runs/opencode_original_current_source_random15_20260909/`: archived generation artifacts and lifecycle receipts.
- `/media/jcole75/8T/arc2026-runs/opencode_original_current_source_random15_20260909_schedule_revision_terminal/bundle/`: immutable scheduling revision; PLAN SHA-256 `43bba86a0c170b86cfc39ff9175bcdf8492a6bd825bfa8bee875d78bf1d65e01`.
