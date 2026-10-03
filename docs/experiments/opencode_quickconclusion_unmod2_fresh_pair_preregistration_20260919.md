# Quick-conclusion early-rescue fresh pair

Status: conditionally prepared; do not dispatch unless the scored-panel diagnostic passes its gate.

## Gate

Compare `opencode_rlm27_quickconclusion_unmod2_diagnostic_n30_c15_1200_seed31_20260919_v2` against its same-panel step-6 source. Advance only if step 2 produces more than 4/43 exact top-2 outputs, or produces 4/43 with more than 2.1667 official task-averaged points, under the same 1200-second fixed clock without a cleanup-rate regression.

## Fresh pair

- Select a deterministic 30-task/43-output panel from the 60 ARC-AGI-2 public-evaluation tasks unused by either previous quick-conclusion panel.
- Match the prior 18 one-test, 11 two-test and 1 three-test distribution.
- Run step-2 treatment and step-6 control on the exact same panel, with all other model, prompt, tool, concurrency, seed, rescue and 1200-second clock settings frozen.
- Start from placeholder predictions. Query outputs remain host-side and are not deployed.
- Report exact top-2 outputs/hour and official task-averaged top-2 points separately, including startup-through-cleanup time.

This pair is the prospective confirmation for the early-rescue policy. The prior scored-panel diagnostic is excluded from the fresh leaderboard.
