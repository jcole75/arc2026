# Quick-conclusion early-rescue diagnostic

## Question

Does reducing `max_unmodified_solver_steps` from 6 to 2 improve completed ARC-AGI-2 outputs per fixed wall-clock budget when paired with the promoted quick-conclusion system prompt?

## Frozen comparison

- Source/control: `opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1`
- Treatment: `opencode_rlm27_quickconclusion_unmod2_diagnostic_n30_c15_1200_seed31_20260919_v1`
- Same task-disjoint 30-task/43-output public-evaluation panel, task order, model, seed, concurrency 15, tools, rescue policy, and 1200-second startup-to-cutoff clock.
- Sole intended policy change: `max_unmodified_solver_steps: 6 -> 2`.
- Query labels remain host-side and are not deployed.

## Interpretation

This reuses a scored panel and is therefore a diagnostic, excluded from the fresh-run leaderboard. A favorable result can motivate a fresh paired replication; it cannot itself establish a generalization gain.

Primary diagnostic metrics are exact top-2 outputs per startup-to-cleanup hour and official task-averaged points. Also retain returned tasks, code-write and verifier timing, token usage, and all failure/cleanup evidence.
