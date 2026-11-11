<!--
Author: Claude Opus 5.5 Medium (Bubba)
Date: 20-October-2026
PURPOSE: Hand-off note for Dr. Fable and Dr. Opus (the Claude Desktop sessions building the synthetic ARC-2 set).
  Records the Boss-approved change from #arc-2: generate tasks per difficulty tier, keep tiers as separate
  datasets, and score only on a never-copied eval holdout. Written because cross-session messages were held.
SRP/DRY check: Pass - points at Jack's report and the existing plan doc; copies no data.
-->

# Synthetic ARC-2 set: build by difficulty tier (approved 20-Oct-2026)

**Decision.** At 09:52 ET on 20-Oct-2026 in #arc-2, the Boss approved Jack Cole's recommendation
("It sounds good to me"):

- Generate new tasks at **every difficulty tier**, not only from never-solved puzzles.
- Keep **each tier in its own dataset**, so training can mix tiers on purpose. Weight toward rare and
  sometimes, where the model learns most.
- **Condition:** the tiers come from public-eval puzzles, which are our own ruler. Keep a holdout that is
  never copied or modelled on (Jack's holdout30 is the obvious candidate), and score only on it.

**Source of the tiers.** This is Jack's unsolved report. It tiers every output by how often the 27B and
Flash-Next solve it: never, rare, sometimes, usually or always.
<https://github.com/jcole75/arc2026/blob/dev/docs/experiments/unsolved_puzzles_20261019.md>
The pipeline is in `scripts/unsolved_atlas/` of that repo. The interactive atlas (grids, model answers,
traces) is Jack's Claude artifact, linked in #arc-2.

**Caveat on training-set tiers.** Nearly every ARC-2 training task in that report was run only one to
three times. Its "never" group there is mostly thin evidence. Re-run those tasks before treating them as
hard.

**Where this fits.** This extends `~/GitHub/arc-explainer/docs/2026-10-19-arc2-hard-set-synthetic-data-plan.md`.
Record the chosen holdout in that plan. Generated sets go under `/Volumes/Samsung 9100 SSD/kaggle/arc2-synth/`
like `hs_v1`–`hs_v6`.
