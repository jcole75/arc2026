# Qwen-27B public30 grounded router probe preregistration

Run four temperature-0.8 executable-only code samples for every task on the frozen historical public30 panel. Show all official training pairs. Thinking is disabled, output is capped at 4,096 tokens, and 15 requests run concurrently (60 sequences). Verify each candidate on every training pair with the pinned sandbox and retain exact-pair passes, mean/min pixel accuracy, validity, runtime, token counts, and source diversity. Query outputs remain local and are opened only after generation completes.

This is retrospective routing development, excluded from the fresh-run leaderboard. Primary targets are (1) ever solved in the four historical OpenCode runs and (2) solved in at least two historical runs with median successful task time no greater than 1,200 seconds. Compare grounded features alone and with the frozen YES-vote fraction. Any combined rule must be frozen before task-disjoint prospective validation, retain at least 20 percent exploration, and charge screening time to the same clock.

The predeclared combined score is the equal-weight mean of within-panel percentile ranks for YES-vote fraction and the best candidate's mean training-pair pixel accuracy. Report it alongside each component; do not tune weights or choose a different composite after reading outcomes.

Do not promote from in-sample AUC alone. Evidence for promotion requires a materially positive association with repeated-fast solves, useful top-k lift, and a later task-disjoint prospective gain in correct outputs per charged hour without official-score regression.

## Execution receipt

The `v1` local launcher failed with a shell parse error immediately after the remote model server became ready; it issued no search requests and produced no candidate or routing result. The syntax-validated `v2` retry keeps this frozen protocol, panel, prompts, seed, sample count, verifier and decision rule unchanged.
