# OpenCode GRPO and distillation timeout addendum — 2026-09-08

This read-only audit follows the timeout-censoring index in [the v2 audit](opencode_timeout_censoring_audit_20260908.json) into the generation roots, outer AIRV journals, `records.json`, execution settings, plans, and result files. It does not inspect public query labels, launch or stop GPUs, or modify the active uncapped runs. The machine-readable arm-by-arm receipt, including hashes, is [opencode_grpo_timeout_addendum_20260908.json](opencode_grpo_timeout_addendum_20260908.json).

The main conclusion is that the recent low scores are heavily affected by limited verified coverage under short generation budgets. The missing records are not explained by the configured per-stage timeout in the surviving records. The repeated failure mode is a global process cutoff after a startup-inclusive budget, leaving the outer AIRV journal with many attempted views but `records.json` with only the task groups that reached a complete host-verified merge. A missing record does not prove that a successful candidate was discarded: the raw journal also contains ordinary training-verification failures, and this audit does not infer hidden successes.

## What the artifacts show

The six GH200 ARC-2 support-fold arms all requested 15 tasks and 15 queries with a 600-second startup-inclusive budget. Each retained `GENERATION_EXIT_CODE` 137 and froze around 628.7–629.3 seconds. Final task records were only 1–2 of 15:

| arm family | official-equivalent top 1 / top 2 | final records | AIRV attempts | configured stage / precommit | outer evidence |
| --- | ---: | ---: | ---: | --- | --- |
| base 27B | 2 / 2 (2/15) | 2/15 | 31 | 540s / 540s | exit 137; freeze 628.97s |
| rewrite | 2 / 2 (2/15) | 2/15 | 27 | 540s / 540s | exit 137; freeze 629.04s |
| eval-support GRPO 27B | 1 / 1 (1/15) | 1/15 | 24 | 540s / 540s | exit 137; freeze 628.69s |
| stage-aligned GRPO 27B | 1 / 1 (1/15) | 2/15 | 23 | 540s / 540s | exit 137; freeze 628.72s |
| matched base serving control | 1 / 1 (1/15) | 1/15 | 28 | 540s / 540s | exit 137; freeze 629.34s |
| stage-only adapter | 1 / 1 (1/15) | 1/15 | 22 | 540s / 540s | exit 137; freeze 628.92s |

None of those six records has a nested `timed_out` flag or worker timeout. The outer cutoff bounds how many verified records could be produced. The listed official-equivalent points are valid scores over the scheduled 15-task denominator, but they are fixed-budget results whose quality interpretation is confounded by the 1–2/15 verified-record coverage.

The 9B concise reasoning replicates requested 16 tasks under a 462-second startup-inclusive budget. They froze at 491.36 and 490.52 seconds with exit 137, after producing 2/16 and 1/16 records. The outer journals contain 157 and 440 attempts. In addition, the journals show one and two nested `bwrap ... tests.py` executions ending in `TimeoutExpired ... timed out after 120 seconds`. These are real inner worker timeouts, but they do not explain the dominant missing coverage by themselves.

The 9B GRPO validation run explicitly records a 462-second generation budget, a last 3-record checkpoint at 428.4 seconds, exit 137, and a 490.52-second freeze after TERM/KILL cleanup. Its reported 3/16 is consequently a censored lower bound. The 9B stratified step-5 and distilled arms and the 9B 8K/4K hard-mix arms have the same 462-second cap and freeze at 466.5–491.0 seconds with zero final records. Those roots lack an exit marker; the cutoff classification is therefore inferred, not asserted as an explicit process exit. The 8K hard-mix journal has one 120-second nested worker timeout; the 4K journal has none.

The 27B GRPO validation replicates requested 16 tasks with a 900-second startup-inclusive budget, stage timeout 900 seconds, and precommit timeout 300 seconds. They froze at 929.69 and 928.71 seconds with exit 137, leaving 11/16 and 9/16 final records. Each has one nested 120-second `tests.py` worker timeout. The 27B direct self-distillation checkpoints likewise used a 600-second cap, exited 137 at 628.4–629.0 seconds, and left 4/16 and 5/16 records. Their journals did not show a nested worker timeout.

## Interpretation

The outer AIRV attempt count is not a completed-task count. A run can generate dozens or hundreds of transformed views while still producing no durable task record. A points field computed over the planned denominator therefore combines observed solved outputs with absent outputs; it is useful as an operational lower bound, but it is not a clean model-quality estimate. Training-complete time is also separate from bounded generation time and should not be used to explain these results.

The strongest next fix is execution accounting: persist per-attempt status, emit a structured global-cutoff reason in every arm, and make the 120-second sandbox test timeout budget-aware or resumable. Matched controls and candidates should then be rerun on the same complete panel. Until that is done, the artifacts do not justify rejecting GRPO, distillation, or the 27B model on accuracy grounds; they establish a short-budget and limited-verified-coverage problem first.

The active uncapped 15/120 runs were preserved and were not launched, stopped, or modified by this audit.
