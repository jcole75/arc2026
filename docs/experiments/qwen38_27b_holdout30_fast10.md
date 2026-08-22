# Qwen3.8-27B ARC-2 holdout30 fast suite

This development suite contains ten whole tasks selected from the completed
GH200 `qwen38_27b_arc2_holdout30_nested_airv3` evaluation:

- Exact-query tasks: `16de56c4`, `53fb4810`, `dd6b8c4b`.
- Closest remaining tasks: `d35bdbdc`, `8f215267`, `abc82100`, `221dfab4`,
  `b6f77b65`, `247ef758`, `581f7754`.

The selection is recorded in
`/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_27b_arc2_holdout30_fast10/selection_manifest.json`.
It preserves the official challenge and solution files and contains 20 test
queries in total.

The completed results and matched comparison against the original 30-task run
are recorded in
[`qwen38_27b_results_register_20260819.md`](qwen38_27b_results_register_20260819.md).

## Forced verification retries

The evaluator accepts `--forced-verification-retries N` (default `0`). After a
tool result reports a failed base-pair verification, failed geometric check,
or Python execution error, each affected outer-view rollout receives up to `N`
mandatory repair turns. The repair prompt requires the model to fix the
candidate, rerun `verify_rule`, and call `run_python` again. These turns are
counted in the per-view `forced_verification_retries` field and in the run
summary. A wrong final answer without an observed verification/tool failure is
not automatically retried.

The current GH200 run uses:

```text
--forced-verification-retries 2
```

with the established `--max-tool-rounds 12`, `--max-tokens 24576`, and
`--reasoning-budget 16384` settings.

## Stateful-REPL follow-up

`scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py` now uses one isolated
persistent Python worker per task/outer-view rollout. It preserves candidate
functions and helper variables across `run_python` calls, returns exceptions
and tracebacks to the model, and parses `commit_candidate`'s machine-readable
top-2 outputs. The queued GH200 launcher is
`scripts/queue_qwen38_27b_arc2_holdout30_stateful_repl_gh200.sh`; it waits for
the current fast10 PID before starting the stateful comparison run.
