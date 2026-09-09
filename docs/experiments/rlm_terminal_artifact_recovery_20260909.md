# Terminal artifact recovery for uncapped code-only runs

Status: prepared for a future opt-in comparison; no run, GPU process, service,
or frozen bundle was changed.

The treatment addresses a narrow delivery failure: an OpenCode solver stage can
end normally while `solver.py` is still the seeded stub. The evaluator and
fallback CLIs now expose `--terminal-artifact-recovery`. The default is off and
the existing timed `no_write_rescue` and reserved-delivery paths are unchanged.

## Admission gate

The flag is accepted only when all of the following are true:

- `--single-code-only` and `--no-task-timeout` are present;
- the stage timeout is positive infinity;
- the scheduler deadline is the no-deadline sentinel (`0` or positive infinity),
  `stop_at_unix` is positive infinity, and there is no finite dispatch window or
  scheduler clamp;
- `--no-write-rescue-timeout` and `--code-delivery-reserve-seconds` are zero;
- scheduler values are valid numbers. `NaN` and negative infinity are rejected.

Before resuming, the initial solver stage must be native OpenCode with
`returncode == 0`, `timed_out == false`, no error, no stop reason, no artifact or
step-cap stop, and a recorded session ID. Explicit `protocol_breach == true` or
`protocol_clean == false` on the stage, model result, or audit also blocks the
recovery. A nonstub source skips it with the recorded reason
`solver_already_nonstub`; every other failed gate is recorded instead of being
treated as a normal terminal stage.

## Recovery behavior and accounting

When admitted, the evaluator appends exactly one
`terminal_artifact_recovery` stage, reusing the initial session ID. It passes
`timeout_s=inf`, `max_agent_steps_override=0`, and
`max_unmodified_solver_steps_override=0`. Its prompt requires the model to save
the best current general hypothesis, run the unchanged training-only verifier
`python3 tests.py` exactly once, report that result, and stop. It explicitly
prohibits query inputs, query answers, labels, scores, and clarification.

The original solver stage remains in `stages`; the recovery stage, event logs,
reasoning, usage, elapsed seconds, session reuse, recovered source SHA-256, and
immediate host training result are retained. The record fields are:

```text
terminal_artifact_recovery_ran
terminal_artifact_recovery_training_ok_immediate
terminal_artifact_recovery_source_sha256
terminal_artifact_recovery_session_reused
terminal_artifact_recovery_skip_reason
settings.terminal_artifact_recovery_*
```

“One verifier attempt” describes the model-requested `tests.py` invocation and
the one recovery stage. The existing runner may also perform its immutable
host-side snapshot validation when `stop_on_training_pass` is enabled; those
checks and all recovery segments remain in the stage usage/time records. No
recovery result is accepted as a correctness result merely because training
verification passes.

## Separation from native compaction continuation override

This treatment does not change OpenCode compaction. The separate
`scripts/arc_opencode_compaction_continue.py` treatment rewrites the exact
synthetic native `compaction_continue` user part before a subsequent provider
request. Its CPU proof and deployment limitation are recorded in
[`rlm_compaction_continue_override_20260909.md`](rlm_compaction_continue_override_20260909.md):
the research runner uses `--pure`, so an explicit isolated plugin opt-in is
needed for that intervention.

Terminal artifact recovery runs after a completed solver stage and only when a
stub remains. It neither disables native auto-compaction nor rewrites a native
continuation. The two features therefore must be recorded as separate factors;
this recovery note contains no claim about the compaction override.

## Future paired test plan

Use a fresh, hash-bound two-arm run with the same frozen training panel,
challenge bytes, model/provider, seed, prompt, context, output allowance,
sandbox, and concurrency. Both arms must be single-code, no-task-timeout runs
with no finite scheduler window and with timed no-write rescue and reserved
delivery disabled:

```text
control:   ... --single-code-only --no-task-timeout
treatment: ... --single-code-only --no-task-timeout --terminal-artifact-recovery
```

Keep the treatment as the only protocol factor. Record arm order, model startup
and generation clocks, every solver/recovery stage, all token fields, source
hashes, session IDs, and training-only verification. Host scoring, if the panel
is a public evaluation, occurs only after the terminal checkpoint and remains
outside model feedback or recovery routing. A missing, timed-out, crashed,
protocol-unclean, or scheduler-clamped initial stage must not receive the
treatment; it should produce an explicit skip reason.

## Limits

This is an implementation and test result, not a model-quality or speed result;
no future pair has been launched. The normal-end gate depends on trustworthy
stage metadata and the existing stub classifier. The prompt boundary is
instructional: a reused session may retain earlier context, so the usual
prompt-only/query-safety audit remains required. An unbounded recovery can incur
substantial cost and must be run only under an externally owned lifecycle. The
feature does not guarantee that a saved program is general, that training
verification succeeds, or that native OpenCode continuation behavior changes.

Focused validation at preparation time:

```text
PYTHONPATH=.:scripts pytest -q \
  src/tests/test_eval_opencode_precommit_reconcile_arc2.py \
  src/tests/test_run_nvarc_opencode_fallback.py
```

Result: 99 passed. `py_compile` and `git diff --check` also passed. The
workspace snapshots tested were:

```text
scripts/eval_opencode_precommit_reconcile_arc2.py  915b743cf3072a9382c513bb832c256d9cd86b9a389e4e3de6c0eb90c59b70b5
scripts/run_nvarc_opencode_fallback.py             9b8d1c84c7b293e2df421c57a41012cf4b68a7feb4f95d5d6528cc1fbd026d9c
```
