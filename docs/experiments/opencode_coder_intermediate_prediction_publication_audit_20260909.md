# OpenCode coder intermediate-publication audit — 2026-09-09

This is a read-only, label-safe audit of the recovered 27B coder and the
queued 9B/single-call coder arms. It reads launcher, fallback, queue, worker,
and host-observer metadata only. It does not read query labels or solutions,
inspect candidate grid values, score anything, or alter an active or queued
bundle.

## Conclusion

There are two different meanings of “publish before completion”:

* **Before the whole run finishes:** yes, the ordinary fallback already does
  this. `publish_progress()` atomically writes the merged `submission.json`
  and `records.json` after each completed whole-task future. The current
  recovered coder27 output has a checkpoint sequence of 14 and 19 record rows
  at the observed checkpoint. These are useful run-level partial checkpoints;
  they do not imply that the currently running task has produced an answer.
* **Before the current ARC task finishes its solver stage:** no for the frozen
  coder arms. `evaluate_code_only_task()` returns only after the solver stage,
  host-side execution, and finalization for that task. The fallback then
  checkpoints the returned task rows. There is no callback from an in-flight
  task to `publish_progress()`.

The separate early-source system can support the second behavior, but it is
not enabled in these runs and it is not a prediction publisher by itself.

## Frozen-run evidence

### Recovered coder27

The observed child command is in:

`/media/jcole75/8T/arc2026-runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909/coder27/output/DISPATCH.json`

Its command contains `--single-code-only`, `--prompt-only-test-inputs`, and
`--stop-on-training-pass`, but it contains none of:

* `--early-source-queue`
* `--early-source-prompt`
* `--early-source-run-id`
* `--early-source-provenance`
* `--autonomous-artifact-contract`
* `--early-runnable-hypothesis`

The stage was observed as running. Its output metadata has no early-source or
source-snapshot identity. Therefore this arm can expose ordinary completed
task checkpoints, but it cannot emit the in-process source snapshots required
by the early-answer worker. The wrapper itself waits for the child process and
only then writes `ARM_RECEIPT.json`; this does not remove the child’s partial
output, so an independent host observer can still consume the ordinary
checkpoints while the child is alive.

The frozen recovery plan is
`ec902e503ea1d4dafb782d9976448b84bdc86f6e059dcb7dfd1fbfe8ab17f1a7`.
The frozen coder-arm and fallback source hashes are respectively
`809c42b3b38b29fb3923f0da7c7b30b4c9f7a473fcfdaaac69ba1564b4d5c9a3` and
`3931914247a6dd7366d252e1fef9685be392d3c59692481f9a8e4abd5edfed95`.

### Recovered coder9

The recovery archive’s `coder9` stage directory is not present. The archive
observer records that stage as deferred because it has not been observed. It
has consequently published no ordinary or early candidate artifact. Its
frozen recovery bundle uses the same coder-arm source and the same fallback
source as coder27, so if admitted unchanged it has the same absence of early
source flags.

### Queued single-call teacher → coder arms

The queued run
`opencode_single_call_teacher_coders_random15_20260909` is still waiting for
its predecessor. Its live status has `teacher27` as the current stage, both
coder checkpoint counts are zero, and neither coder stage directory exists in
the local archive. There are no coder predictions to consume yet. Its frozen
plan is
`34ae2bdc2c7570227c4dd83a79a39116ee9689a1bb07f9f3b358e570ca41d410` and its
coder-arm/fallback source hashes match the recovery pair above. Thus, when
queued, the single-call coders have the same completion-only per-task
publication behavior unless a future bundle explicitly adds the early-source
path.

## Exact code path

`run_rlm_pseudocode_coder_arm.py` builds a fallback command without any early
source arguments, starts it, waits on `process.wait()`, and validates terminal
coverage only after exit. It preserves partial `submission.json` and
`records.json`, but does not publish an intermediate candidate stream itself.

`run_nvarc_opencode_fallback.py` calls `publish_progress()` once initially,
then once for each completed `_evaluate_job` future, and once at finalization.
The normal executor submits whole ARC tasks. A task future contains the full
`evaluate_code_only_task()` result, so the checkpoint boundary is a completed
task, not an intermediate solver mutation.

`eval_opencode_precommit_reconcile_arc2.py` has an optional
`prepare_task_snapshot_sink()`. It returns `None` unless
`--early-source-queue` is set. With the option enabled, `run_stage()` calls
`observe_source_snapshot()` whenever `solver.py` changes. The callback carries
only source bytes and label-safe lifecycle metadata; it never executes test
inputs and ignores the sink return value. The optional
`--early-source-prompt` addendum merely asks the agent to keep a runnable
hypothesis in `solver.py`; it does not itself execute or publish a prediction.

`opencode_early_snapshot_queue.py` is only a durable source-snapshot producer.
Its complete marker explicitly records that query execution, scoring, and
worker invocation are false. It cannot produce a candidate without a later
worker.

`opencode_early_answer_consumer.py` is the later worker orchestration layer.
It must be started separately, with a queue root and an isolated output root.
When configured with checkpoint arguments it invokes
`opencode_early_submission.publish_submission()` after worker completions.
`opencode_early_answer_worker.py` executes the immutable source against the
sanitized test-input projection and writes candidate/receipt/COMPLETE artifacts
without labels, solutions, scoring, or model feedback. The submission publisher
selects distinct top-two candidates from those worker artifacts and records
`scoring_performed: false` and `task_terminality: unknown`. It is not wired to
the fallback’s ordinary `records.json` checkpoint path.

## Minimal integration path

For the already frozen recovered coder27, the safe one-factor option is the
host-only sidecar being prepared by root:

1. Read-only poll each eligible task’s existing scratch `solver.py`; do not
   write to the remote task workspace and do not alter the coder command.
2. For each new non-stub source, create an immutable request through the
   existing `create_task_sink()` contract in a separate queue root. Bind the
   task fixture, challenge hash, plan hash, source hash, and run identity.
3. Consume requests with `run_queued_request()` in the existing isolated
   worker, and let `publish_submission()` select top-two candidates from
   worker COMPLETE markers.
4. Timestamp the sidecar’s actual host observation. Without an authoritative
   in-process lifecycle event, mark task terminality and the “before task
   terminal” relation unknown; never backdate it from a stale scratch mtime.
5. Keep this publication separate from the ordinary fallback checkpoint and
   never promote an early partial snapshot to a final score. The existing
   host observer can display ordinary task-completion checkpoints while the
   sidecar reports early-candidate counts separately.

For a future clean paired experiment, add the explicit opt-in flags to a new
bundle and start the independent consumer alongside the coder:

```
--autonomous-artifact-contract
--early-runnable-hypothesis
--early-source-queue <queue-root>
--early-source-prompt
--early-source-run-id <run-id>
--early-source-provenance <frozen-plan>
```

The control arm must keep all of these disabled. Queue, worker, and checkpoint
roots must be outside agent scratch and content-bound to the frozen panel and
plan. This future treatment changes publication/observation only; it must not
enable labels, query solutions, scoring feedback, direct test execution in the
agent workspace, or model-server changes.

## Source and artifact provenance

Working-tree source hashes used for the audit:

* `scripts/run_rlm_pseudocode_coder_arm.py` —
  `f7b36522ca44c1639559da08094a3dd062564254b74209104443ada8dbb20413`
* `scripts/run_nvarc_opencode_fallback.py` —
  `79dbbdb704731f9ed9c63f19faf225269bf1aa4720422ed7f3e4fca5d842263b`
* `scripts/eval_opencode_precommit_reconcile_arc2.py` —
  `a3c98bbeca3bd4f256dbdfab784e3ffaaa5d0507b7d2c60f5aabde911da3fcf9`
* `scripts/opencode_early_snapshot_queue.py` —
  `1b4769e1b33540c8a33b68d211995a6e6e10b30bcb7bfc303b6ae28bae63f0a3`
* `scripts/opencode_early_answer_consumer.py` —
  `15a8b67b215f5119d99614a1ce50ae92e89145947134bedd6c4085441a0fbfc4`
* `scripts/opencode_early_answer_worker.py` —
  `67bf5a3c0450b634ad803520520066e1b50f8e00992cb390c06c3ff266a0ec9d`
* `scripts/opencode_early_submission.py` —
  `4c8dcf1082206fabaf26db7d69e6f8185ed59699a9fd9318bff67d158a6f97c5`

The frozen bundle hashes and the observed child dispatch are retained in the
run roots above; no frozen file was changed by this audit.
