# Seed-3 challenge-order trace audit: primary-agent reconciliation

The sealed run `opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1`
returned 21 of 30 tasks and 9 of 43 official-equivalent top-2 correct test
outputs in its own startup-inclusive one-hour budget. This is an exposed
public-evaluation development panel, not an independent confirmation or a
Kaggle score. The [A](opencode_challenge_seed3_trace_a_20260914.md) and
[B](opencode_challenge_seed3_trace_b_20260914.md) reports assign disjoint sets
of 15 task IDs. They inspect the scratch event streams, persisted OpenCode
SQLite rows, and forwarded HTTP captures. Their machine-readable receipts
enumerate individual files, requests, hashes, partial bodies, and missing
tails. The sealed SQLite archive was checksum-verified again after the audit:
90 of 90 files still equal its original manifest. The archive recovery is
documented [separately](opencode_sqlite_archive_recovery_20260914.md).

## A crucial verifier distinction

The reviewers found 18 direct model-facing `tests.py` calls across the 30
tasks; each returned a training failure, and several final source edits were
not directly retested by the model. That finding is real, but it does **not**
mean the final outputs were accepted without training verification. In
`execute_task_solver` in `scripts/eval_opencode_precommit_reconcile_arc2.py`,
the host restores the protected fixture, executes `tests.py` on the final
`solver.py`, and only then executes the transform on the task's query inputs.
The evaluator records that result as `training_ok_final` and additionally
requires non-stub source for `training_verified`. The live dashboard's
"Training check" reports this host result, not the last model-facing tool
call.

For the sealed run, all nine correct outputs came from final host-training-
passing records. Group B's `7b5033c1`, `a395ee82`, `d35bdbdc`, and
`f931b4a8` each contributed one correct output and passed the host check;
none had a successful direct model-facing `tests.py` result. A forced final
test *inside* the model session would add tool and inference time and has no
demonstrated safety benefit here. We should not bundle that change with a
loop guard or candidate checkpoint and call the resulting score a verifier
improvement. A distinct experiment could test whether earlier model-visible
feedback improves repair enough to offset its cost.

## Reconciled HTTP coverage and helper cost

The 924 archived HTTP request directories are fully accounted for: A joined
268 task-session requests, B joined 654, and the two missing from those joins
are sequences 141 and 196. Both use Python `urllib` without an
`x-session-id` header and have no tool schema. Their user-message SHA-256
hashes, respectively
`c9007f152ea4ff73e8615434faffb061981f9686b08c55dbf2f90ef1e56b67e6`
and
`87ba734ab530bf1fc26617b66d6c34d2198cd8d255ecfb33a243b6f9f6b60bd8`,
exactly match the two `cbebaa4b/rlm_calls.jsonl` helper prompts. Both helper
calls ended in `TimeoutError` after approximately 90 seconds, with no useful
content returned. The global count is therefore 922 session-attributed root
or child requests plus two matched standalone RLM helper requests. Four
result receipts are missing (895, 896, 908, 919); partial/missing response
tails remain audit gaps, not presumed failures or successes.

## Findings that survive the correction

- The reviewers found repeated identical bash observations and no-write
  trajectories. The root independently checked `71e489b6`: 66 exact command
  repeats under B's canonical-event scope, and the final file remained the
  starter stub. This is plausible avoidable work, but the already sealed
  call-specific recovery arm did not meet the score-time promotion gate, so a
  new loop intervention needs one isolated mechanism and a paired test.
- Final rewrites after failed model-facing tests are common. On `d35bdbdc`,
  the scratch events show two failed direct tests and a later edit without a
  direct retest. The host did test the final source, marked training passing,
  and the task yielded one correct output of three. The right next question
  is whether feedback timing improves *generalization* or throughput, not
  whether a host verifier exists.
- Two standalone helpers on `cbebaa4b` consumed approximately 180 seconds
  and returned no answer. Their cost belongs in the task and run clock. This
  is concrete evidence for bounded helper routing or timeout calibration,
  subject to a separate prospective comparison.
- The event, SQLite, and HTTP layers identify truncated/incomplete tails.
  Unknown model output after those cutoffs cannot justify a score or a
  proposed stop rule. Retain exact capture gaps in any future replay.

No new solver treatment is promoted from this audit alone. The next queued
interface comparison is tool visibility; the third admission-order pair must
seal before its three-seed score-time comparison. A later isolated helper
timeout or no-progress experiment should compare official top-2 correct
outputs per charged hour, including candidate losses and task admission.
