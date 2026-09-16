# Trace audit: stripped-repeat first 15 public-evaluation tasks

This audit covers the first 15 task IDs in the frozen `PLAN.json`, in order:

`a395ee82, 247ef758, 38007db0, cbebaa4b, d35bdbdc, c7f57c3e, 62593bfd, 269e22fb, 135a2760, 80a900e0, 8b7bacbf, 71e489b6, 136b0064, 7666fa5d, 53fb4810`.

The machine-readable receipt is [opencode_trace_audit_stripped_repeat_first15_20260914.coverage.json](/home/jcole75/arc2026/docs/experiments/opencode_trace_audit_stripped_repeat_first15_20260914.coverage.json). The immutable HTTP archive is `/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1_capture_archive`; the assigned remote trees were copied read-only to its `scratch_first15/` directory. No model, GPU, remote workload, frozen bundle, query gold label, or score file was used or changed.

## Coverage and run state

The run ended `budget_censored` at the external 3,600-second cutoff (`actual_elapsed_seconds=3603.962`), with no natural completion and no completed marker. This audit therefore describes execution behavior and training-verifier evidence only. It does not infer query quality.

The global capture archive contains 1,612 request directories, 1,601 result receipts, 1,542 complete responses, and 59 incomplete responses; the integrity receipt reports 11 missing result directories and no hash-integrity issues. The first-15 sessions account for 1,326 HTTP turns: 1,293 complete and 33 partial, with all 33 assigned partials retaining a result receipt. Every assigned request was mapped by session affinity; duplicate request hashes were counted once for payload accounting while retaining all sequence aliases.

The copied first-15 trees contain 473 regular files and 92,690,688 bytes. Their event inventory has 56 occurrence files, 42 unique event-file contents, and 14 exact aliases. Deduplicated event review covers 1,298 step starts, 1,292 step finishes, 1,348 tool uses, 250 text events, 26 writes, 10 edits, and 42 tool errors. The summed `step_finish.tokens.total` is 31,520,797, an accounting total rather than wall-clock time.

| task | HTTP range | turns | complete / partial | steps start / finish | tools | writes / edits | direct `tests.py` | HTTP tokens | step tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a395ee82 | 3–743 | 24 | 21 / 3 | 22 / 21 | 21 | 3 / 1 | 1 | 485,178 | 485,178 |
| 247ef758 | 12–522 | 16 | 14 / 2 | 14 / 14 | 15 | 2 / 0 | 1 | 375,858 | 375,858 |
| 38007db0 | 5–1489 | 308 | 306 / 2 | 306 / 306 | 303 | 2 / 0 | 1 | 7,576,175 | 7,576,175 |
| cbebaa4b | 13–865 | 50 | 47 / 3 | 47 / 47 | 46 | 1 / 4 | 2 | 1,090,537 | 1,090,537 |
| d35bdbdc | 1–1025 | 33 | 31 / 2 | 31 / 31 | 36 | 7 / 1 | 5 | 601,282 | 601,282 |
| c7f57c3e | 14–1276 | 26 | 23 / 3 | 23 / 23 | 23 | 2 / 0 | 1 | 591,508 | 591,508 |
| 62593bfd | 7–1567 | 32 | 31 / 1 | 32 / 31 | 34 | 1 / 0 | 1 | 600,683 | 600,683 |
| 269e22fb | 6–1582 | 249 | 248 / 1 | 249 / 248 | 243 | 0 / 0 | 0 | 6,321,256 | 6,321,256 |
| 135a2760 | 11–473 | 10 | 9 / 1 | 9 / 8 | 10 | 0 / 0 | 0 | 144,413 | 126,485 |
| 80a900e0 | 10–1608 | 433 | 431 / 2 | 431 / 431 | 479 | 0 / 0 | 0 | 11,101,021 | 11,101,021 |
| 8b7bacbf | 2–1556 | 38 | 36 / 2 | 37 / 36 | 35 | 0 / 0 | 1 | 780,681 | 780,681 |
| 71e489b6 | 15–1201 | 31 | 28 / 3 | 28 / 28 | 26 | 2 / 3 | 2 | 519,770 | 519,770 |
| 136b0064 | 8–790 | 30 | 27 / 3 | 27 / 27 | 29 | 3 / 1 | 2 | 473,053 | 473,053 |
| 7666fa5d | 9–1587 | 27 | 25 / 2 | 26 / 25 | 27 | 1 / 0 | 0 | 564,241 | 564,241 |
| 53fb4810 | 16–627 | 19 | 16 / 3 | 16 / 16 | 21 | 2 / 0 | 1 | 313,069 | 313,069 |

The assigned partial sequences are: `a395ee82` 116, 120, 743; `247ef758` 269, 522; `38007db0` 1451, 1489; `cbebaa4b` 143, 633, 865; `d35bdbdc` 370, 1025; `c7f57c3e` 266, 324, 1276; `62593bfd` 107; `269e22fb` 79; `135a2760` 219; `80a900e0` 149, 1608; `8b7bacbf` 77, 85; `71e489b6` 529, 554, 1201; `136b0064` 184, 247, 790; `7666fa5d` 102, 110; and `53fb4810` 81, 96, 627. These are observed response prefixes; they do not prove the missing SSE tail.

## Findings

### Three unbounded no-write rescue loops dominate cost

`269e22fb` has 234 no-write rescue bash calls, no write/edit event, and no direct verifier execution. The same full-input matching analysis repeats 39 times, the same bit-rule analysis 27 times, and closely related variants repeat 24, 22, and 16 times. Two RLM helper attempts also time out, so the model continues local analysis after receiving no usable helper content.

`38007db0` has 287 rescue bash calls followed by one solver write, but no rescue verifier execution in the agent trace. The dominant exact repetition is an out-of-range row probe with the same `IndexError` output (65 occurrences); two related probes recur 26 and 20 times. The late write was not agent-tested in rescue, but the host-side final evaluator later records `source_written=true`, `training_verified=true`, and `training_ok_final=true` for this task; it is therefore a trace-observability gap rather than evidence that the final candidate was unverified.

`80a900e0` has 470 rescue bash calls, no write/edit event, and no verifier execution. A comparison of input/output 3-cells repeats 155 times and a ray-coordinate comparison repeats 114 times. Its final solver remains the untouched stub. Together these three tasks account for 991 rescue bash calls and 24,998,452 event-token units in the task-local accounting; the exact per-task totals and hashes are in the coverage receipt. The counts are a cost opportunity, not a claim of saved wall-clock time.

The mechanism is directly falsifiable: the frozen plan sets `no_write_rescue_timeout=inf` and `no_write_rescue_max_steps=0`, so repeated diagnostic command/output pairs have no finite progress guard. The affected task identities moved across matched runs: the legacy-repeat audit found `cbebaa4b`, `269e22fb`, and `8b7bacbf`, while the c15-repeat audit found `cbebaa4b` and `d35bdbdc`; this repeat has `269e22fb`, `38007db0`, and `80a900e0`. That movement supports a harness failure mode rather than a task-specific claim. A general fix is a progress watchdog that fires after two identical command/output pairs or two diagnostic steps without a solver change, forces one candidate plus the unchanged training verifier, and then caps rescue attempts. Keep a late-verification exception: the watchdog should allow more analysis when a new solver write or an actual verifier result appears.

### Agent-issued tests and host final verification are separate

All 15 copied trees lack the agent artifact `solver_done.json`. That marker absence does not mean that host verification did not run. The evaluator implementation in `scripts/eval_opencode_precommit_reconcile_arc2.py` calls `execute_task_solver` after the agent stage; it runs the saved `solver.py` against the training verifier and then sets the final record fields from that host result and the final source. In the local terminal records, `a395ee82`, `247ef758`, `38007db0`, `c7f57c3e`, `d35bdbdc`, `71e489b6`, and `136b0064` have `source_written=true`, `training_verified=true`, and `training_ok_final=true`; these also have `no_write_rescue_training_ok_immediate=true`. `38007db0` is the direct example where the rescue trace has no verifier call, yet host final verification succeeds.

The raw agent evidence remains useful: only 19 deduplicated event rows invoke `python3 tests.py`, and `247ef758`, `a395ee82`, `cbebaa4b`, `d35bdbdc`, `71e489b6`, and `136b0064` show mismatch/error feedback before later edits. `38007db0`, `62593bfd`, `7666fa5d`, and `8b7bacbf` have late rescue writes with no corresponding rescue test. Those observations support a progress and traceability fix, but this audit does not establish that an atomic `solver_done.json` delivery gate is necessary for host correctness. A useful general fix is to record the host verification receipt beside the agent trace and to preserve candidate/version linkage across late writes; an atomic write-plus-receipt protocol remains an optional observability improvement.

The host evidence is incomplete because the run was budget-censored. `53fb4810` has an explicit final record with `training_ok_final=true` but `source_written=false` and `training_verified=false`; `cbebaa4b` has a fallback-worker timeout with null final verifier fields. Six assigned IDs (`62593bfd`, `269e22fb`, `135a2760`, `80a900e0`, `8b7bacbf`, and `7666fa5d`) have no final record in the local terminal records, so the archive cannot distinguish absent host execution from an unreturned/budget-censored record for those tasks. They are evidence gaps, not proof of failed host verification.

### Helper calls time out without usable content

Only `269e22fb` and `d35bdbdc` contain explicit `rlm_calls.jsonl` traces. Each makes two helper attempts; all four helper rows end with empty content and `TimeoutError: timed out` after about 90 seconds. The corresponding no-session HTTP captures are sequences 105 and 114 for `269e22fb`, and 245 and 307 for `d35bdbdc`; all are partial responses. The helper cost is about 180 seconds of timeout accounting with zero returned algorithm content. One timeout should be treated as a negative result for that helper family, followed by local candidate/test progress rather than an immediate same-family retry.

### Workspace discovery is worse than the paired short/legacy traces

In the first active model step for these 15 sessions, zero of 15 batches both `solver.py` and `tests.py` reads. Four sessions first emit a no-op “Continue if you have next steps” transition before doing work. Initial actions are often a training REPL dump or a verifier invocation, and the loop-heavy sessions do not reach a write. The earlier legacy-repeat audit recorded 7/15 first responses batching both routine reads; its short reference recorded 2/15. This stripped-repeat capture records 0/15, so the explicit short prompt alone did not produce reliable discovery batching.

The useful prompt change is concrete and testable: after the initial workspace listing, request independent reads of `solver.py`, `tests.py`, and the training metadata in the same response, while retaining the training-only/no-query-execution contract. Measure first-turn batching and verifier progress separately from any query result.

### Agent verifier behavior remains sparse; host finalization is distinct

Only 19 unique deduplicated event rows execute `python3 tests.py` across the assigned traces. The observed feedback is training-only: shape mismatches, cell mismatches, `IndexError`, `TypeError`, `KeyError`, and high-but-incomplete accuracies. `269e22fb`, `135a2760`, `80a900e0`, and `7666fa5d` have no direct agent verifier execution. Host final verification is a separate evaluator action: it is explicit for seven assigned tasks listed above, explicitly unsuccessful at the delivery-state level for `53fb4810`, unavailable after a worker timeout for `cbebaa4b`, and absent from the local record for six tasks. The lack of `solver_done.json` is consistent across every assigned task but is not a host-verification result.

## Accounting and limitations

The audit copied only the 15 named task trees and did not dispatch inference or alter the remote source. The JSON receipt records every regular scratch-file path, size, SHA-256, event-file alias, assigned HTTP sequence, request/response hash, partial-body size, finish reason, usage, tool event, write/edit path, verifier command, and error. The archive’s global 11 missing result directories are outside the assigned first-15 session set; all 33 assigned partials have result receipts. Query inputs were not scored, query gold labels were not read, and no claim is made about hidden or external quality.
