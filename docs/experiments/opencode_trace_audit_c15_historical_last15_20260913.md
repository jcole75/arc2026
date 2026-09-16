# Historical c15 OpenCode trace audit: last 15 challenge-order tasks

**Audit date:** 2026-09-13  
**Run:** `opencode_rlm27_ctx65k_n30_c15_disjoint_seed20260912_20260912`  
**Scope:** the last 15 task IDs in `bundle/PLAN.json`, in challenge order  
**Disjointness:** no first-half task trace was counted as behavioral coverage here  
**Labels:** no query labels, hidden answers, or deployed submission scores were used

## Executive finding

The last-half control is also dominated by the same six-step root-stage boundary, but its tail has a second failure mode: several tasks entered rescue or repair after the root stage and then remained active until the outer budget censor. Four tasks have retained training-verified records (`31f7f899`, `45a5af55`, `58f5dbd5`, and `7b5033c1`), while 11 last-half task IDs have no retained record and one (`6ffbe589`) has no scratch tree or matched HTTP session at all.

The worst open-ended behavior is concentrated in `446ef5d2` (73 rescue steps, nine repeated command signatures, and a denied auxiliary-script write) and `89565ca0` (53 rescue steps, no write, and no exact command repeat). The latter matters because an exact-repeat watchdog alone would not catch every expensive no-progress trace. A useful replacement is a combined progress contract: finite scheduler-aware rescue budget plus a content-aware checkpoint requiring a new candidate, verifier result, or materially new hypothesis. Context compaction should preserve a compact state ledger rather than repeatedly replaying the objective.

The last 15 therefore confirm the first-half diagnosis while adding evidence for prompt/compaction and tool-policy improvements. They do not establish a new score: the archive is budget-censored, has incomplete HTTP captures, and has only four retained last-half records.

## Run and challenge-order provenance

The run’s `BUDGET_RESULT.json` records `budget_censored` termination at 3,603.9798 seconds against a 3,600-second budget. The plan uses Qwen3.8-27B NVFP4 (`qwen38-nvfp4`), concurrency 15, 65,536 context, 32,768 output, RLM enabled, and a 30-task panel. The disjoint last-half task IDs are:

```
31f7f899  446ef5d2  da515329  45a5af55  7b5033c1
271d71e2  89565ca0  78332cb0  58f5dbd5  35ab12c3
4c3d4a41  c4d067a0  7b0280bc  f931b4a8  6ffbe589
```

The control configuration records `no_task_timeout=true`, no scheduler deadline, `max_unmodified_solver_steps=6`, `no_write_rescue_timeout=inf`, `no_write_rescue_max_steps=0`, and `no_write_rescue_disable_thinking=true`. The archived source is `bundle/scripts/eval_opencode_precommit_reconcile_arc2.py`; the machine-readable receipt records the plan, command, records, and event-manifest hashes.

## Scratch trace coverage and truncation

Fourteen of the 15 task IDs have archived scratch trees. `6ffbe589` has no scratch directory, no matching HTTP session, and no retained record, so it was not dispatched far enough to produce a model-facing trace. The 14 scratch trees contain 45 event-log files but only 31 unique contents: 14 `opencode.events.jsonl` files duplicate either a root, rescue, or repair log. The unique set is 14 root `solver` logs, 11 `no_write_rescue` logs, and six `first_candidate_thinking_repair` logs.

Twenty-three of the 31 unique logs are complete by the event invariant (`step_start` count equals `step_finish` count and the log does not end at a new step). Eight are incomplete: the repair logs for `da515329`, `45a5af55`, `271d71e2`, `78332cb0`, and `7b0280bc`; the rescue log for `89565ca0`; and the root logs for `c4d067a0` and `f931b4a8`. Their unfinished final steps are consistent with the global budget censor. Every archived last-half scratch tree lacks `solver_done.json`, including the four tasks whose retained records report training verification.

Across the 31 unique logs there are 944 events, 278 step starts, 270 step finishes, 289 tool calls, 10 write/edit calls, 29 `tests.py` calls, three tool errors, 1,906,675 event bytes, and 6,204,175 recorded completion tokens. These are trace telemetry, not independent provider billing totals.

## HTTP capture inventory

The archive has 1,307 request directories overall. Matching request JSON to the 14 last-half root session IDs assigns 297 HTTP turns to this half. Of those, 272 have complete response bodies and complete result receipts; 25 have `response.body.partial`; 19 have result JSON marked `complete=false`; and six have no result JSON. The six missing result sequences assigned to this half are `000987`, `001085`, `001177`, `001250`, `001306`, and `001307`.

Two additional requests, sequences `000845` and `000924`, are not attributable to any root session in either half. Both are helper-style requests with no tool list, both have partial responses and `complete=false` result receipts, and both terminate with `BrokenPipeError`. They are retained in the global capture inventory but are excluded from task totals. They should not be silently assigned to a task based on sequence proximity.

The capture stream is globally interleaved: last-half task `31f7f899` begins at sequence 155 while first-half tasks continue much later, and last-half tasks extend through sequences 1306/1307. Sequence order is therefore not task order. The 297 matched last-half turns plus the 1,008 matched first-half turns plus the two unattributed helper requests account for all 1,307 request directories.

| task | HTTP turns | first / last sequence | partial sequences | missing result |
|---|---:|---:|---|---|
| `31f7f899` | 10 | 155 / 451 | 434, 451 | — |
| `446ef5d2` | 81 | 159 / 1306 | 578, 1306 | 1306 |
| `da515329` | 20 | 227 / 1177 | 289, 295, 1177 | 1177 |
| `45a5af55` | 14 | 288 / 681 | 615, 624 | — |
| `7b5033c1` | 10 | 455 / 831 | — | — |
| `271d71e2` | 16 | 526 / 1096 | 740, 1096 | — |
| `89565ca0` | 60 | 559 / 1291 | 607, 1291 | — |
| `78332cb0` | 11 | 706 / 1085 | 1063, 1078, 1085 | 1085 |
| `58f5dbd5` | 23 | 733 / 1212 | 789, 1212 | — |
| `35ab12c3` | 24 | 835 / 1307 | 1172, 1307 | 1307 |
| `4c3d4a41` | 6 | 931 / 1303 | 1303 | — |
| `c4d067a0` | 6 | 975 / 987 | 987 | 987 |
| `7b0280bc` | 10 | 1098 / 1282 | 1276, 1282 | — |
| `f931b4a8` | 6 | 1214 / 1250 | 1250 | 1250 |
| `6ffbe589` | 0 | — | — | — |

The full archive has 1,243 complete response bodies, 64 partial response bodies, and eight missing result JSONs. The first-half audit accounts for 37 partials and two missing results; this last-half audit accounts for 25 partials and six missing results; the two remaining partials are the unattributed helper requests.

## Per-task trace behavior

`root`, `rescue`, and `repair` are model-step counts over unique event-log contents. `writes` is attempted write/edit calls; `ok writes` counts calls whose tool status was completed. `repeats` is repeated normalized tool-call signatures, not a semantic claim that all repeated reasoning was identical.

| task | root | rescue | repair | writes / ok | tests | errors | repeats | tokens | retained outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `31f7f899` | 6/6 | 2/2 | — | 1/1 | 1 | 0 | 0 | 197,525 | training verified |
| `446ef5d2` | 6/6 | 73/73 | — | 1/0 | 2 | 1 | 9 | 2,014,804 | no record |
| `da515329` | 6/6 | 1/1 | 11/10 | 1/1 | 4 | 0 | 2 | 426,080 | no record |
| `45a5af55` | 6/6 | 1/1 | 5/4 | 1/1 | 3 | 0 | 2 | 177,976 | training verified |
| `7b5033c1` | 6/6 | 3/3 | — | 1/1 | 2 | 0 | 4 | 153,741 | training verified |
| `271d71e2` | 6/6 | 1/1 | 8/7 | 1/1 | 3 | 2 | 0 | 327,360 | no record |
| `89565ca0` | 6/6 | 53/52 | — | 0/0 | 1 | 0 | 0 | 1,458,094 | no record |
| `78332cb0` | 6/6 | 1/1 | 2/1 | 1/1 | 3 | 0 | 3 | 141,911 | no record |
| `58f5dbd5` | 6/6 | 1/1 | 14/14 | 2/2 | 3 | 0 | 0 | 480,068 | training verified |
| `35ab12c3` | 6/6 | 16/16 | — | 0/0 | 1 | 0 | 0 | 448,732 | no record |
| `4c3d4a41` | 5/5 | — | — | 0/0 | 2 | 0 | 2 | 107,208 | no record |
| `c4d067a0` | 6/5 | — | — | 0/0 | 1 | 0 | 0 | 58,357 | no record |
| `7b0280bc` | 6/6 | 1/1 | 2/1 | 1/1 | 2 | 0 | 0 | 148,464 | no record |
| `f931b4a8` | 6/5 | — | — | 0/0 | 1 | 0 | 0 | 63,855 | no record |
| `6ffbe589` | — | — | — | — | — | — | — | — | no scratch/HTTP/record |

The two large rescue tails (`446ef5d2` and `89565ca0`) account for 126 of the 278 unique-log step starts and approximately 3.47M of 6.20M recorded completion tokens. `446ef5d2` attempted to write `/tmp/opencode/llm_q.py`; both the rescue and aliased `opencode` capture record a permission denial. It then continued to issue repeated REPL analyses. `89565ca0` had 53 rescue starts, no write, and no exact repeated tool signature, showing why a repeated-command-only guard is insufficient. `271d71e2` had two denied `/tmp/opencode/arc` bash calls during repair. These failures consumed steps without advancing the candidate.

The four retained records all report `no_write_rescue_training_ok_immediate=true`, `training_verified=true`, and `training_ok_final=true`. There are no retained last-half records for the remaining 11 task IDs, so their missing outcomes must be treated as coverage loss rather than failures or successes.

## Prompt and tool-surface audit

The first last-half request uses the same 9,876-character legacy OpenCode system prompt as the first half (SHA-256 `caca346f9bb0ceb2463a3192c52b3fc1da0f14b3bbdc2bcf4f7d303fd8982eb8`) and the same declared tools: `bash`, `edit`, `glob`, `grep`, `read`, `skill`, `task`, `todowrite`, and `write`. The model is also instructed to read all test inputs in the user prompt while not executing the solver on them; that is label-safe when honored, but it adds a large test-facing context that should be held constant in any ablation.

Actual last-half traces used `bash`, `read`, `write`, `edit`, and `glob`; no `skill`, `task`, `todowrite`, `grep`, or WebFetch calls appeared. The first root tool phase read both `solver.py` and `tests.py` on only one of the 14 dispatched tasks (`78332cb0`). In the other tasks the agent split discovery over later steps, reread files, or stopped before editing. The generic SWE rules about WebFetch, CLI brevity, generic lint/typecheck conventions, and generic Task/skill use therefore add prompt tokens without observed utility.

Compaction is a visible source of wasted work. `446ef5d2` repeatedly emitted the full objective and “Continue if you have next steps” synthetic continuation, then reissued similar REPL analyses. `89565ca0` likewise repeated the full objective several times while never writing. A compact per-task ledger should carry the current hypothesis, files already read, last verifier result, last write SHA, and next required action across compaction; the model should not restart discovery from the original prompt.

## Verifier, code, and stopping behavior

The archived harness source passes the root unchanged-file watchdog (`max_unmodified_steps` plus the initial `solver.py` SHA) into `run_opencode_agent`. The configured value is six. Twelve of the 14 dispatched last-half roots show exactly six completed steps with no write. `4c3d4a41` ends after five completed steps with a model stop; `c4d067a0` and `f931b4a8` have six starts but only five finishes, consistent with outer cancellation. `6ffbe589` has no stage at all.

If the solver remains a stub, the rescue branch calls `run_stage(name="no_write_rescue")` with `timeout_s=inf`, `max_agent_steps_override=0`, and `max_unmodified_solver_steps_override=0`. A non-passing candidate then enters repair with the same infinite timeout and zero step caps. The outer 3,600-second censor is consequently the effective bound for the 73-step and 53-step tails. The no-write prompt asks for a first edit and immediate `tests.py`, but the traces show that this instruction is not a sufficient control: `446ef5d2` spent many steps analyzing and attempted a forbidden auxiliary write; `89565ca0` spent many steps analyzing without a candidate.

## Falsifiable improvements

1. **Progress-aware root stage.** Keep the six-step configuration as a baseline, but compare it against a measured root budget and a content-aware watchdog. Require a first candidate or explicit structured hypothesis after a bounded number of discovery steps; record first-write latency and root-write rate. Do not promote a larger arbitrary ceiling unless it increases verified solves/hour.
2. **Finite worker-local rescue/repair budgets.** Replace `inf` rescue and repair under a finite outer budget with a scheduler-aware remaining-time allocation plus finalization reserve. When a task is censored, flush its receipt and immediately free the worker for another queued task.
3. **Combined no-progress gate.** Stop or demote after repeated normalized calls **or** after a bounded number of steps without a new write, verifier result, changed candidate SHA, or materially new hypothesis. This catches `89565ca0` while also catching `446ef5d2`’s nine repeated commands.
4. **Compaction ledger.** Carry a short structured state across context compaction and forbid restarting already completed workspace discovery. Measure repeated objective text, repeated reads, and prompt tokens as first-class efficiency metrics.
5. **Tool-policy alignment.** The rescue prompt says not to create auxiliary scripts, yet the model attempted `/tmp/opencode/llm_q.py`; repair attempted `/tmp/opencode/arc` and was denied. Use the workspace REPL directly, or provide one explicitly permitted workspace-local scratch path. On a denied write/bash call, return a targeted recovery hint and require the next action to be a candidate edit or training test.
6. **Prompt ablation.** Preserve the ARC-specific contract—training-only verifier, no test execution, executable `transform`, ambiguity handling, and artifact receipt—while removing unused generic SWE/WebFetch/Task/skill/style text. Compare prompt tokens, first-write latency, verifier pass rate, trace completeness, and solves/hour on the same task IDs and seeds.
7. **Durable task receipts.** Emit and flush a terminal per-task receipt with task ID, stage, candidate SHA, verifier outcome, stop reason, wall time, token counts, and `complete=false` on cancellation. This would distinguish `6ffbe589` never dispatched from a model failure and prevent the five incomplete last-half stage logs from being mistaken for completed attempts.

These are label-safe, falsifiable changes. They use no query labels, test outputs, or scored artifacts as solver feedback.

## Limitations

This is a budget-censored historical run with incomplete HTTP responses and missing task receipts. Event timestamps and completion-token fields are useful for comparing traces but do not establish billed-token totals. Repeated-call counts depend on normalized tool-call signatures and are intended to identify obvious loops, not judge semantic reasoning. No official first-15 or last-15 score is claimed.

