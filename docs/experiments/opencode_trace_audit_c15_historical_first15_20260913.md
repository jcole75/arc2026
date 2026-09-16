# Historical c15 OpenCode trace audit: first 15 challenge-order tasks

**Audit date:** 2026-09-13  
**Run:** `opencode_rlm27_ctx65k_n30_c15_disjoint_seed20260912_20260912`  
**Scope:** the first 15 task IDs in the run plan, in challenge order  
**Labels:** no query labels, hidden answers, or deployed submission scores were used

## Executive finding

This control run is dominated by a harness boundary rather than by a clean measurement of the Qwen3.8-27B RLM policy. Every one of the 15 root solver stages stopped after exactly six unchanged-file steps. The run then handed the untouched tasks to a rescue stage whose configured step cap was zero (interpreted as unbounded) and whose timeout was infinite. That rescue/repair path consumed most of the useful wall-clock budget on repeated or open-ended tool work for several tasks, especially `c7f57c3e` and `7666fa5d`.

The falsifiable first experiment is therefore a matched control with the same model, panel, prompts, context, and concurrency, while replacing the unconditional six-step gate with a measured progress watchdog and a finite worker-local budget. It should report root-write rate, rescue incidence, training-pass rate, official-equivalent score when labels are available host-side, and solves/hour. The audit does **not** establish that a larger arbitrary step ceiling is better; it establishes that the present run cannot distinguish a six-step prompt/harness failure from a model failure.

## Run and source provenance

The run’s `BUDGET_RESULT.json` records a `budget_censored` termination at 3,603.9798 seconds against a 3,600-second budget. The plan sets Qwen3.8-27B NVFP4 (`qwen38-nvfp4`), concurrency 15, 65,536 context, 32,768 output, RLM enabled, and a 30-task panel. The first 15 task IDs are:

```
a395ee82  247ef758  38007db0  cbebaa4b  d35bdbdc
c7f57c3e  62593bfd  269e22fb  135a2760  80a900e0
8b7bacbf  71e489b6  136b0064  7666fa5d  53fb4810
```

The frozen control configuration also records `no_task_timeout=true`, no scheduler deadline, `max_unmodified_solver_steps=6`, `no_write_rescue_timeout=inf`, `no_write_rescue_max_steps=0`, and `no_write_rescue_disable_thinking=true`. The relevant source is the archived copy of `bundle/scripts/eval_opencode_precommit_reconcile_arc2.py`; the receipt records hashes for the plan, command, records, and trace manifest.

## Trace coverage and integrity

The copied first-15 scratch trees contain all 15 task directories. They contain 57 event-log files but only 42 unique contents: the 15 `opencode.events.jsonl` files are duplicate aliases of a stage log, so they are counted once for behavioral totals. The unique set is 15 root `solver` logs, 15 `no_write_rescue` logs, and 12 `first_candidate_thinking_repair` logs. Aggregate counts over those 42 unique logs are 3,218 events, 974 starts, 970 finishes, 1,017 tool calls, 33 writes/edits, 17 `tests.py` calls, and seven tool errors. Recorded model completion-token telemetry totals 25,256,230 tokens; these are trace telemetry and should not be interpreted as unique billing tokens without the provider accounting record.

The HTTP capture contains 1,307 request directories with 1,307 request bodies/JSON files, 1,243 complete response bodies, 64 `response.body.partial` files, and 1,299 result JSON files. Of the result JSON files, 1,243 are marked complete and 56 are marked incomplete; eight request directories have no result JSON (`000987`, `001085`, `001148`, `001177`, `001250`, `001292`, `001306`, `001307`). The last partial request for first-15 tasks includes `135a2760` at sequence 001292 and `8b7bacbf` at 001148; the remaining final partials are consistent with concurrent requests still in flight at the outer budget censor. A partial HTTP response is not treated as a model completion.

The first-15 request mapping was recovered by matching each capture request to the task session ID in the request JSON. It is interleaved because concurrency is 15; `first` and `last` are capture sequence bounds, not a contiguous task interval.

| task | HTTP turns | session first/last | partial response sequences | missing result |
|---|---:|---:|---|---|
| `a395ee82` | 29 | 12 / 157 | 65, 157 | — |
| `247ef758` | 29 | 5 / 1097 | 127, 117, 1097 | — |
| `38007db0` | 19 | 4 / 154 | 90, 154 | — |
| `cbebaa4b` | 22 | 13 / 635 | 118, 635 | — |
| `d35bdbdc` | 21 | 9 / 558 | 149, 145, 558 | — |
| `c7f57c3e` | 447 | 14 / 1304 | 170, 1304 | — |
| `62593bfd` | 15 | 10 / 287 | 96, 99, 287 | — |
| `269e22fb` | 41 | 7 / 1289 | 103, 106, 1289 | — |
| `135a2760` | 21 | 8 / 1292 | 688, 697, 1292 | 001292 |
| `80a900e0` | 13 | 2 / 305 | 191, 216 | — |
| `8b7bacbf` | 37 | 15 / 1148 | 108, 113, 1148 | 001148 |
| `71e489b6` | 23 | 11 / 971 | 303, 317, 971 | — |
| `136b0064` | 22 | 6 / 928 | 214, 928 | — |
| `7666fa5d` | 257 | 3 / 1305 | 194 | — |
| `53fb4810` | 12 | 1 / 226 | 79, 83, 226 | — |

The first-15 rows account for 1,008 of the 1,307 captured HTTP turns; the other 299 turns belong to the later 15 tasks in the 30-task panel. This separation prevents the later tasks’ partials from being misattributed to the first-15 audit.

The first request exposes the legacy system prompt (9,876 characters; SHA-256 `caca346f9bb0ceb2463a3192c52b3fc1da0f14b3bbdc2bcf4f7d303fd8982eb8`) and the generic OpenCode tool surface (`bash`, `edit`, `glob`, `grep`, `read`, `skill`, `task`, `todowrite`, `write`). Actual first-15 traces used only `bash`, `read`, `write`, `edit`, `glob`, and one invalid tool-call path; no `skill`, `task`, `todowrite`, `grep`, or WebFetch calls were observed. This makes the unused generic SWE/tool policy a measurable prompt-ablation candidate.

## Per-task behavioral audit

`root` is `step_start/step_finish` count in the root `solver.events.jsonl`. `rescue` and `repair` are model-step counts in the unique stage traces. `writes` includes write/edit calls. `repeats` is the number of exact repeated tool-call signatures after normalization used by the audit, not a claim that every repeated call had identical model text.

| task | root | rescue | repair | writes | tests | repeats / notable behavior |
|---|---:|---:|---:|---:|---:|---|
| `a395ee82` | 6/6 | 21 | — | 1 | 0 | 19 bash; late rescue write |
| `247ef758` | 6/6 | 1 | 19 | 3 | 2 | 2 repeated `tests.py` calls; repair eventually wrote/edited |
| `38007db0` | 6/6 | 1 | 10 | 2 | 1 | short rescue then repair |
| `cbebaa4b` | 6/6 | 1 | 13 | 6 | 0 | 3 tool errors from sandbox permission/policy denials |
| `d35bdbdc` | 6/6 | 1 | 11 | 3 | 3 | 2 repeated commands |
| `c7f57c3e` | 6/6 | 439 | — | 0 | 0 | 392 repeated commands; 221 identical Python heredoc calls; 12.18M tokens |
| `62593bfd` | 6/6 | 1 | 5 | 1 | 1 | short repair |
| `269e22fb` | 6/6 | 1 | 32 | 0 | 0 | 31 repair finishes; no candidate reached |
| `135a2760` | 6/6 | 2 | 11 | 2 | 2 | one repeated command; training tests 60/65 then 64/65 |
| `80a900e0` | 6/6 | 1 | 4 | 1 | 1 | short repair |
| `8b7bacbf` | 6/6 | 1 | 28 | 2 | 3 | invalid tool JSON; 3 test calls; 1 repeated command |
| `71e489b6` | 6/6 | 2 | 12 | 2 | 1 | short rescue then repair |
| `136b0064` | 6/6 | 3 | 11 | 1 | 0 | root `glob` error; 1,698.5 seconds of repair telemetry |
| `7666fa5d` | 6/6 | 250 | — | 0 | 1 | 220 repeated commands; 95 matplotlib and 93 networkx inspections |
| `53fb4810` | 6/6 | 1 | 2 | 1 | 1 | final test 325/336; partial final HTTP capture |

Three tasks (`a395ee82`, `c7f57c3e`, `7666fa5d`) have no repair stage because the rescue trace did not capture a candidate requiring the repair transition. Five tasks (`c7f57c3e`, `269e22fb`, `135a2760`, `8b7bacbf`, `7666fa5d`) have no retained training record in `text/pilot/records.json`; this is an artifact/outcome-coverage gap, not a hidden-label failure claim. No `solver_done.json` was present in the archived first-15 scratch copies, so the scratch archive cannot independently prove terminal completion for any task.

The retained records contain 21 records for 10 of the 15 task IDs. There are two `cbebaa4b` error records and 19 training-verified records; the merge summary says 18 records were used and two rejected by protocol. This is enough to audit control flow, but not enough to report a trustworthy first-15 official score.

## Model-facing prompt and tool-call audit

The legacy system prompt is large and generic for this workload. It includes a generic SWE persona, WebFetch guidance, CLI tone/short-output rules, code/lint/typecheck conventions, a generic Task/skill policy, and then the ARC autonomous contract. Yet the actual traces never invoked the generic Task or skill tools. The prompt also tells the model to batch independent calls, but the root stage batched the key initial reads (`solver.py`, `tests.py`, and metadata) in the same response on only 5/15 tasks: `38007db0`, `d35bdbdc`, `269e22fb`, `80a900e0`, and `8b7bacbf`.

The ARC-specific contract is the valuable part to preserve: training-only verification, no test-label access, executable `transform(grid)`, ambiguity reporting, and writing the candidate to `solver.py`. The falsifiable prompt change is to strip unused generic SWE policy and replace it with a concise ARC-specific initial action recipe: inspect `solver.py`, `tests.py`, and the training metadata in one response; write the simplest general candidate; run the unchanged training verifier; then diagnose only the verifier output. Compare this against the unchanged legacy prompt on the same tasks and seeds, measuring prompt tokens, first-write latency, root-write rate, training-pass rate, and solves/hour.

## Harness control-flow audit

In the archived implementation, the root stage passes the unchanged-file watchdog to `run_opencode_agent` (`max_unmodified_steps` and the initial solver SHA). The loop exits once six calls have elapsed while `solver.py` remains unchanged. Every first-15 root log shows exactly that six-step outcome. This is a deterministic censoring event, not evidence that the model had finished reasoning.

The rescue branch is entered when the solver is still a stub. It calls `run_stage(name="no_write_rescue", ...)` with `timeout_s=no_write_rescue_timeout`, `max_agent_steps_override=no_write_rescue_max_steps`, and `max_unmodified_solver_steps_override=0`. In this run that means infinite timeout, zero/unbounded steps, and no unchanged-file watchdog. If rescue writes a non-passing candidate, the repair stage is also called with `timeout_s=float('inf')`, zero/unbounded steps, and zero unchanged-file watchdog. The outer 3,600-second censor is therefore doing the only reliable bounding for the worst rescue loops.

This explains both the very fast-looking six-step root traces and the very long tails: the run is not a uniformly bounded 15-way evaluation. The two pathological rescue traces account for 689 rescue steps (`c7f57c3e` 439; `7666fa5d` 250), 612 repeated command signatures, and about 18.95M of the 25.26M recorded completion tokens.

## Concrete next experiments

1. **Matched watchdog ablation.** Keep model, prompt, context, output limit, panel, seed, and concurrency fixed. Compare: (a) current six-step gate; (b) a larger measured root budget; (c) no fixed root ceiling but a content-aware watchdog. Report per-task first write, root/rescue/repair entry, training verification, wall time, completion tokens, and score when host-side labels are permitted. Do not promote (b) unless it improves solves/hour and does not merely move work into rescue.
2. **Finite worker-local budget.** Never use `inf` rescue/repair under a finite outer run. Give each task a scheduler-aware remaining budget and reserve a small finalization window. A task may continue only while it produces a new write, a new verifier result, or a materially new hypothesis; otherwise mark it censored and free the worker for a queued task.
3. **Repeat/no-progress watchdog.** After two identical normalized tool-call/result signatures, require a write-and-test checkpoint or stop the task with a structured `no_progress` reason. This directly targets `c7f57c3e` and `7666fa5d` while preserving late reasoning on tasks that are actually changing hypotheses. Run paired with and without the gate; measure pass rate and solves/hour.
4. **Prompt ablation.** Preserve the ARC contract and remove unused WebFetch, generic SWE style, generic Task/skill guidance, and unrelated lint/typecheck instructions. Retain one explicit initial batching instruction. Compare prompt tokens and behavioral metrics before using a score claim.
5. **Trace/result durability.** Emit a per-task terminal receipt before worker release (`task_id`, stage, candidate SHA, verifier result, stop reason, wall time, token counts). Flush/close HTTP capture and write a `complete=false` receipt on cancellation. This would prevent the five no-record task IDs and the eight missing result JSONs from being mistaken for model outcomes.

These changes are falsifiable and label-safe. They do not use query labels, test outputs, or prior hidden scores to steer a solver.

## Limitations

The archive is budget-censored and has partial HTTP responses. The event logs report provider/model telemetry but do not by themselves establish billed-token accounting or a clean official score. The task-level repeated-call counts depend on normalization of tool-call signatures; they are intended to find obvious loops, not to classify semantic reasoning quality. The report therefore diagnoses harness behavior and proposes controlled tests; it does not claim a new ARC score.
