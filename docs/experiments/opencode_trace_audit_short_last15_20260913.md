# OpenCode short-prompt trace audit: last 15 public-eval tasks

This audit covers the frozen tail of `opencode_rlm27_prompt_short_n30_c16_20260913_v1`:

`31f7f899, 446ef5d2, da515329, 45a5af55, 7b5033c1, 271d71e2, 89565ca0, 78332cb0, 58f5dbd5, 35ab12c3, 4c3d4a41, c4d067a0, 7b0280bc, f931b4a8, 6ffbe589`.

The machine-readable coverage receipt is [opencode_trace_audit_short_last15_20260913.coverage.json](/home/jcole75/arc2026/docs/experiments/opencode_trace_audit_short_last15_20260913.coverage.json). It contains per-file SHA-256, byte and line counts, duplicate links, request sequence association, partial-response hashes, root-step summaries, and the source inventory.

I audited the frozen bundle, the checkpoint records, the copied scratch trees, and the HTTP capture. Test-input matrices were used only as private signatures to associate a request with a task. I did not read or use gold query outputs for diagnosis, and I did not touch running or queued GPU work. Exact duplicate event payloads were parsed once and linked by SHA-256.

## Coverage and integrity

The archive contains 1,434 request bodies, 1,434 result records, 1,373 complete response bodies, and 61 `response.body.partial` files. All 61 partial files have the byte count and SHA-256 recorded in their `result.json`; they are valid prefixes whose tail is missing, rather than absent responses. Ten partial responses lasted more than 60 seconds and three more than 300 seconds across the whole run. In the assigned tail, ten requests are partial: 723, 549, 504, 571, 589, 650, 1184, 1211, 1280, and 1433. Requests 1184 and 1211 are the two assigned partials longer than 300 seconds (599.1 and 572.9 seconds). Their available prefixes were retained but no conclusion depends on an unseen tail.

The frozen local `records.json` is a checkpoint, not a complete tail result: it has 19 records, 18 records used, 68 empty submission slots, and its `last_completed_task_checkpoint` is `78332cb0`. It does not establish that later tasks were absent or complete. The scratch archive has 14 task trees. `6ffbe589` has no scratch directory in the available source and no matching HTTP request, so its trajectory is wholly missing.

| Task | HTTP association | Scratch stages | Unique event logs: events / tools / tokens | Root trace | Coverage state |
|---|---:|---|---:|---:|---|
| `31f7f899` | 5 root + 1 compaction | solver, no-write rescue | 679 / 216 / 5,394,751 | 6 steps, 6 finishes | Rescue completed, but only a solver write is present; no `solver_done.json`. |
| `446ef5d2` | 5 root + 1 compaction | solver, first-candidate repair, no-write rescue | 529 / 172 / 4,036,746 | 6 / 6 | Rescue completed after an error and an environment loop; no completion marker. |
| `da515329` | 7 root + 3 compaction | solver, first-candidate repair, no-write rescue, RLM, REPL | 205 / 52 / 1,251,926 | 6 / 6 | Two of four helper calls timed out; repair tail is unfinished; no completion marker. |
| `45a5af55` | 7 root | solver, REPL | 22 / 9 / 87,333 | 6 / 6 | Solver was written, but no executed training test or completion marker is recorded. |
| `7b5033c1` | 7 root | solver, REPL | 24 / 9 / 74,460 | 6 / 6 | Wrote and edited solver; the one executed training test failed; request 504 is partial. |
| `271d71e2` | 5 root + 1 compaction | solver, first-candidate repair, no-write rescue, REPL | 58 / 19 / 317,658 | 6 / 6 | Invalid tool event and failed training test; repair tail is unfinished. |
| `89565ca0` | 16 root + 1 compaction | solver, first-candidate repair, no-write rescue, REPL | 104 / 29 / 581,431 | 6 / 6 | Failed training test; repair tail and requests 571/589 are incomplete. |
| `78332cb0` | 3 root + 1 compaction | solver, first-candidate repair, no-write rescue | 61 / 19 / 268,019 | 6 / 6 | Root hit length then stopped; repair ran two failed tests; no completion marker. |
| `58f5dbd5` | 24 root + 1 compaction | solver, no-write rescue, REPL | 382 / 121 / 3,302,183 | 6 / 6 | 118-step rescue loop and no solver write; request 650 is partial. |
| `35ab12c3` | 4 root + 1 compaction | solver, no-write rescue | 41 / 14 / 184,113 | 6 / 6 | First response batched three reads, then root hit length; rescue probed environment/config and did not write. |
| `4c3d4a41` | 5 root | solver, REPL | 17 / 7 / 35,077 | 5 / 4 | Root event log ends at an unclosed step; request 1184 is a 599.1-second partial. |
| `c4d067a0` | 4 root | solver, REPL | 12 / 5 / 24,123 | 4 / 3 | Root event log ends at an unclosed step; request 1211 is a 572.9-second partial. |
| `7b0280bc` | 27 root + 1 compaction | solver, no-write rescue, REPL | 131 / 43 / 966,937 | 6 / 6 | Rescue repeated the same verification; no solver write; request 1280 is partial. |
| `f931b4a8` | 3 root | solver | 9 / 5 / 13,038 | 2 / 2 | Ends after workspace reads without a write; request 1433 is partial. |
| `6ffbe589` | none | none | — | — | Missing scratch and capture association; no diagnosis possible. |

The event totals above count unique `.events.jsonl` payloads by SHA-256. Across the 14 available tasks, that is 2,274 unique events, 720 tool uses, 16,537,795 recorded token units, and 3,119,095 bytes of canonical event JSONL. `opencode.events.jsonl`, `opencode.raw.stdout`, and stage aliases that are byte-identical to another trace are listed in the receipt and not double-counted.

## First-round workspace discovery

The actual root system prompt is 1,846 characters and the actual user prompt contains both of these instructions:

> Read the supplied training examples and all test inputs

and, later:

> STRICT NO-TEST-EXECUTION MODE … Do not copy them into workspace files or execute transform on them.

The strict instruction is repeated in every one of the 133 task-associated requests (122 root requests and 11 context-compaction requests). The first sentence creates avoidable ambiguity about whether test inputs should be actively read. The traces do not show a solver being run on a test input, so this is a prompt-risk finding rather than a demonstrated label leak.

Among the 14 tasks with scratch traces, 12 root traces begin with one `bash` call, `ls -la /workspace`, and use the second inference round for four routine reads (`solver.py`, `arc_data.json`, `tests.py`, and `README.md`, with the artifact contract substituted in two cases). The first and second rounds cost 6,210–7,244 and 6,828–7,880 total tokens respectively. The second round averages 7,256 tokens and 0.19–0.54 seconds of recorded event time; across the 12 tasks it totals 87,077 tokens and 3.385 seconds of recorded round time. Those reads are useful context, so this is a potentially avoidable round, not automatically waste.

The two exceptions are `35ab12c3` and `c4d067a0`: the first response batches `ls -la /workspace`, `read solver.py`, and `read tests.py` in parallel. Their first responses cost 6,618 and 6,911 tokens; each still spent a second round on training-data inspection and neither wrote a solver before the root trace ended. Thus batching routine reads saves an inference round in these traces, but did not itself produce completion.

This also exposes a harness-policy mismatch. `records.json` sets `solver_tool_first: true`, while 12/14 observed root traces first call `ls` rather than a solver or verifier tool. A falsifiable test is a paired replay of the same tail tasks with the workspace summary and solver/tests metadata injected into the initial context, holding model, seed, prompt, concurrency, and timeout fixed. Measure rounds and tokens to first solver write, executed training verification, and completion. The hypothesis is supported only if the bundled version saves at least one round (about 6–8k tokens) per task without reducing training-pass or completion rates. A second arm can compare one combined read against three parallel reads; this distinguishes an extra model round from genuinely unnecessary file inspection.

The legacy-style parallel calls should therefore be treated as a cost/completion tradeoff. They are not evidence that all three reads were wasteful: in this short-prompt tail they avoided the routine-read round. The much larger waste came after discovery, in repeated unchanged diagnostics and unbounded rescue steps.

## Trace findings

### Unbounded repeated diagnostics dominate avoidable cost

Four of the 14 available tasks show a repeated command with no state change:

* `446ef5d2` no-write rescue line 41 onward repeats `ls /workspace/.local/share/opencode/repos/ -R 2>/dev/null | head; cat /workspace/autonomous-artifact-contract.txt` 142 times. The log has 160 completed and one error tool status, 4.04M unique-stage token units, and a 2,347-second event span. The model eventually says it is looping and stops the check, but only after the repeated calls. The first-candidate test at `first_candidate_thinking_repair.events.jsonl:2` reports training-only shape and mismatch failures.
* `31f7f899` no-write rescue lines 75 onward repeat the same bar-row analysis command 80 times, with several near-identical variants repeated 19, 19, 12, and 11 times. The canonical rescue has 215 steps and 5.28M token units by itself; it eventually writes `solver.py` at line 657, but there is no completion marker.
* `58f5dbd5` no-write rescue lines 78 onward repeats the same training-REPL coordinate inspection 26 times, with other variants repeated 18, 12, and 9 times. It has 118 rescue steps, 3.23M rescue token units, no write or edit event, and no completion marker.
* `7b0280bc` no-write rescue lines 14 onward repeats the same `EX2` row verification 16 times. It has 36 rescue steps and 902,327 rescue token units, then stops without a solver write or completion marker.

This is a direct, falsifiable waste signature: identical command text plus unchanged result appears repeatedly before a write or verifier transition. The general fix is a progress watchdog in the runner: after two identical command/result pairs, inject a short recovery instruction, require a candidate write and training test, and cap no-write rescue at a finite number of steps. Replay the affected tasks with that watchdog. The fix is supported if duplicate-command counts and rescue tokens fall sharply while training verification and artifact completion do not fall.

The run configuration makes this failure mode plausible: `no_write_rescue_timeout` is infinite and `no_write_rescue_max_steps` is zero (unbounded), while `max_agent_steps` is also zero. The harness should record a finite rescue budget and preserve the latest solver candidate before terminating a loop.

### Helper calls and malformed calls

`da515329/rlm_calls.jsonl` has four records: two starts and two finishes. Both finishes are `TimeoutError: timed out` after the configured 90-second helper limit. The root trace then reaches a length finish, and the no-write rescue makes 47 steps before one solver write. The general fix is to treat the first helper timeout as a usable negative result, include it in the next local reasoning context, and stop retrying the same helper family. A paired run can test whether one bounded helper attempt plus local fallback reduces wall time and still reaches training verification.

`271d71e2/solver.events.jsonl` contains one `invalid` tool event at the fifth root step; the root then stops without a write. The repair and rescue traces are separately present, but the first-candidate repair ends on an unclosed `step_start`. Tool-schema validation with a recoverable fallback should preserve the candidate and prevent this from consuming the remaining reasoning budget.

### Training verification feedback was useful but not converted into completion

The prompt's training-only verifier contract is beneficial and is visible in the actual forwarded user message. The executed `python3 tests.py` calls in the available traces are all label-safe, and all six executions fail with concrete training feedback:

* `446ef5d2` repair line 2: shape failure on pair 0 and 0.6200 accuracy on pair 1.
* `271d71e2` repair line 2: 0.8594, 0.6678, and 0.6111 training accuracy across the three pairs.
* `89565ca0` repair line 2: output-shape failures on all three pairs.
* `78332cb0` repair lines 2 and 29: first errors, then shape/error failures on all pairs.
* `7b5033c1` root line 19: 0.0000 accuracy on both pairs, followed by an edit that is not re-tested in the trace.

`45a5af55` writes a candidate after a REPL hypothesis check, but its trace only reads `tests.py`; there is no executed verifier result. Across the available scratch trees, no `solver_done.json` is present. The prompt and `stop_on_training_pass` setting are therefore useful guardrails, but the artifact contract is not evidenced as satisfied. The runner should make the write-plus-verifier-plus-`solver_done.json` sequence atomic or mark the task incomplete when any part is missing.

### Prompt and boilerplate assessment

Useful guidance is concrete and trace-supported: training-only `tests.py`, an unchanged verifier, one shared `transform(grid)`, and a required `solver_done.json`. The failing verifier outputs show that the model received actionable training feedback without needing query labels.

Potentially confusing guidance is also concrete:

* The early “read all test inputs” sentence conflicts with the later strict no-test-execution block. Remove the early instruction or change it to “test inputs are visible only for reasoning; do not inspect or copy them.” An ablation should count any test-input file access or test execution, rather than infer a causal effect from score.
* The available tool surface includes general environment and auxiliary actions beyond the required read, write, and training-test path. The tail shows an invalid tool event and, in `35ab12c3` no-write rescue lines 8 and 13, explicit API-key and `rlm_config.json` probing even though the task contract already supplies the helper. A reduced tool surface or an explicit “do not inspect credentials/config; proceed to candidate” instruction is testable by counting environment probes and invalid calls.
* The irrelevant `customize-opencode` skill entry is present in the system prompt. No trace invokes it, so this is a low-confidence distraction finding rather than a demonstrated cause.
* The instruction to move from initial reads directly to a rough solver and `python3 tests.py` is beneficial in intent, but the event sequences show it is not enforced. A phase gate after the read bundle is a more falsifiable intervention than repeating the prose instruction.

## Missing and truncated coverage

The following limitations are explicit in the receipt and should remain attached to any downstream interpretation:

* `6ffbe589`: no scratch tree, no matching HTTP request, and no trajectory evidence.
* `4c3d4a41` and `c4d067a0`: root event logs end with `step_start` and have fewer `step_finish` records; their long partial HTTP responses retain prefixes only.
* `da515329` first-candidate repair, `271d71e2` first-candidate repair, `446ef5d2` first-candidate repair, and `89565ca0` first-candidate repair also end on an unclosed `step_start`.
* Requests 504, 549, 571, 589, 650, 723, 1184, 1211, 1280, and 1433 have partial SSE tails in the assigned set. The receipt records each result error, duration, byte count, and hash comparison.
* Root traces for `f931b4a8` are structurally closed after two read rounds but stop before a write; this is a behavioral cutoff, not evidence of a successful empty solver.
* The checkpoint records do not cover the complete tail, and no available scratch tree contains `solver_done.json`.

The accompanying receipt is the authoritative coverage inventory for these gaps, including every available event/journal/helper file, exact duplicate relationships, and the archive-level HTTP manifest. No existing run or result file was modified.
