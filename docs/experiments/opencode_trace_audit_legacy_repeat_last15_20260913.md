# OpenCode legacy-repeat trace audit: last 15 tasks

Audit date: 2026-09-13  
Run: `opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1`  
Arm: `legacy_repeat`  
Scope: the final 15 task IDs in the completed GH200 run

This is a trace and transport audit. It does not read query gold labels, execute the hidden-test matrix, or infer a score effect from any observed trajectory. The machine-readable evidence receipt is [opencode_trace_audit_legacy_repeat_last15_20260913.coverage.json](/home/jcole75/arc2026/docs/experiments/opencode_trace_audit_legacy_repeat_last15_20260913.coverage.json); it contains the per-request SHA-256 values, byte counts, sequence numbers, event-file hashes, and parsed counts used below.

Each assigned tree was inspected sequentially across its unique root, helper, first-candidate repair, and no-write rescue event payloads, training-REPL journal, generated solver/tests, prompt/config files, stderr, and stopping state. Exact aliases were hashed and linked once with all occurrences retained in the receipt. HTTP request directories were checked across the assigned sequence ranges, including full responses, partial SSE bodies, result errors, missing result records, prompt messages, tool definitions, and token/timestamp metadata.

## Evidence and preservation

The remote run was left untouched. Only the 15 assigned remote scratch trees were copied to the 8T archive:

`/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1_capture_archive/scratch_last15`

The source roots are:

- HTTP capture: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1_capture_archive/http_capture`
- HTTP manifest: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1_capture_archive/HTTP_CAPTURE_SHA256_MANIFEST.json`, SHA-256 `79328c9a4718fc5216fbbc42071e82bd69238e78ab947199d97ed81493f363a`
- Capture integrity receipt: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1_capture_archive/CAPTURE_INTEGRITY.json`, SHA-256 `a04cee4d1d7c135a4356819175df6e3cd1d1f564583dd4dfa8620ef31709f733`
- Frozen bundle: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1_prepared/bundle`
- Preparation receipt: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1_prepared/PREPARATION_RECEIPT.json`, SHA-256 `c5fd763bd6954f1bcd59b8668213e5ec9da958a1cc56ff6872d51740c4b8d300`
- Local observer records: `/home/jcole75/arc2026/eval_out/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1/text/pilot/records.json`, SHA-256 `e730b60209b31695c6716482a4146a295b473337911757b54b9c804dce595813`

The archived HTTP set has 1,639 contiguous request directories, sequences 1 through 1,639, with 1,570 complete `response.body` files, 69 `response.body.partial` files, and 1,631 `result.json` files. The capture integrity receipt reports 61 result-backed partial responses; 8 request directories have no result record. Four of those missing-result sequences are in this assigned tail: `1296`, `1350`, `1636`, and `1639`. The assigned tail therefore contains 516 requests, 29 partial response files, and four missing result records. The partials are retained with exact byte length, duration where available, and SHA-256 in the JSON receipt; missing-result partials include zero-byte `1636` and `1639`, 2,162,688-byte `1296`, and 1,835,008-byte `1350`.

The local observer has 22 records and 64 empty slots, so it is not treated as a complete tail. The archived remote scratch is the authority for unfinished rescue and helper traces. Every assigned task has a copied scratch tree. `solver_done.json` is absent from all 15 trees. Empty stderr files are recorded as empty; `opencode.log` is separate and contains the environment failures described below.

## Per-task coverage

The table uses one canonical event payload per unique trace and then adds any distinct repair or rescue payloads. Aliased copies such as `opencode.events.jsonl` and `opencode.raw.stdout` are counted once. `tok.total` is the sum of recorded `step_finish.tokens.total` and is a provider-independent cost proxy, not a dollar estimate.

| task | HTTP req / full / partial | missing result | unique events / tools / tok.total | root steps | compaction markers | training tests | writes | start/finish |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `31f7f899` | 7 / 6 / 1 (`127`) | — | 25 / 10 / 101,206 | 6 | 0 | 0 | 1 | 6 / 6 |
| `446ef5d2` | 119 / 118 / 1 (`1619`) | — | 363 / 112 / 2,911,261 | 7 | 0 | 0 | 6 | 119 / 118 |
| `da515329` | 30 / 28 / 2 (`455`,`1639`) | `1639` | 93 / 26 / 691,200 | 6 | 4 | 1 | 1 | 28 / 28 |
| `45a5af55` | 7 / 6 / 1 (`529`) | — | 22 / 9 / 94,281 | 6 | 0 | 0 | 1 | 6 / 6 |
| `7b5033c1` | 4 / 3 / 1 (`641`) | — | 15 / 8 / 47,049 | 3 | 0 | 0 | 1 | 3 / 3 |
| `271d71e2` | 20 / 17 / 3 (`1040`,`1096`,`1611`) | — | 63 / 17 / 519,001 | 6 | 4 | 1 | 1 | 18 / 17 |
| `89565ca0` | 210 / 208 / 2 (`577`,`1636`) | `1636` | 638 / 200 / 5,540,647 | 6 | 11 | 0 | 0 | 208 / 208 |
| `78332cb0` | 13 / 11 / 2 (`1128`,`1187`) | — | 43 / 15 / 243,969 | 6 | 1 | 2 | 3 | 11 / 11 |
| `58f5dbd5` | 17 / 15 / 2 (`846`,`1089`) | — | 57 / 17 / 350,811 | 6 | 1 | 0 | 1 | 15 / 15 |
| `35ab12c3` | 17 / 14 / 3 (`981`,`997`,`1296`) | `1296` | 48 / 14 / 300,232 | 6 | 2 | 1 | 1 | 15 / 14 |
| `4c3d4a41` | 12 / 9 / 3 (`1327`,`1340`,`1350`) | `1350` | 35 / 13 / 158,168 | 6 | 1 | 1 | 1 | 10 / 9 |
| `c4d067a0` | 14 / 12 / 2 (`1023`,`1534`) | — | 44 / 16 / 246,725 | 6 | 1 | 1 | 1 | 13 / 12 |
| `7b0280bc` | 26 / 25 / 1 (`1633`) | — | 81 / 27 / 559,655 | 6 | 2 | 0 | 0 | 25 / 25 |
| `f931b4a8` | 10 / 8 / 2 (`1586`,`1613`) | — | 30 / 10 / 188,625 | 6 | 1 | 0 | 1 | 8 / 8 |
| `6ffbe589` | 10 / 7 / 3 (`1496`,`1509`,`1512`) | — | 27 / 11 / 140,189 | 6 | 0 | 1 | 1 | 8 / 7 |

Across unique event payloads there are 1,584 events, 505 tool calls, 12,093,019 recorded total-token units, 686,855 output-token units, and 2,744,984 event bytes. The apparent excess start/finish count is localized to unfinished repair/rescue traces: `271d71e2`, `35ab12c3`, `4c3d4a41`, `c4d067a0`, and `6ffbe589` end with an unclosed first-candidate step; `446ef5d2` ends its rescue with an unclosed `step_start`. There are no `solver_done.json` artifacts and no legacy-arm root `invalid` events.

## Prompt, batching, and repeated reads

The first HTTP request in every task used `qwen38-nvfp4`, `max_tokens=32000`, streaming, seed `20260910`, two messages, and the same nine tool names (`bash`, `edit`, `glob`, `grep`, `read`, `skill`, `task`, `todowrite`, `write`). Tool-definition SHA-256 is `161ca0b3804b7fe8ebe5de085d1e6c9dfa87778e377ccd16f91c7e9b15eabc1e`. The first five tasks through `35ab12c3` use system-prompt SHA-256 `b32ac40d6b93548cf0915aa9ab7eb9de9890bff6b6b38bbee8cc67c0ae4f9f44` dated Sun Sep 13; `4c3d4a41` through `6ffbe589` use `26886ffef8b1ed04dc9d50e145764221580216594af9ac596304e332bab96906` dated Mon Sep 14. The user-message hashes and exact character counts are in the coverage receipt.

The forwarded contract explicitly asks for batched independent tool calls (system prompt line 82), initial reads, then a rough solver and training tests. The observed root first step was multi-tool in all 15 tasks; 13 of 15 include `ls` in that first tool response, and two (`271d71e2`, `89565ca0`) begin with reads. First-step tool counts are 2, 2, 2, 3, 4, 2, 2, 2, 4, 2, 3, 2, 3, 2, and 3, averaging 2.53. Second-step counts average 2.20. First-step `tokens.total` sum to 126,267 and second-step totals to 145,683. The dominant first-two-round read paths are `/workspace/solver.py` and `/workspace/tests.py` in all 15 roots, `/workspace/arc_data.json` in 11, `/workspace/README.md` in 8, and `/workspace/arc_training_repl.py` in 4.

Repeated reads are visible before any score or test claim:

- `271d71e2/solver.events.jsonl` reads `/workspace/solver.py` at lines 6 and 26.
- `78332cb0/solver.events.jsonl` reads `/workspace/arc_data.json` at lines 6 and 18 and `/workspace/tests.py` at lines 7 and 23.
- `4c3d4a41/solver.events.jsonl` reads `/workspace/tests.py` at lines 2 and 22, `/workspace/solver.py` at lines 3 and 20, `/workspace/README.md` at lines 7 and 21, and `/workspace/arc_data.json` at lines 8 and 23.

The short-arm comparison in [opencode_trace_audit_short_last15_20260913.md](/home/jcole75/arc2026/docs/experiments/opencode_trace_audit_short_last15_20260913.md) found 12 of 14 available roots beginning with `ls` followed by routine reads, with two exceptions that batch `ls`, solver, and tests earlier. The legacy tail also batches every first root response, but it has 13 of 15 `ls`-first roots and more explicit second-pass reads. This is a protocol comparison only; the arms have different trajectories and no causal conclusion is drawn from it.

## Unbounded no-write rescues

The clearest general failure is a no-write rescue loop under the configured infinite rescue budget (`no_write_rescue_timeout=inf`, `max_steps=0`). The affected tasks are `446ef5d2`, `89565ca0`, and `7b0280bc`; each has no write event, no training test, and no `solver_done.json`.

`446ef5d2` has 344 canonical rescue lines, 113 `step_start`, 112 `step_finish`, and 105 tool calls. Its rescue records 2,802,054 total-token units and 84,443 output-token units over an approximately 2,034-second event span. The same inline `arc_data` component-analysis script is repeated 32 times, first at line 116 and last at line 339, with identical 731-character output and output SHA prefix `9823d06ef3649c0c`. A PIL source/feature inspection command is repeated 30 times, first at line 110 and last at line 342, with identical 463-character output and SHA prefix `88defe0fce98af08`; other short variants recur seven, six, and three times. The rescue also cycles through environment probes: a missing `skimage` import at line 22, a `networkx` attribute error at line 28, a missing PIL perceptual-hash symbol at line 37, and later `NameError`/`ValueError` analysis failures. Seven of the task's compaction markers occur in this rescue.

`89565ca0` has 617 canonical rescue lines, 202 starts, 202 finishes, and 191 tool calls, with no writes or tests. It records 5,472,483 total-token units and 72,066 output-token units over approximately 1,931 seconds. A training-output/dimension dump repeats 39 times (lines 72–604, output length 132, SHA prefix `7ebcbabfc24c6ea3`), an alternate form repeats 26 times (lines 81–576, same output hash), another form repeats 20 times (lines 2–270, output length 147, SHA prefix `d1cb561871f82f34`), and a REPL per-color bounding-box analysis repeats 11 times (lines 248–594, output length 1,273, SHA prefix `6a9fc589e048aed8`). Eleven compaction markers occur while these repeated reads continue.

`7b0280bc` is a shorter instance: 60 canonical rescue lines, 19 starts and finishes, 20 tool calls, 7,797 output-token units, and 434,469 total-token units over approximately 236 seconds. Its exact component-verification script repeats nine times at lines 31, 34, 37, 40, 47, 50, 53, 56, and 59, each with the same 2,580-character output and SHA prefix `faf86221c2b7a016`; a compaction marker occurs at line 45.

Together these three no-write rescues consume 8,709,006 recorded total-token units and 164,306 output-token units. These are trace cost proxies, not dollar estimates, because provider pricing and billing metadata are not in the capture. The short-arm comparison shows related no-write repetition on `446ef5d2`, `31f7f899`, `58f5dbd5`, and `7b0280bc`, but the arms are not matched experimental controls; the repeated commands are evidence of a general control-flow risk, not evidence that this arm caused it.

### Falsifiable watchdog fix

After two identical command/result pairs, the controller should inject a short recovery instruction that requires either a candidate write plus a training-test invocation or an explicit stop with a diagnostic. A finite no-write step budget should terminate the rescue while preserving the latest candidate and trace. The falsifier is a replay on the same task set with the watchdog enabled: duplicate command/result counts, rescue total-token units, and rescue wall time should fall sharply, while the count of training-verification attempts and completed candidate artifacts should not fall. A run that merely stops earlier without preserving a candidate fails the proposed fix.

## Repair traces, training feedback, and stopping

There were write events in 12 of 15 trees: `31f7f899`, `da515329`, `45a5af55`, `7b5033c1`, `271d71e2`, `78332cb0`, `58f5dbd5`, `35ab12c3`, `4c3d4a41`, `c4d067a0`, `f931b4a8`, and `6ffbe589`. The remaining three are the no-write rescues above. None wrote `solver_done.json`.

There are eight actual `tests.py` tool calls across seven tasks, and every observed call failed to establish a training pass:

- `da515329` repair line 2 reports pair accuracies `0.5069`, `0.4938`, and `0.4961`.
- `271d71e2` repair line 7 reports `0.7500`, `0.6090`, and `0.6528`.
- `78332cb0` repair lines 2 and 9 first hit `IndexError`; the second attempt reports pair-1/pair-2 shape transposes and still fails.
- `35ab12c3` repair line 2 reports `0.8525`, `0.9259`, and `0.8089`.
- `4c3d4a41` repair line 2 reports `0.7875` and `0.8000`.
- `c4d067a0` repair line 2 reports `0.9319`, `0.9395`, and `0.9698`.
- `6ffbe589` rescue line 2 combines a solver write with `python3 tests.py`; pair 0 and pair 2 have shape mismatches and pair 1 is `.88`.

`45a5af55` writes a solver after reading tests but never invokes the test command. `f931b4a8` says at rescue line 6 that it will write and run tests, but only the write at line 7 is present. `78332cb0` makes two repair edits after failure and then writes another rescue hypothesis. `4c3d4a41` explicitly says at repair line 5 that its hypothesis missed and it will dump both training pairs again. `c4d067a0` re-verifies training data after a length/training mismatch. `271d71e2`, `35ab12c3`, `4c3d4a41`, and `c4d067a0` have repair streams ending with an unclosed `step_start`; `6ffbe589` has a first-candidate stream containing only a `step_start`.

Training REPL journals add three concrete execution errors: `da515329` has a 100-second cell timeout at journal line 7 and a syntax error at line 15; `35ab12c3` has a `ValueError` (“not enough values to unpack”) at journal line 5. Other journals have no recorded errors, including the 105-entry `89565ca0` journal. No canonical event payload contains an `llm_query(...)` command, so the configured helper allowance was not observed in this tail.

The forwarded prompt contains a no-test-execution constraint for query inputs and a solver/tool-first contract. The observed `tests.py` calls are training-data calls only; no query gold labels were opened or used. The archive therefore supports statements about attempted training feedback, writes, and stopping, but not hidden-test correctness.

## Environment and transport failures

Every one of the 15 copied task trees has an `opencode.log` with failed metadata/dependency activity: `Failed to fetch models.dev` and `background dependency install failed ... ECONNREFUSED`. Empty stderr logs do not imply a clean environment because these failures are in `opencode.log`; across the 15 logs there are 34 error and 27 warning lines. No claim is made here that these failures caused a score change. They are a reproducible source of avoidable latency and context churn.

The general environment fix is to disable inaccessible offline model-discovery/dependency retries or prewarm/cache the required metadata and packages before launching a run. The falsifier is an offline replay with the same model and task set: the log should contain zero fetch/install retry failures, with lower startup/wall-time and no increase in missing responses or unfinished traces. A clean log without improved trace completion would not validate a solver improvement.

Partial SSE responses are transport evidence, not model output completion. The assigned partial sequences and exact hashes are in the coverage JSON. The four missing-result requests in this tail must remain classified as gaps; their retained partial bytes cannot be promoted to completed responses. The two zero-byte cases (`1636`, `1639`) provide no output body, while `1296` and `1350` retain large partial prefixes. The archive manifest and integrity receipt were preserved unchanged.

## Actionable conclusions

The most defensible general improvements from this last-15 audit are:

1. Add a bounded no-write watchdog with duplicate command/result detection, candidate preservation, and a required training-test or explicit-stop branch.
2. Make the controller treat repeated unchanged analysis output as a recovery event, including when compaction has just asked the model to continue.
3. Make “write candidate, run training verifier, then stop or repair” an observable contract. A write without a verifier, as in `45a5af55` and `f931b4a8`, should be surfaced as incomplete rather than silently counted as progress.
4. Remove or prewarm network-dependent metadata/dependency retry paths before GPU runs.
5. Preserve response-body partials and missing-result states as first-class audit records; do not convert them into successful completions.

These recommendations are falsifiable by a bounded replay with the same frozen bundle and prompt contract. This audit does not claim that any recommendation changes ARC accuracy until such a replay records training-only verification, artifact completion, and independently scored holdout evidence.
