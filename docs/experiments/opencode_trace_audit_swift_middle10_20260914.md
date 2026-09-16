# Trace audit: Swift NVFP4/vLLM OpenCode middle 10

Run: `opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1`  
Generated: 2026-09-14  
Model/runtime: Swift Qwen3.8-27B NVFP4, vLLM served as `qwen38-nvfp4`, OpenCode/RLM

This audit covers the assigned middle ten planned task IDs, in frozen order:

`8b7bacbf, 71e489b6, 136b0064, 7666fa5d, 53fb4810, 31f7f899, 446ef5d2, da515329, 45a5af55, 7b5033c1`.

I read the immutable HTTP archive sequentially and every available copied event stream for these ten trees. Byte-identical event aliases were parsed once, with the alias path retained. I inspected model-facing prompts, response text/reasoning, tool calls and captured results, source writes, verifier output, rescue stages, finish reasons, timestamps, token accounting, and incomplete tails. The companion [coverage receipt](opencode_trace_audit_swift_middle10_20260914.coverage.json) contains the exact per-row ranges, hashes, event occurrences, signatures, and source hashes.

## Provenance and coverage

The read-only local capture is `/media/jcole75/8T/arc2026-runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive`. Its HTTP manifest has 5,515 files and 266,273,395 bytes, SHA-256 `2bda26f4d56382fc975ccdac39a3b5dfb69d1b0e2fd9991ef45d8d256fd12a31`. The capture integrity receipt has 1,381 request directories, 1,371 result receipts, no listed integrity issues, and ten global missing-result captures. The assigned ten correlate to 619 HTTP rows: 600 complete, 19 incomplete or missing-result, and three missing result receipts (global sequences 1322, 1367, and 1380). Every incomplete row is retained as a `response.body.partial` prefix or an empty prefix; no unknown tail is inferred.

All ten assigned scratch trees are present in the local read-only copy. The scratch manifest has 838 files and 23,655,699 bytes, SHA-256 `ff3a82717e8d30be58ec1476c4b6f648ff3d5f3ead3f461c30a1f7e106a118e2`. The three missing trees in the full 30-task snapshot are `7b0280bc`, `f931b4a8`, and `6ffbe589`, outside this assignment. The event files preserve exact SHA-256 values and alias mappings in the receipt; the final `solver.py` hash and size are recorded per task.

The first model-facing request for every assigned task carries the same 9,876-character system prompt, SHA-256 `26886ffef8b1ed04dc9d50e145764221580216594af9ac596304e332bab96906`. User task prompts and test-grid shapes are retained as prompt inventory only. The plan records `query_labels_deployed=false` and `query_outputs_on_remote=false`; this audit did not read query labels, test predictions, or score fields. The supplied `tests.py` contract states that it loads training pairs only and never executes test inputs.

Across the assigned rows, the HTTP archive contains 19,805,194 prompt characters, 69,672,257 captured response or response-prefix bytes, and 20,152.338 seconds of result-recorded duration summed across concurrent sessions. Result-backed usage is a lower bound of 14,321,883 prompt tokens, 773,302 completion tokens, and 15,095,185 total tokens. The deduplicated event streams contain 1,900 event records, 582 tool calls, 602 step starts, 599 step finishes, and 117 text events; their step-token accounting is 14,292,405 input, 772,619 output, and 15,065,024 total tokens.

The remote run was inspected read-only at `ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1`. Its budget receipt is `status=budget_censored`, reason `external_startup_inclusive_budget_cutoff`, 3,603.9848549365997 seconds against a 3,600-second budget, `natural_completion=false`, `completed_marker_observed=false`, and a SIGTERM at the cutoff. A terminal marker exists, but this is a censored run. The active guard run therefore has no promotion claim.

## Repeated-observation guard replay

The guard signature is the SHA-256 of canonical tool input plus canonical captured output. A six-in-`N` trigger means at least six identical signatures among the latest `N` deduplicated tool calls. Tool indices are scoped to each task’s deduplicated event payloads in lexical event-file order. These are saved-trace replay results; they do not show that a live guard fired, nor that live recovery ran.

| Task | Rescue evidence | Max exact signature count | Six-in-24 first trigger | Six-in-12 first trigger | Useful `solver.py` write after first trigger |
|---|---|---:|---|---|---|
| `71e489b6` | `no_write_rescue`: 141 steps, 133 tools | 40 | tool 32, event line 99 | tool 63, event line 200 | No; no solver write anywhere |
| `31f7f899` | `no_write_rescue`: 221 steps, 211 tools | 203 | tool 24, event line 67 | tool 14, event line 37 | No; no solver write anywhere |
| `da515329` | `no_write_rescue`: 88 steps, 75 tools | 27 | tool 37, event line 118 | tool 48, event line 159 | No; no solver write anywhere |
| Other seven | Short repair/root stages or no long exact loop | 1–4 | None | None | Not applicable |

For `31f7f899`, the six-in-12 signature `01100f4578064085b4575deb8cd1f74102ec59d59a7b7869e29b091a7480f6af` occurs at rescue lines 22, 25, 28, 31, 34, and 37 (tool indices 9–14). For `71e489b6`, the first six-in-24 signature `e8b95f344beb925c4645bb768b08e1526cd24d7e7a629b1155efa54d683b4335` occurs at lines 49, 62, 71, 80, 90, and 99; the first six-in-12 signature `6b428af485d1f97cfc4958b9379f76b0562c780d31c653c224d15f63757e2e1c` occurs at lines 163, 166, 182, 185, 197, and 200. The full hash and occurrence records are in the JSON receipt. For `da515329`, signature `244f3c19c0abe1d31f6c50d12f22f23d6fd869ce0926f9685a3cc2aa265ff9f8` reaches six-in-24 at lines 62, 65, 84, 93, 96, 118, and six-in-12 at lines 118, 121, 131, 140, 156, 159.

The three trigger tasks finish with the same 212-byte stub hash `aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c`. The archived evidence therefore supports an early replay guard: all three six-in-`N` conditions occur during no-write analysis before any useful late solver write. It does not support a live recovery or promotion result because no live guard outcome is present in the archive and no solver write follows the trigger.

The plan setting `no_write_rescue_max_steps=0` with `no_write_rescue_timeout=inf` is consistent with the unbounded rescue tails. A falsifiable controller fix is to stop at the first configured six-in-24 or six-in-12 exact signature trigger unless the candidate hash or verifier state changes, then retain the last candidate and an explicit guard-terminal reason.

## Per-task trace matrix

The stage entries below use `steps/tools`; event aliases are counted once. Agent-side verifier results are training-only. “Host final” refers only to metadata in the remote `text/pilot/records.json`; it is kept separate from agent-side `tests.py` calls.

| Task | HTTP rows | Complete / incomplete | Unique events; stages | Agent verifier evidence | Solver writes; final source | Host final metadata |
|---|---:|---:|---|---|---|---|
| `8b7bacbf` | 54 | 52 / 2 (missing result 1380) | 176; first 41/40, rescue 5/5, solver 6/8 | 1 call; all 4 pairs raised `TypeError`; later syntax and index analysis errors | 2 `solver.py` writes plus 2 failed temp writes; 1,760 B, `0fa2f68e...` | No matching host record before cutoff |
| `71e489b6` | 149 | 148 / 1 (partial 422) | 455; rescue 141/133, solver 6/6 | No `tests.py` call; repeated analysis errors | 0 writes; 212 B stub, `aac52ca...` | No matching host record before cutoff |
| `136b0064` | 15 | 12 / 3 (265, 285, 379) | 43; first 3/3, rescue 3/5, solver 6/8 | 1 call; all 3 pairs raised `IndexError` | 2 writes; 3,130 B, `c35a8b0...` | Record present; initial and final host training checks true |
| `7666fa5d` | 26 | 23 / 3 (missing result 1322) | 72; first 17/12, rescue 1/1, solver 6/6 | 1 call; pair accuracies included 218/256 and 160/256 | 1 write; 1,778 B, `7ec0485...` | No matching host record before cutoff |
| `53fb4810` | 21 | 18 / 3 (114, 123, 719) | 63; first 11/11, rescue 1/1, solver 6/9 | 1 call; pair 0 matched 333/336, three differences | 3 writes; 5,111 B, `3b90b8f...` | Record present; initial and final host training checks true |
| `31f7f899` | 228 | 227 / 1 (1378) | 698; rescue 221/211, solver 6/7 | No `tests.py` call; no write transition | 0 writes; 212 B stub, `aac52ca...` | No matching host record before cutoff |
| `446ef5d2` | 20 | 18 / 2 (missing result 1367) | 61; first 12/13, rescue 1/1, solver 6/6 | 1 call; pair accuracies 148/240 and 65/100 | 1 write; 3,522 B, `455af32...` | No matching host record before cutoff |
| `da515329` | 95 | 93 / 2 (782, 1368) | 299; rescue 88/75, solver 6/7 | No `tests.py` call; one rescue analysis traceback | 0 writes; 212 B stub, `aac52ca...` | No matching host record before cutoff |
| `45a5af55` | 7 | 6 / 1 (704) | 20; root 6/8 | No `tests.py` call | 1 write; 720 B, `4546d9d...` | Record present; initial and final host training checks true |
| `7b5033c1` | 4 | 3 / 1 (759) | 13; root 3/6 | No `tests.py` call | 1 write; 809 B, `aa5de6f...` | Record present; initial and final host training checks true |

The complete hashes, sizes, exact event paths, stage finish reasons, timestamp spans, tool counts, and unclosed-step counts are in the receipt rather than shortened in this table. The HTTP archive’s row-level request/result/response hashes remain in its immutable manifest.

## Mechanisms and interpretation

The strongest cost mechanism is repeated no-write inspection. `71e489b6`, `31f7f899`, and `da515329` spend 139, 211, and 75 tool calls respectively in repeated bash/REPL analyses while making no solver write and, for `31f7f899` and `da515329`, no agent verifier call. Their deduplicated event input accounting is 11,953,649 tokens combined. This is a trace-level controller finding; it does not establish that the ARC rules themselves were ambiguous or that the model would fail after a bounded recovery.

The non-loop tasks show a separate verifier-to-write problem. `8b7bacbf` begins with a training-only TypeError and later syntax/index errors, then writes a source without a captured passing verifier. `136b0064`, `7666fa5d`, `53fb4810`, and `446ef5d2` capture failed or mismatching agent-side training checks followed by late source writes. `45a5af55` and `7b5033c1` write source without an agent-side `tests.py` call. These are evidence gaps or failed agent tests, not hidden-test outcomes.

The exact write locations are preserved in the receipt: `8b7bacbf` writes `/workspace/solver.py` in `no_write_rescue.events.jsonl` line 14; `136b0064` writes at first-candidate line 9 and rescue line 10; `7666fa5d` writes at rescue line 2; `53fb4810` writes at first-candidate lines 20 and 38 and rescue line 2; `446ef5d2` writes at rescue line 2; `45a5af55` writes at root line 19; and `7b5033c1` writes at root line 12. `71e489b6`, `31f7f899`, and `da515329` have no `/workspace/solver.py` write in any captured stage, including after their replay triggers.

The remote host metadata shows why these stages must remain separate. Host execution reports initial and final training checks true for `136b0064`, `53fb4810`, `45a5af55`, and `7b5033c1`, even though the copied agent traces show a failed verifier for the first two and no agent verifier for the latter two. The host record is therefore useful recovery evidence for those four tasks, but it is not a promotion claim and it does not fill the six tasks with no matching host record. No test predictions or score fields were read.

## Falsifiable fixes

1. Add the exact signature guard used in this audit to the live rescue controller. On replay, the guard should terminate a no-progress stage at the first six-in-24 or six-in-12 trigger, preserve the latest source, and record whether a candidate hash or verifier state changed. Acceptance is a bounded replay with no post-trigger duplicate payloads and an explicit terminal reason.
2. Replace the current no-write rescue setting (`max_steps=0`, infinite timeout) with finite steps and elapsed time. Require either a changed `solver.py` hash or a new training-verifier state before another rescue iteration.
3. Keep agent-side training checks, host-side final training execution, and hidden/test scoring as separate receipt fields. A host training pass should not be converted into a promotion or score claim.
4. Emit one per-task terminal receipt with source hash, training status, stage status, and host execution status even when the global budget cuts off. Missing task records should remain explicitly unknown.
5. Preserve result-backed partial responses and missing-result rows as incomplete, as this audit does. A later comparison must not count an incomplete tail as a finished model turn.

## Limits

HTTP duration and token sums are concurrent-session accounting. Missing-result rows make duration and usage aggregates lower bounds. Partial response bodies retain only observed prefixes, so unknown model tails and their possible tool calls are not inferred. The full plan contains 30 tasks, but this report intentionally covers only the assigned ten. The active guard run remains uncensored for future evidence; this saved-trace audit makes no promotion claim.

Report: `/home/jcole75/arc2026/docs/experiments/opencode_trace_audit_swift_middle10_20260914.md`  
Coverage: `/home/jcole75/arc2026/docs/experiments/opencode_trace_audit_swift_middle10_20260914.coverage.json`  
Capture integrity: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive/CAPTURE_INTEGRITY.json`  
HTTP manifest: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive/HTTP_CAPTURE_SHA256_MANIFEST.json`  
Scratch manifest: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive/SCRATCH_SHA256_MANIFEST.json`
