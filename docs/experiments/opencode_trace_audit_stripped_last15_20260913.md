# Trace audit: stripped prompt, last 15 trajectories

Run: `opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1`  
Generated: `2026-09-13`  
Model/runtime: `qwen38-nvfp4`

This audit covers task-order positions 16–30 from the frozen `PLAN.json`. It reads the copied regular files under `.sandbox`, support journals/logs, and the immutable HTTP capture. It does not read or use query gold labels, test predictions, or host score fields.

The run cannot support a prompt-quality or full-hour score claim. `BUDGET_RESULT.json` records `infrastructure_failure` with reason `systemd_RuntimeMaxSec_included_predecessor_queue_wait`, actual elapsed `3288.3259` seconds, `controller_terminated_before_run_budget_cutoff=true`, and `score_comparison_valid=false`. The Docker worker was stopped after controller failure. All later observations are partial-run trace evidence.

## Scope and provenance

Frozen task order (positions 16–30): `31f7f899`, `446ef5d2`, `da515329`, `45a5af55`, `7b5033c1`, `271d71e2`, `89565ca0`, `78332cb0`, `58f5dbd5`, `35ab12c3`, `4c3d4a41`, `c4d067a0`, `7b0280bc`, `f931b4a8`, `6ffbe589`.

The remote scratch source was `ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1/text/pilot/scratch`. The local archive copy is `/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1_capture_archive/scratch_last15`. 14 of 15 task trees are present; `6ffbe589` has no remote `scratch_6ffbe589` directory, so no remote mutation or synthetic trace was created. The copy used rsync over SSH and preserved hidden regular files, including `.sandbox`; 13 transient Unix sockets were not regular trace files and are recorded as omitted.

The copied trees contain 434 regular files (70,046,064 bytes). Event payloads occur in 51 file occurrences; exact SHA deduplication leaves 37 unique event payloads and 14 alias occurrences. Every copied available tree has an empty `solver_done.json` set; no completion marker was found.

The machine-readable receipt contains hashes and bounded metadata for every assigned HTTP row, every classified event/journal/helper trace file, the runtime logs, and the source receipts: [coverage receipt](opencode_trace_audit_stripped_last15_20260913.coverage.json).

## Capture integrity and HTTP coverage

The immutable HTTP archive has 1,044 request directories and the archived manifest covers 5,098 files / 303,550,117 bytes. `CAPTURE_INTEGRITY.json` reports 976 complete result-backed responses, 52 `complete:false` responses, and 16 missing `result.json` captures; all upstream status codes present in the receipt are 200 and the integrity issue list is empty. Local recomputation checked 1,044 request-body hashes, 938 forwarded-body hashes, 1,028 result request hashes, and 1,028 response hashes with zero mismatches.

The assigned tail maps 262 HTTP rows: 239 root/continuation requests and 23 compaction requests. 227 have complete response bodies; 35 retain only a partial response prefix; 10 are missing `result.json` (all ten assigned missing-result rows still have a captured partial body). Assigned gaps are sequences `369, 385, 404, 416, 432, 522, 544, 560, 608, 630, 701, 711, 750, 768, 780, 822, 853, 858, 870, 874, 908, 915, 942, 946, 956, 967, 977, 980, 984, 1010, 1019, 1024, 1031, 1034, 1040`; the full archive gap list is in the receipt and includes sequence 1044 with no response body.

Captured usage is available on 223 of 239 assigned root rows and 20 of 23 compaction rows. Root usage sums to prompt/completion/total `3,576,550/543,657/4,120,207`; compaction sums to `722,107/27,816/749,923`. These are captured usage units, not a billing or wall-clock score, and partial/missing tails make them lower bounds for affected requests. The deduplicated event traces contain 811 event records, 261 tool calls, and 569,879 step-finish output-token units (input 4,041,018).

The assigned sequence coverage is explicit in the receipt under `assigned_http.per_task[*].request_rows`; each row retains request/forwarded/response hashes, presence/completeness, duration, SSE parse status, usage, finish reasons, and bounded tool-call metadata. No raw query labels are included in this report.

## Prompt-specific evidence

On the filtered requests, the proxy changed the model-facing system message from 1846 to 824 characters, removing 1022 characters. The original system SHA-256 is `d420da907e55f5abbfe476e4e11fc2542da3906f648b59ac0c7b6a8cae019826` and the forwarded system SHA-256 is `dc395afa801265588da2e2ccd0145240f287abb736d48a1350f755021a94896a`. The filter metadata shows this exact removal on 938 requests; the other 106 are compaction contexts with 630-character system messages and no forwarded body. All 14 available initial root requests carry the stripped 824-character system message.

For all 938 filtered requests, the user message hash is unchanged before and after forwarding. In the initial task messages for the available tail, the user text contains both the instruction to read supplied training examples and all test inputs and the later strict no-test-execution instruction; the filter removes recognized system boilerplate but does not resolve this user-message contradiction. This is a prompt-contract finding, not evidence that stripping caused the observed failures.

Initial tool behavior is mixed: the first root request read both `solver.py` and `tests.py` in 10 of the 14 available trees; the other four reached those routine workspace files on the next root request or used a blocked absolute probe first. This pattern points to workspace/path behavior as a harness factor when interpreted with the event errors below.

## Trajectory findings

**Workspace path policy failure.** Twelve of the 14 available root traces contain 26 policy-blocked calls to absolute host paths or host workdirs. Across all deduplicated stage traces there are 27 blocked tool errors, all with the same external-path policy failure class. Examples include `/home/user/arc-task/...`, `/tmp/opencode/../../solver.py`, `/home/lee/.../worktree/...`, `/home/chris/...`, and `/mnt/user-data/uploads/arc/...`; these calls are followed by successful `/workspace` reads in the captured trajectories. This is a repeatable runner/workspace mapping cost, not a solver-quality measurement.

**Offline metadata/dependency retries.** Every available tree has an `opencode.log`; aggregate logs contain 37 `Failed to fetch models.dev` errors and 26 `background dependency install failed` warnings, with 26 `ECONNREFUSED` mentions. These failures occur under the isolated-network configuration. They are avoidable startup noise and possible latency cost, but the traces do not identify a causal score effect.

**Truncated stages and HTTP gaps.** Nine unique stage event files end with an unmatched `step_start`: repair stages for `271d71e2`, `446ef5d2`, `da515329`, `58f5dbd5`, `4c3d4a41`, `c4d067a0`, `7b0280bc`, and `f931b4a8`, plus the root alias for `35ab12c3`. The assigned HTTP rows also contain 35 partial prefixes and 10 missing result records. These are consistent with the early controller cutoff and cannot be interpreted as completed agent turns.

**Training-only feedback.** The deduplicated event traces show 13 `python3 tests.py` executions across 11 available trees. Every captured verifier execution ends in a failure, exception, shape mismatch, or syntax error; no event contains a training-pass marker. Three available trees (`7b5033c1`, `89565ca0`, `35ab12c3`) have no captured verifier execution, and `6ffbe589` has no scratch tree. The local `records.json` checkpoint separately marks `31f7f899`, `45a5af55`, and both `78332cb0` entries as `training_verified=true`, while the captured event outputs for those executions fail; it also marks `7b5033c1` true despite no captured verifier result. Those record rows are therefore provisional metadata and conflict with the direct trace evidence.

**Rescue cost.** The configured no-write rescue timeout is infinite with zero max steps in the frozen run settings, but this tail has no exact repeated input/output signature in any deduplicated `no_write_rescue.events.jsonl`. The largest rescue trace is `89565ca0` with 30 unique tool calls; `271d71e2` has 17. The archive does not establish an unbounded repeated-rescue cost before the systemd cutoff, so a watchdog change is a falsifiable follow-up rather than a measured saving for this run.

## Per-task matrix

`S/F` in the stages column is step starts/finishes; `—` means no copied tree or no stage.

| Order | Task | Scratch | HTTP rows (root+compaction) | Partial gaps | Root errors | Unique stages (S/F, tools) | Training feedback | Event tokens |
|---:|---|---|---:|---|---:|---|---|---:|
| 16 | `31f7f899` | present | 14 (13+1) | 369,385,432 | 1 | repair 3/3 steps, 3 tools; rescue 2/2 steps, 2 tools; root 6/6 steps, 8 tools | acc 0.7347; failed | 201,391 |
| 17 | `446ef5d2` | present | 26 (20+6) | 522,560,1010 | 0 | repair 16/15 steps, 12 tools; rescue 2/2 steps, 1 tools; root 6/6 steps, 8 tools | acc 0.4875, 0.6200; failed | 647,493 |
| 18 | `da515329` | present | 26 (23+3) | 404,416,942 | 3 | repair 15/14 steps, 12 tools; rescue 3/3 steps, 3 tools; root 6/6 steps, 10 tools | 3 shape failures; failed | 526,561 |
| 19 | `45a5af55` | present | 12 (11+1) | 608,630 | 1 | repair 2/2 steps, 2 tools; rescue 2/2 steps, 3 tools; root 6/6 steps, 8 tools | acc 0.9941, 0.9931; failed | 145,691 |
| 20 | `7b5033c1` | present | 9 (9+0) | 544 | 2 | root(alias) 8/8 steps, 15 tools | no captured verifier execution | 130,588 |
| 21 | `271d71e2` | present | 33 (29+4) | 750,908,1024 | 2 | repair 8/7 steps, 6 tools; rescue 17/17 steps, 17 tools; root 6/6 steps, 9 tools | acc 0.6875, 0.6090, 0.6528; error NameError; failed | 663,464 |
| 22 | `89565ca0` | present | 41 (37+4) | 1040 | 0 | rescue 34/34 steps, 30 tools; root 6/6 steps, 7 tools | no captured verifier execution | 984,154 |
| 23 | `78332cb0` | present | 17 (16+1) | 768,780,822 | 3 | repair 4/4 steps, 4 tools; rescue 4/4 steps, 4 tools; root 6/6 steps, 9 tools | 3 shape failures; SyntaxError; failed | 215,645 |
| 24 | `58f5dbd5` | present | 18 (17+1) | 701,711,956 | 3 | repair 8/7 steps, 8 tools; rescue 2/2 steps, 2 tools; root 6/6 steps, 10 tools | 3 shape failures; failed | 289,216 |
| 25 | `35ab12c3` | present | 6 (5+1) | 858 | 3 | root(alias) 6/5 steps, 8 tools | no captured verifier execution | 108,273 |
| 26 | `4c3d4a41` | present | 16 (15+1) | 1019,1031,1034 | 1 | repair 2/1 steps, 1 tools; rescue 6/6 steps, 7 tools; root 6/6 steps, 7 tools | acc 0.9688, 0.9688; failed | 175,682 |
| 27 | `c4d067a0` | present | 13 (13+0) | 853,870,874 | 2 | repair 2/1 steps, 1 tools; rescue 3/3 steps, 3 tools; root 6/6 steps, 10 tools | acc 0.9168, 0.9263, 0.9660; failed | 140,562 |
| 28 | `7b0280bc` | present | 18 (18+0) | 915,946,980 | 2 | repair 4/3 steps, 3 tools; rescue 6/6 steps, 6 tools; root 6/6 steps, 8 tools | acc 0.9167, 0.9289, 0.9250; failed | 272,311 |
| 29 | `f931b4a8` | present | 13 (13+0) | 967,977,984 | 3 | repair 4/3 steps, 3 tools; rescue 1/1 steps, 1 tools; root 6/6 steps, 10 tools | acc 0.0000; 4 shape failures; failed | 109,866 |
| 30 | `6ffbe589` | missing | 0 (0+0) | — | 0 | no copied trace | no captured verifier execution | 0 |

The complete per-task HTTP rows, trace file hashes, stage summaries, training output hashes, and source-receipt hashes are in the machine-readable coverage receipt.

## Training feedback detail

| Task | Direct captured verifier result |
|---|---|
| `31f7f899` | accuracies 0.7347; no pass marker. |
| `446ef5d2` | accuracies 0.4875, 0.6200; no pass marker. |
| `da515329` | 3 shape mismatches; no pass marker. |
| `45a5af55` | accuracies 0.9941, 0.9931; no pass marker. |
| `7b5033c1` | No `python3 tests.py` execution appears in the deduplicated event trace. |
| `271d71e2` | accuracies 0.6875, 0.6090, 0.6528; exception NameError; no pass marker. |
| `89565ca0` | No `python3 tests.py` execution appears in the deduplicated event trace. |
| `78332cb0` | 3 shape mismatches; one SyntaxError; no pass marker. |
| `58f5dbd5` | 3 shape mismatches; no pass marker. |
| `35ab12c3` | No `python3 tests.py` execution appears in the deduplicated event trace. |
| `4c3d4a41` | accuracies 0.9688, 0.9688; no pass marker. |
| `c4d067a0` | accuracies 0.9168, 0.9263, 0.9660; no pass marker. |
| `7b0280bc` | accuracies 0.9167, 0.9289, 0.9250; no pass marker. |
| `f931b4a8` | accuracies 0.0000; 4 shape mismatches; no pass marker. |
| `6ffbe589` | No `python3 tests.py` execution appears in the deduplicated event trace. |

Accuracy values and shape dimensions above come only from the supplied training-pair verifier output. No query gold label or hidden test output was used.

## Fixes with falsifiable checks

| Issue | Fix | Acceptance evidence |
|---|---|---|
| Absolute host-path probes | Canonicalize agent paths to `/workspace` before dispatch, or reject/rewrite known host prefixes while retaining the requested relative path. | In a matched replay, zero policy-blocked absolute-path calls across root stages; first workspace inspection completes without extra fallback turns. |
| Isolated metadata/dependency retries | Prewarm model metadata and required packages, or disable network metadata/dependency fetches in the isolated worker. | Zero `models.dev`/npm connection failures in `opencode.log`; compare startup latency and completed-turn count under the same task order. |
| Systemd queue-inclusive lifetime | Set the unit lifetime from actual run start or subtract predecessor queue time; preserve the external 3,600-second cutoff separately. | `BUDGET_RESULT.status=complete`, `controller_terminated_before_run_budget_cutoff=false`, and `score_comparison_valid=true` before interpreting any score. |
| Rescue watchdog | Keep the latest candidate, require a bounded verifier attempt, and impose a finite rescue step/time budget. | Under a full-hour matched rerun, no repeated rescue signature; report rescue calls/tokens and completion separately. |
| Prompt contract contradiction | Make the user task contract say explicitly that only training inputs may be read/executed and test inputs remain prompt-only, then preserve the same stripped system filter. | Initial task messages contain no contradictory read-all-tests wording; compare training verification and completion against the current stripped arm. |
| Capture gaps | Treat partial bodies and missing result records as first-class incomplete turns and retain sequence-level hashes. | No incomplete row is counted as a completed turn or successful result; replay can reconcile every request directory. |

## Limits and interpretation

- The systemd failure happened before the owned 3,600-second run budget. This audit makes no claim about a full-hour score effect or prompt ablation winner.
- The missing `6ffbe589` scratch tree leaves its trajectory unavailable locally; the HTTP archive has no confidently mapped row for it.
- HTTP usage, reasoning/content character counts, durations, and tool-call counts are trace accounting. Partial or missing tails make affected values lower bounds; concurrent request sums are not wall-clock elapsed time.
- The local records checkpoint is retained only as metadata and is explicitly compared with direct traces where they disagree. It is not used as hidden-label evidence.

Source receipt hashes are recorded under `sources.source_file_sha256` in the [coverage receipt](opencode_trace_audit_stripped_last15_20260913.coverage.json). The HTTP manifest SHA is `fd6e710256664e01d1e0cba19c83dccad7efa6294adc97d97d58e78a5c712951`; the frozen plan SHA is `c84f16b813fb8ba2681a7f12c149cf87a2d3ecd58222514020ae417351a01c52`.

