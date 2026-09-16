# Trace audit: stripped prompt repeat, last 15 trajectories

Run: `opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1`  
Generated: `2026-09-13`  
Model/runtime: `qwen38-nvfp4`

This audit covers positions 16–30 from the frozen `PLAN.json`. It reads the immutable HTTP archive sequentially and every available copied stage trace, deduplicating exact byte-identical event payloads. It does not read query gold labels, predictions, or score files. The machine-readable [coverage receipt](opencode_trace_audit_stripped_repeat_last15_20260914.coverage.json) preserves request ranges, hashes, stage summaries, and explicit gaps.

The run stopped at an infrastructure budget boundary: `status=budget_censored`, reason `external_startup_inclusive_budget_cutoff`, actual elapsed `3603.9624693393707` seconds, natural completion `False`. This is trajectory evidence from a censored run, not a full-hour prompt or score conclusion.

## Scope and provenance

Frozen task order: `31f7f899, 446ef5d2, da515329, 45a5af55, 7b5033c1, 271d71e2, 89565ca0, 78332cb0, 58f5dbd5, 35ab12c3, 4c3d4a41, c4d067a0, 7b0280bc, f931b4a8, 6ffbe589`.

Remote scratch source: `ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1/text/pilot/scratch`. The local read-only copy is `/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1_capture_archive/scratch_last15`. 13 of 15 assigned trees are present; absent trees have no copied trajectory and are recorded as missing. Exact event aliases are hashed once, with occurrence links retained.

## HTTP and prompt inventory

The immutable archive contains **1612 request directories** (7951 files, 409,037,899 bytes). Integrity reports 1542 complete result-backed responses, 70 incomplete rows with an observed response prefix, and 11 missing `result.json` receipts (the missing-result rows may overlap the prefix count); its issue list is empty. Assigned task correlation covers 255 rows; unmatched session rows are retained in the receipt.

The filtered model-facing requests carry original system SHA-256 values `25e95341010ef33403515cd8486fa09273b641a1124019c267093e4368bf0999, 57979a79cda657cbc9ff714fca2749356dfa07ed2d901bc6b5310e7c7464341b, d420da907e55f5abbfe476e4e11fc2542da3906f648b59ac0c7b6a8cae019826` and forwarded system SHA-256 values `0174162db4921f3669caec91e73f3343666561d0cde0d01558e6b42350488e44, 9346d9789d01249331e56b93d7836f183c7185fa817a4c85e990d695f29d46ca, dc395afa801265588da2e2ccd0145240f287abb736d48a1350f755021a94896a`, with removal counts `[1022, 1023]`. Forwarded system lengths are `[169, 630, 824, 870, 8527]` characters; original lengths are `[169, 630, 1846, 1893, 9550]`. The receipt retains every request hash, duration, usage object, finish reason, response prefix hash, and prompt system length. Partial and missing rows are never counted as complete model turns.

## Findings

**1. The run is budget-censored.** The controller recorded a SIGTERM at the external startup-inclusive cutoff and no natural completion. Any late trace or host metadata remains partial and cannot establish a prompt effect.

**2. Progress is uneven and verifier feedback is often absent or failing.** Across the deduplicated event payloads there are 818 event records, 265 tool calls, 6 captured `python3 tests.py` commands, 27 tool errors, and 11 write/edit events. The direct verifier excerpts in the receipt are training-only failure/exception evidence; no query labels were read.

The `tests.py` counts describe only verifier commands invoked inside the agent trajectories. The evaluator can execute a final solver host-side after the agent stops; this audit intentionally did not read retained records or score fields, so missing agent-side calls or `solver_done.json` markers do not establish that host-side final training validation failed.

**3. Rescue and repair stages consume material budget.** Stage roles are retained per file, with exact aliases collapsed. Tasks with repeated tool signatures, no-write rescue, or unclosed stage tails are explicitly marked in each `event_aggregate`; these are actionable controller findings only where the trace shows no candidate change or repeated verifier output.

The strongest exact repeated tool signatures in this tail are `35ab12c3` (four identical tool input/output signatures in its no-write rescue) and `58f5dbd5` (three); `446ef5d2`, `da515329`, and `271d71e2` have shorter repeated signatures or repair tails. The repeat therefore reproduces the same family of stalled diagnosis seen in the prior short and legacy audits, but its captured slices are shorter than the prior short-tail examples (`446ef5d2` 142 identical calls, `31f7f899` 80, `58f5dbd5` 26, `7b0280bc` 16). This is a mechanism comparison, not a claim that the prompt caused the loop.

The legacy-repeat audit found the same infinite/zero rescue configuration driving `446ef5d2`, `89565ca0`, and `7b0280bc`, including 32, 39, and 9 repeated analysis signatures respectively. The present repeat shifts the clearest captured repeats to `35ab12c3` and `58f5dbd5`, while still showing 42 and 33 rescue steps. Across these audits, unchanged analysis plus absent verifier/write transitions is the stable mechanism; the exact task mix and capture cutoff determine which task dominates cost.

Discovery is useful but inconsistent: root traces commonly inspect `/workspace` and the supplied training harness before a write; some tasks enter repair or rescue without an agent-side verifier call. Late writes are retained with exact event order and final `solver.py` hash in the receipt. A missing agent-side verifier is reported as an evidence gap; host-side final validation remains outside this audit scope.

**4. Runtime metadata and path behavior are separate overhead.** Copied OpenCode logs contain 31 `models.dev` fetch failures, 22 background dependency-install failures, and 22 `ECONNREFUSED` mentions; event traces contain 28 policy/path error lines. These counts are evidence of runner cost and policy friction, not ARC-task difficulty or hidden performance.

**5. Capture tails and scratch omissions remain audit gaps.** The archive has 70 incomplete rows with response prefixes and 11 missing result receipts; 2 assigned trees are absent. The report does not infer unknown response tails or missing trajectories.

## Per-task matrix

| Order | Task | Scratch | HTTP rows | Complete/partial | Unique stages | Verifier evidence | Event token units |
|---:|---|---|---:|---|---|---|---:|
| 16 | `31f7f899` | present | 12 | 10 complete, 2 partial/missing | no_write_rescue 4/4 steps, 6 tools; solver 6/6 steps, 6 tools | 0 verifier calls; no captured python3 tests.py execution | 140,834 |
| 17 | `446ef5d2` | present | 25 | 22 complete, 3 partial/missing | first_candidate_thinking_repair 15/14 steps, 19 tools; no_write_rescue 2/2 steps, 2 tools; solver 6/6 steps, 9 tools | 1 verifier calls; Traceback (most recent call last):   File "/workspace/tests.py", line 9, in <module>     from solver import transform   File "/workspace/solver.py", line 140 | 463,865 |
| 18 | `da515329` | present | 26 | 23 complete, 3 partial/missing | first_candidate_thinking_repair 17/16 steps, 17 tools; no_write_rescue 1/1 steps, 1 tools; solver 6/6 steps, 10 tools | 1 verifier calls; Traceback (most recent call last):   File "/workspace/tests.py", line 9, in <module>     from solver import transform   File "/workspace/solver.py", line 36 | 393,861 |
| 19 | `45a5af55` | present | 11 | 9 complete, 2 partial/missing | first_candidate_thinking_repair 2/2 steps, 2 tools; no_write_rescue 1/1 steps, 1 tools; solver 6/6 steps, 12 tools | 1 verifier calls; FAILED on training pairs (training labels only): training pair 0: MISMATCH matched=579/676 accuracy=0.8565 first_differences=[row,column,expected,actual][[12, 14, 1, 2], [12, 15, 1 | 111,930 |
| 20 | `7b5033c1` | present | 9 | 7 complete, 2 partial/missing | no_write_rescue 1/1 steps, 1 tools; solver 6/6 steps, 11 tools | 0 verifier calls; no captured python3 tests.py execution | 85,452 |
| 21 | `271d71e2` | present | 15 | 12 complete, 3 partial/missing | first_candidate_thinking_repair 2/2 steps, 1 tools; no_write_rescue 4/4 steps, 5 tools; solver 6/6 steps, 9 tools | 1 verifier calls; FAILED on training pairs (training labels only): training pair 0: MISMATCH matched=44/64 accuracy=0.6875 first_differences=[row,column,expected,actual][[2, 0, 0, 9], [2, 1, 0, 9],  | 232,877 |
| 22 | `89565ca0` | present | 23 | 20 complete, 3 partial/missing | first_candidate_thinking_repair 13/12 steps, 10 tools; no_write_rescue 2/2 steps, 2 tools; solver 6/6 steps, 8 tools | 1 verifier calls; FAILED on training pairs (training labels only): training pair 0: MISMATCH matched=5/12 accuracy=0.4167 first_differences=[row,column,expected,actual][[0, 1, 5, 1], [1, 0, 3, 2], [ | 440,603 |
| 23 | `78332cb0` | present | 13 | 11 complete, 2 partial/missing | first_candidate_thinking_repair 4/3 steps, 3 tools; no_write_rescue 2/2 steps, 2 tools; solver 6/6 steps, 10 tools | 1 verifier calls; FAILED on training pairs (training labels only): training pair 0: SHAPE expected=[23, 5] actual=[11, 11] training pair 1: SHAPE expected=[5, 17] actual=[17, 5] training pair 2: SHA | 177,785 |
| 24 | `58f5dbd5` | present | 41 | 39 complete, 2 partial/missing | no_write_rescue 33/33 steps, 32 tools; solver 6/6 steps, 5 tools | 0 verifier calls; no captured python3 tests.py execution | 872,714 |
| 25 | `35ab12c3` | present | 49 | 48 complete, 1 partial/missing | no_write_rescue 42/42 steps, 40 tools; solver 6/6 steps, 9 tools | 0 verifier calls; no captured python3 tests.py execution | 1,151,100 |
| 26 | `4c3d4a41` | present | 8 | 6 complete, 2 partial/missing | no_write_rescue 0/0 steps, 0 tools; solver 6/6 steps, 7 tools | 0 verifier calls; no captured python3 tests.py execution | 105,209 |
| 27 | `c4d067a0` | present | 17 | 15 complete, 2 partial/missing | no_write_rescue 9/9 steps, 10 tools; solver 6/6 steps, 8 tools | 0 verifier calls; no captured python3 tests.py execution | 251,384 |
| 28 | `7b0280bc` | present | 6 | 5 complete, 1 partial/missing | opencode 6/5 steps, 7 tools | 0 verifier calls; no captured python3 tests.py execution | 40,724 |
| 29 | `f931b4a8` | missing | 0 | 0 complete, 0 partial/missing | — | 0 verifier calls; no captured python3 tests.py execution | 0 |
| 30 | `6ffbe589` | missing | 0 | 0 complete, 0 partial/missing | — | 0 verifier calls; no captured python3 tests.py execution | 0 |

## Falsifiable fixes

1. Bound rescue by elapsed time, steps, and repeated `(candidate_hash, verifier_output_hash)`; require a changed candidate or new verifier state before another iteration. Acceptance: replay the largest no-progress trace and observe a bounded terminal reason with the last candidate retained.
2. Canonicalize workspace paths to `/workspace` and prewarm/disable offline model/package metadata calls. Acceptance: matched replay has zero blocked absolute-path probes and zero `ECONNREFUSED` metadata retries.
3. Separate queue, generation, and external cutoff clocks. Acceptance: the next run records natural completion or a distinct budget receipt before any score comparison.
4. Make scratch persistence atomic and require the expected task-ID set in the terminal receipt. Acceptance: absent trees fail auditability rather than silently disappearing.
5. Preserve every response prefix and missing-result row as incomplete. Acceptance: all request directories reconcile by sequence without treating an incomplete tail as a finished turn.

## Limits

Token and duration sums are trace accounting across concurrent sessions; partial tails make them lower bounds. The receipt preserves hashes and bounded verifier excerpts rather than copying hidden labels or predictions.

Report: `/home/jcole75/arc2026/docs/experiments/opencode_trace_audit_stripped_repeat_last15_20260914.md`  
Coverage: `/home/jcole75/arc2026/docs/experiments/opencode_trace_audit_stripped_repeat_last15_20260914.coverage.json`  
Capture integrity: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1_capture_archive/CAPTURE_INTEGRITY.json`  
Capture manifest: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1_capture_archive/HTTP_CAPTURE_SHA256_MANIFEST.json`
