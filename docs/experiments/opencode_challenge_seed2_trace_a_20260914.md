# Trace audit: seed-2 challenge-order run, assigned group A

This is the bounded full trace audit for terminal run `opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1`. The scope is the lexicographically first 15 of the run's 30 task IDs: `135a2760, 136b0064, 247ef758, 269e22fb, 271d71e2, 31f7f899, 35ab12c3, 38007db0, 446ef5d2, 45a5af55, 4c3d4a41, 53fb4810, 58f5dbd5, 62593bfd, 6ffbe589`.

I read each available unique scratch event JSONL sequentially, then queried each persisted OpenCode SQLite DB only after copying its DB/WAL/SHM triple to a disposable writable temporary directory. I joined the exact root OpenCode session IDs to the sealed HTTP capture and retained request/response hashes, completion flags, missing-result captures, and incomplete-response tails. I did not read query gold labels or score files; host records were projected by metadata and their prediction arrays were omitted, with no scored outcome used as solver feedback.

## Evidence layers

- Scratch: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1_capture_archive/SCRATCH_SHA256_MANIFEST.json`, manifest SHA-256 `d3e89b039ecde982eb68e72a5c7f7dd2db99fc238d4a931d06f29155faa5e48b`; assigned files `53` occurrences, `38` unique contents, and `0` parse errors.
- SQLite: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1_capture_archive/SQLITE_SHA256_MANIFEST.json`, manifest SHA-256 `56d0771bad54f080c5c193764df90eacc11f6ba1c7f3429c75d5e874dbd27c13`; assigned DB/WAL/SHM files `45` and `76329312` bytes, with all assigned source hashes matching the sealed manifest. All queries used disposable copies; the sealed archive was never opened by SQLite.
- HTTP: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1_capture_archive/HTTP_CAPTURE_SHA256_MANIFEST.json`, manifest SHA-256 `c7c61a956587af16d8628918e09200ad66f91e7496a7fcda4c6c0ae76d59081b`; assigned joined requests `420`, complete `388`, incomplete `27`, and missing result receipts `5`.
- Host records are a separate layer: `/home/jcole75/arc2026/eval_out/opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1/text/pilot/records.json` SHA-256 `a7b9f823c754c7d4f4dc5100fc09da24a8ffaf28da860825a346062995c6c979`. `training_ok_final` is harness-side final execution metadata; it is not a model-facing test result.

## Per-task coverage

`HTTP` is total/complete/incomplete/missing-result. `S/F/T` is unique scratch step starts/finishes/tool calls after exact call-ID deduplication and byte-identical event alias handling. `M/R/C` is SQLite messages/reasoning characters/compaction-part count. Model tests are captured direct `tests.py` tool calls; host checks are final harness metadata.

| task | HTTP | S/F/T | M/R/C | solver.py | model-facing tests | host final checks |
|---|---:|---:|---:|---|---|---|
| `135a2760` | 14/12/2/0 | 12/12/14 | 21/143,223/2 | 4058 B, implemented, `2376592bf417` | training_fail; errors=TypeError | 1/1 training_ok_final |
| `136b0064` | 27/24/3/0 | 24/24/28 | 36/257,803/3 | 3727 B, implemented, `3ef017acb7ac` | training_fail; mismatch_pairs=3 | 1/1 training_ok_final |
| `247ef758` | 22/20/2/0 | 20/20/23 | 31/173,197/3 | 3968 B, implemented, `fd87a63c79dd` | training_fail; errors=IndexError, training_fail; mismatch_pairs=3 | 2/2 training_ok_final |
| `269e22fb` | 61/59/2/0 | 59/59/59 | 76/188,502/6 | 2739 B, implemented, `68233c63412c` | training_fail | 2/2 training_ok_final |
| `271d71e2` | 62/60/1/1 | 61/60/60 | 72/21,196/4 | 212 B, stub, `aac52ca38db0` | none | no row |
| `31f7f899` | 9/7/2/0 | 7/7/8 | 13/67,743/1 | 1872 B, implemented, `173e4978fad1` | none | 1/1 training_ok_final |
| `35ab12c3` | 17/14/2/1 | 15/14/15 | 22/100,773/1 | 3862 B, implemented, `1857ddf7025f` | training_fail; mismatch_pairs=3 | no row |
| `38007db0` | 15/12/3/0 | 12/12/14 | 18/22,447/0 | 1785 B, implemented, `90f44c9462b0` | training_fail; errors=KeyError, training_fail; errors=TypeError | 2/2 training_ok_final |
| `446ef5d2` | 22/21/1/0 | 21/20/18 | 32/195,260/3 | 7464 B, implemented, `e61d32c2ea3b` | unclassified, training_fail; errors=TypeError | 2/2 training_ok_final |
| `45a5af55` | 9/7/2/0 | 7/7/11 | 11/40,264/0 | 387 B, implemented, `9bde4a843983` | none | 1/1 training_ok_final |
| `4c3d4a41` | 32/31/0/1 | 31/31/34 | 39/55,966/2 | 212 B, stub, `aac52ca38db0` | none | no row |
| `53fb4810` | 10/8/2/0 | 8/8/10 | 15/68,703/2 | 3283 B, implemented, `3867347e3274` | none | 1/1 training_ok_final |
| `58f5dbd5` | 14/11/3/0 | 11/11/12 | 19/80,591/1 | 4004 B, implemented, `6c14dd471505` | training_fail | 1/1 training_ok_final |
| `62593bfd` | 100/97/2/1 | 98/97/92 | 123/118,352/10 | 1853 B, implemented, `91909f78f350` | training_fail; mismatch_pairs=1 | no row |
| `6ffbe589` | 6/5/0/1 | 6/5/8 | 7/8,225/0 | 212 B, stub, `aac52ca38db0` | none | no row |

## Findings

The assigned scratch layer contains 406 deduplicated tool calls, 12 direct model-facing training-test calls, 0 captured passes, and 11 captured failures. One additional test call has no complete verifier classification. 5 unmatched step starts remain, so those tails cannot be treated as completed model behavior.
The persisted SQLite layer contains 535 messages, 1695 parts, 38 compaction parts, and 1,542,245 reasoning characters across 175 reasoning parts. The chronological hashes in the JSON receipt prove that all available reasoning rows were consumed without embedding their text or task labels in this report.
Model-facing verifier output and host final checks diverge in several tasks: host `training_ok_final=true` appears after a model-facing failure in `135a2760`, `136b0064`, `247ef758`, `269e22fb`, `38007db0`, `446ef5d2`, and `58f5dbd5`; `31f7f899` and `45a5af55` have no captured model-facing test but do have a host final check. These are separate observations and are not merged into one verification claim.
The HTTP layer has 27 incomplete response captures and 5 missing result receipts in the joined scope. Unknown SSE tails are retained only by their captured prefix hashes and are explicitly unresolved.
All 15 joined sessions are root sessions, with zero persisted child/helper sessions, zero `llm_query`/`make_helper` tool parts, and zero helper calls in the host RLM metadata. No helper result was inferred from token totals or HTTP traffic.

## Gaps and limits

The run is externally budget-censored. A missing `solver_done.json`, an unmatched event tail, an incomplete HTTP response, or absent host row is evidence of capture/termination limits, not a score or unsolvability conclusion. Source hashes and training-only verifier statuses are preserved for review; no promotion or intervention was made from this audit.

## Evidence files

- Report: `/home/jcole75/arc2026/docs/experiments/opencode_challenge_seed2_trace_a_20260914.md`
- Coverage receipt: `/home/jcole75/arc2026/docs/experiments/opencode_challenge_seed2_trace_a_20260914.coverage.json`
- Archive: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1_capture_archive`

The report and receipt are additive local audit artifacts. No active run, model server, queue, bundle, archive, task data, or prediction file was changed.
