# Visible-SJF seed-2 OpenCode trace audit — assigned lexicographic first 15

This is a bounded, read-only audit of the lexicographically first 15 IDs from the frozen 30-task panel: `135a2760, 136b0064, 247ef758, 269e22fb, 271d71e2, 31f7f899, 35ab12c3, 38007db0, 446ef5d2, 45a5af55, 4c3d4a41, 53fb4810, 58f5dbd5, 62593bfd, 6ffbe589`. It does not make a score, hidden-test, or promotion claim.

The run is `budget_censored` with `natural_completion=False`, `completed_marker_observed=False`, and `3603.4959468841553` startup-inclusive seconds against a 3,600-second cutoff. The missing assigned tree is `62593bfd`, which is position 14 of this lexicographic audit but rank 30 in the frozen visible-SJF order; its absent scratch, SQLite, and completed record are recorded as a censored never-admitted artifact gap, not a failed task.

## Frozen scope and provenance

- Run: `opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1`; model Qwen3.8-27B NVFP4 (`qwen38-nvfp4`), root context 65,536, output limit 32,768, concurrency 15, `qwen27_nonthinking_matched`, solver-tool-first, visible-size SJF.
- Panel: `disjoint_public_eval30_seed20260912`; task-order seed `20260912`; challenge SHA-256 `c7a1b2cf1fd892f1005de789a5e36a2e902f3314cb886fb37f2400b3fc8e14f2`; plan SHA-256 `2524b41e97a9c68eb61776b113b70a22c7c15081969ae82877cd8433a9aa10ff`.
- Archive resolution receipt: `/home/jcole75/arc2026/docs/experiments/opencode_visible_sjf_seed2_trace_archive_20260914.md`; the visible-size row and its missing-task statement resolve this run and archive family.
- Assigned visible-SJF ranks from the frozen plan: `4c3d4a41=r4, 136b0064=r5, 31f7f899=r7, 247ef758=r9, 271d71e2=r10, 53fb4810=r11, 446ef5d2=r12, 45a5af55=r13, 135a2760=r14, 6ffbe589=r15, 58f5dbd5=r16, 35ab12c3=r19, 38007db0=r22, 269e22fb=r24, 62593bfd=r30`.
- HTTP archive: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1_capture_archive/http_capture`; manifest SHA-256 `24ab92e801e369c75cedfd99fecd0e34fc9f604d7a664e1c3d564b2f33764a7c`.
- Scratch archive: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1_capture_archive/scratch_all30`; manifest SHA-256 `a912615e8e1697aa32e272d3e568cd53450218d11c9e156f864926371bafc434`.
- SQLite archive: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1_capture_archive/sqlite_all30`; manifest SHA-256 `1b55b5c692740960f05f468959c6f998abafdb23b0eca1e7f3e9fc818eacbeb5`.

The sealed SQLite archive was never opened. For each of the 14 present assigned DB sets, the DB, `-wal`, and `-shm` files were copied to a writable disposable temporary directory, hash checked against the sealed manifest before SQLite access, checked with `PRAGMA integrity_check`, and queried there. The temporary copies were disposed after extraction. This avoids the sidecar mutation risk documented in `opencode_sqlite_archive_recovery_20260914.md`.

HTTP rows below are joined by exact root `x-session-id` to event/SQLite sessions. The one assigned helper journal is joined by its recorded start time to Python-urllib request metadata. Request, forwarded-request, response, and result hashes come from the sealed HTTP manifest and result receipts; raw prompt/response payloads are not copied into this report. Partial prefixes and missing `result.json` rows remain explicit gaps.

The audit read `459` assigned root HTTP rows and `1` assigned helper rows. Among them, `426` have complete responses, `29` retain incomplete prefixes, and `5` have no result receipt. The global capture has `1490` request directories and `5948` files.

## Per-task coverage

`S/F/T` counts step starts, step finishes, and tool calls after exact byte-identical event-file deduplication. Direct tests are model-facing `tests.py` calls over training labels only. Host checks are harness metadata from `records.json` and are reported separately; a host `training_verified` flag is not substituted for a saved model-facing verifier output.

| task | artifacts | HTTP | S/F/T | reasoning chars | writes/edits | model-facing tests | final solver | host final check |
|---|---|---:|---:|---:|---:|---|---|---|
| `135a2760` | scratch+SQLite | 20 (17/2/1) | 18/17/21 | 233401 | 5 | none captured | 3715 B `fd87138ece31` | no row |
| `136b0064` | scratch+SQLite | 15 (12/3/0) | 12/12/14 | 74949 | 4 | training_fail=1 | 1852 B `44b13ccc683e` | 1 rows; verified=1 |
| `247ef758` | scratch+SQLite | 22 (19/3/0) | 19/19/23 | 70779 | 5 | training_fail=2 | 3421 B `7719ca57151e` | 2 rows; verified=2 |
| `269e22fb` | scratch+SQLite | 114 (112/1/1) | 112/112/108 | 12620 | 2 | none captured | 212 B `aac52ca38db0` stub | no row |
| `271d71e2` | scratch+SQLite | 27 (24/2/1) | 25/24/24 | 302439 | 5 | training_fail=2 | 5473 B `fa578c2ee03b` | no row |
| `31f7f899` | scratch+SQLite | 13 (11/2/0) | 11/11/12 | 57145 | 3 | none captured | 1931 B `0c4d032a5892` | 1 rows; verified=1 |
| `35ab12c3` | scratch+SQLite | 71 (70/1/0) | 70/69/72 | 67335 | 2 | none captured | 212 B `aac52ca38db0` stub | no row |
| `38007db0` | scratch+SQLite | 10 (9/1/0) | 9/9/12 | 63645 | 5 | training_fail=1 | 2152 B `8dafaab4bd21` | 2 rows; verified=2 |
| `446ef5d2` | scratch+SQLite | 53 (50/2/1) | 51/50/49 | 206546 | 4 | none captured | 2436 B `db7becdd7405` | no row |
| `45a5af55` | scratch+SQLite | 7 (6/1/0) | 6/6/9 | 14349 | 2 | none captured | 1319 B `6e6295d5f217` | 1 rows; verified=1 |
| `4c3d4a41` | scratch+SQLite | 26 (23/3/0) | 23/23/27 | 141567 | 6 | none captured | 2319 B `a4813c0e4c64` | 2 rows; verified=2 |
| `53fb4810` | scratch+SQLite | 33 (29/4/0) | 29/29/32 | 138064 | 9 | training_result_unclear=1 | 5384 B `8f36b4bec0e5` | 1 rows; verified=1 |
| `58f5dbd5` | scratch+SQLite | 20 (17/3/0) | 17/17/19 | 58429 | 4 | training_fail=1 | 2948 B `4fb691802385` | 1 rows; verified=1 |
| `62593bfd` | missing scratch/SQLite; censored never-admitted artifact | 0 | — | — | — | no artifact | — | no record |
| `6ffbe589` | scratch+SQLite | 29 (27/1/1) | 28/27/30 | 218998 | 5 | training_fail=2 | 3590 B `67d786e268c0` | no row |

## Evidence findings

- Scratch and SQLite coverage is `14/15`; the only assigned missing artifact is `62593bfd`. The coverage JSON retains the exact scratch file inventory and the three-file SQLite manifest entries for each present task.
- Event files are retained at every occurrence and parsed once per unique content hash. Persisted SQLite message/part rows retain chronological raw hashes; reasoning and text parts retain character counts and text hashes, while tool parts retain input/output/call-signature hashes. Distinct call IDs are not collapsed merely because payloads match.
- Generated code is represented by every observed solver write/edit hash plus the final `solver.py` byte/hash/syntax record. A final implemented source file is persistence evidence only; `solver_done.json` and a post-write model-facing verifier pass are separate conditions.
- Direct model-facing tests contain training-only diagnostics. Host final checks, where present, are harness records extracted without prediction or score fields. This distinction matters because host `training_verified` can be true even when the saved model-facing event trace contains a failed or absent `tests.py` result.
- Helper evidence is present only where the assigned scratch tree contains `rlm_calls.jsonl`; its journal hashes, timeout/error metadata, and timestamp-linked HTTP rows are preserved in the coverage JSON. No helper content is treated as a solver result unless a saved response exists.
- Incomplete HTTP responses, absent result receipts, unclosed event steps, missing `solver_done.json`, and excluded runtime home/cache/config directories are audit gaps. They are not silently classified as successful or failed solves.

## Scope limits

The plan records `query_labels_deployed=false` and `query_outputs_on_remote=false`. This audit does not read query gold labels, prediction values, score files, or hidden-test outputs. It uses only training-pair verifier observations saved in model-facing traces and host training metadata with prediction/score fields omitted. No active run, server, bundle, task data, or prediction file was changed, and no promotion decision is made.

Report: `/home/jcole75/arc2026/docs/experiments/opencode_visible_sjf_seed2_trace_a_20260914.md`  
Coverage: `/home/jcole75/arc2026/docs/experiments/opencode_visible_sjf_seed2_trace_a_20260914.coverage.json`
