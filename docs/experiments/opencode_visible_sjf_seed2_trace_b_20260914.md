# Seed-2 visible-SJF trace audit: lexicographic tail

This is a bounded, read-only audit of the lexicographically last 15 task IDs from the frozen 30-task panel. It is disjoint from the visible-SJF first-tail audit and does not make a score, hidden-test, or promotion claim.

The run is `opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1`. The selected IDs, in lexicographic order, are:

`71e489b6`, `7666fa5d`, `78332cb0`, `7b0280bc`, `7b5033c1`, `80a900e0`, `89565ca0`, `8b7bacbf`, `a395ee82`, `c4d067a0`, `c7f57c3e`, `cbebaa4b`, `d35bdbdc`, `da515329`, `f931b4a8`

The machine-readable receipt is `/home/jcole75/arc2026/docs/experiments/opencode_visible_sjf_seed2_trace_b_20260914.coverage.json`. It retains per-request hashes, forwarded-request hashes, observed response hashes, per-event-file hashes, sequential SQLite row digests, reasoning chunk hashes, helper lifecycle hashes, generated-code hashes, and reduced host training checks.

## Frozen provenance and label boundary

| Field | Value |
|---|---|
| Model | Qwen3.8-27B NVFP4 (`qwen38-nvfp4`) |
| Context / output limits | 65536 / 32768 tokens |
| Concurrency / policy | c15 / visible-size SJF |
| Model seed / task-order seed | 20260911 / 20260912 |
| Challenge SHA-256 | `c7a1b2cf1fd892f1005de789a5e36a2e902f3314cb886fb37f2400b3fc8e14f2` |
| Frozen plan SHA-256 | `2524b41e97a9c68eb61776b113b70a22c7c15081969ae82877cd8433a9aa10ff` |
| External budget | 3600.0 seconds |

The audit read training-side reasoning and agent-issued training checks only. Query gold labels, query predictions, query scores, and solver-feedback bodies were not read. No remote, source, active, or archived run state was modified.

The terminal run is budget-censored: `actual_elapsed_seconds=3603.4959468841553`, `reason=external_startup_inclusive_budget_cutoff`, `natural_completion=False`, and `terminal_marker_observed=True`. This report therefore describes trace coverage and final-source state only.

## Archive integrity and SQLite handling

The read-only capture archive is `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1_capture_archive`. The archive-wide missing IDs are `62593bfd, 8b7bacbf, c4d067a0`. The assigned tail contains `8b7bacbf, c4d067a0`; `62593bfd` is the third archive-wide missing ID and lies in the disjoint first lexicographic tail. These are censored never-admitted artifact gaps, not failed or unsolvable tasks.

| Manifest | Bytes covered | Manifest SHA-256 |
|---|---:|---|
| HTTP capture | 5948 files / 291441269 bytes | `24ab92e801e369c75cedfd99fecd0e34fc9f604d7a664e1c3d564b2f33764a7c` |
| Scratch archive | 328 selected files / 15353499 bytes | `a912615e8e1697aa32e272d3e568cd53450218d11c9e156f864926371bafc434` |
| SQLite archive | 39 selected files / 82490928 bytes | `1b55b5c692740960f05f468959c6f998abafdb23b0eca1e7f3e9fc818eacbeb5` |

The sealed `opencode.db`, `opencode.db-wal`, and `opencode.db-shm` files were never opened in place, including read-only mode. Each present selected triple was hash checked against the sealed manifest, copied to a disposable writable temporary directory, queried in deterministic order, integrity checked, and discarded. Missing-task placeholders performed no SQLite access. The receipt records the source hashes and copy policy.

The scratch inventory excludes runtime home/cache/config and other excluded recursive directories; the separate SQLite archive supplies the `.local` database triples. This is an archive-scope limit, not evidence that excluded paths were empty.

## Joined HTTP coverage and truncation boundary

All `1490` archived HTTP request directories were read sequentially. Rows were joined to the selected tail by exact persisted root session ID and by exact helper prompt hash from `rlm_calls.jsonl`. The selected tail has `1030` joined rows: `1030` root and `0` helper. Of these, `1002` have complete result bodies, `20` have only observed response prefixes, and `8` have no result receipt. Prefixes are never treated as complete turns.

Request body, forwarded request body, result, and response content are represented by hashes and bounded metadata in the coverage receipt. Partial prefixes and missing result receipts remain explicit gaps.

## Sequential trace totals

Across the `15` selected task slots, the audit read `1214` persisted messages, `3842` persisted parts, `3631` deduplicated event rows, `995928` reasoning bytes, `981` event-derived tool calls, and `118` observed writes/edits. The event pass found `31` unique event contents across `44` occurrences.

| Task | Artifacts | HTTP complete / partial / missing | Events | Reasoning parts / bytes | Direct model tests | Host final rows | Final solver bytes / SHA-256 |
|---|---|---:|---:|---:|---:|---:|---|
| `71e489b6` | scratch+SQLite | 43 / 2 / 1 | 169 | 13 / 118797 | 1 | 0 | 1946 / `29455e943e62a24a` |
| `7666fa5d` | scratch+SQLite | 124 / 0 / 1 | 480 | 6 / 60281 | 0 | 0 | 212 / `aac52ca38db07660` |
| `78332cb0` | scratch+SQLite | 8 / 2 / 0 | 35 | 5 / 141100 | 0 | 2 | 2198 / `5a70ddc94fba278f` |
| `7b0280bc` | scratch+SQLite | 39 / 1 / 1 | 139 | 5 / 60044 | 0 | 0 | 212 / `aac52ca38db07660` |
| `7b5033c1` | scratch+SQLite | 5 / 1 / 0 | 20 | 5 / 7116 | 0 | 1 | 1197 / `a8c3f2a48c68daac` |
| `80a900e0` | scratch+SQLite | 12 / 3 / 0 | 44 | 7 / 111810 | 1 | 1 | 4848 / `27d32a0425e05431` |
| `89565ca0` | scratch+SQLite | 14 / 2 / 1 | 49 | 12 / 110605 | 1 | 0 | 2705 / `a1ecfd978f18b894` |
| `8b7bacbf` | missing scratch/SQLite; censored never-admitted artifact | 0 / 0 / 0 | — | — | no artifact | 0 | — |
| `a395ee82` | scratch+SQLite | 17 / 2 / 1 | 61 | 15 / 75728 | 1 | 0 | 1329 / `be6611550e72c7b0` |
| `c4d067a0` | missing scratch/SQLite; censored never-admitted artifact | 0 / 0 / 0 | — | — | no artifact | 0 | — |
| `c7f57c3e` | scratch+SQLite | 174 / 1 / 1 | 697 | 5 / 72168 | 0 | 0 | 212 / `aac52ca38db07660` |
| `cbebaa4b` | scratch+SQLite | 20 / 1 / 1 | 76 | 7 / 56688 | 0 | 0 | 3301 / `30504d281e039ecd` |
| `d35bdbdc` | scratch+SQLite | 9 / 3 / 0 | 32 | 7 / 91039 | 1 | 3 | 3008 / `693eadbac23343cd` |
| `da515329` | scratch+SQLite | 353 / 1 / 0 | 1091 | 6 / 40275 | 0 | 0 | 212 / `aac52ca38db07660` |
| `f931b4a8` | scratch+SQLite | 184 / 1 / 1 | 738 | 5 / 50277 | 0 | 0 | 212 / `aac52ca38db07660` |

## Model-facing tests versus host final checks

Direct `tests.py` calls are model-facing training-only diagnostics retained from event and persisted tool rows. Host final checks are separate harness metadata from `records.json`; their booleans and generated-source hashes are retained with prediction, label, score, and feedback-body fields omitted. A host `training_verified` flag is not substituted for a saved model-facing verifier output.

The selected tail may contain host-side final rows without a captured direct test, and direct test failures do not by themselves describe query behavior. The coverage receipt preserves both layers independently.

## Censoring and scope limits

Archive manifests report three never-admitted IDs overall: `62593bfd, 8b7bacbf, c4d067a0`. Two are in this tail (`8b7bacbf, c4d067a0`); the remaining `62593bfd` is outside this assigned tail. Missing scratch, SQLite, and completed records are therefore recorded as censoring at the visible-SJF budget cutoff.

Incomplete HTTP responses, absent result receipts, unclosed event steps, missing `solver_done.json`, duplicate event-file content, and excluded runtime directories remain explicit evidence gaps. No promotion, solver-quality, score, or completion claim follows from this audit.

Report: `/home/jcole75/arc2026/docs/experiments/opencode_visible_sjf_seed2_trace_b_20260914.md`  
Coverage: `/home/jcole75/arc2026/docs/experiments/opencode_visible_sjf_seed2_trace_b_20260914.coverage.json`
