# Seed-2 challenge trace audit: lexicographic tail

This is a bounded trace audit of the lexicographically last 15 task IDs from the terminal seed-20260911 challenge-order run. It is disjoint from the other tail audit because the selection was computed from the frozen 30-task `PLAN.json`, then restricted to sorted positions 16–30.

The run is `opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1`. The archive and run identity were resolved from [the trace archive note](opencode_visible_sjf_seed2_trace_archive_20260914.md). The selected IDs, in lexicographic order, are:

`71e489b6`, `7666fa5d`, `78332cb0`, `7b0280bc`, `7b5033c1`, `80a900e0`, `89565ca0`, `8b7bacbf`, `a395ee82`, `c4d067a0`, `c7f57c3e`, `cbebaa4b`, `d35bdbdc`, `da515329`, `f931b4a8`.

The machine-readable receipt is [opencode_challenge_seed2_trace_b_20260914.coverage.json](opencode_challenge_seed2_trace_b_20260914.coverage.json). It contains the per-request hashes, per-event-file hashes, sequential SQLite rows, reasoning-part SHA-256 digests and 65,536-byte chunk hashes, helper prompt/reasoning hashes, generated-code hashes, and the reduced host-check records.

## Frozen provenance and label boundary

| Field | Value |
|---|---|
| Model | Qwen3.8-27B NVFP4 (`qwen38-nvfp4`) |
| Context / output limits | 65,536 / 32,768 tokens |
| Concurrency / policy | c15 / challenge order |
| Model seed / task-order seed | 20260911 / 20260912 |
| Challenge SHA-256 | `c7a1b2cf1fd892f1005de789a5e36a2e902f3314cb886fb37f2400b3fc8e14f2` |
| Frozen plan SHA-256 | `d02d16ae81bd6a67c2f2a8fb722256320fe06f75cd2cb6f340e40e7e3005b861` |
| External budget | 3,600 seconds |

The audit read training-side reasoning and agent-issued training checks only. The query gold labels, query predictions, query scores, and solver-feedback bodies were not read. No remote, source, or archived run state was modified.

The terminal run is budget-censored: `actual_elapsed_seconds=3603.6231982707977`, `reason=external_startup_inclusive_budget_cutoff`, `natural_completion=false`, and a terminal marker was observed. This audit therefore reports trace coverage and final-source state; it does not make a promotion, score, or completion claim.

The budget receipt was `/home/jcole75/arc2026/eval_out/opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1/BUDGET_RESULT.json`. Host-side final training booleans were reduced from `/home/jcole75/arc2026/eval_out/opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1/text/pilot/records.json`.

## Archive integrity and SQLite handling

The read-only capture archive is:

`/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1_capture_archive`

The archive manifests were retained as evidence:

| Manifest | Bytes covered | Manifest SHA-256 |
|---|---:|---|
| `HTTP_CAPTURE_SHA256_MANIFEST.json` | 4,956 files / 287,247,331 bytes | `c7c61a956587af16d8628918e09200ad66f91e7496a7fcda4c6c0ae76d59081b` |
| `SCRATCH_SHA256_MANIFEST.json` | all-30 scratch archive | `d3e89b039ecde982eb68e72a5c7f7dd2db99fc238d4a931d06f29155faa5e48b` |
| `SQLITE_SHA256_MANIFEST.json` | all-30 SQLite archive | `56d0771bad54f080c5c193764df90eacc11f6ba1c7f3429c75d5e874dbd27c13` |

For the selected tail, 339 scratch files totaling 17,671,622 bytes matched the scratch manifest, and 15 SQLite triples (45 source files) totaling 89,917,856 bytes matched the SQLite manifest. Fifty event-file occurrences reduced to 35 unique event-file contents after exact SHA-256 de-duplication.

The sealed `opencode.db`, `opencode.db-wal`, and `opencode.db-shm` files were never opened in place, including read-only mode. For each selected task, the exact three source files were copied to a disposable writable temporary directory, the copy was queried in deterministic order (`sessions`, then `messages` and `parts` by `time_created,id`; `events` by `aggregate_id,seq,id`), and the temporary copy was discarded. Every copied database returned SQLite integrity `ok`. The receipt records each source-triple hash and the copied-database policy.

The scratch inventory excludes `.home`, `.cache`, `.local`, `.config`, `.venv`, `.git`, `node_modules`, and `__pycache__`, while the separate SQLite archive supplies the `.local` database triples. This is an archive-scope limit, not evidence that excluded paths were empty.

## Joined HTTP coverage and truncation boundary

All 1,242 archived HTTP request directories were read sequentially. Rows were joined to this tail by the persisted root session ID and by exact helper prompt hashes from `rlm_calls.jsonl`. The selected tail has 820 joined rows: 817 root rows and 3 helper rows. Of these, 783 have complete result bodies, 29 have only observed response prefixes, and 8 have no result body. Prefixes are never treated as complete turns.

The assigned partial-prefix rows are listed below as `sequence:task:observed_response_bytes:SHA-256-prefix`. The full response SHA-256, request SHA-256, forwarded-system hashes, tool names, usage, and role metadata are in `http.all_rows` in the coverage receipt.

```text
75:cbebaa4b:65536:e8dea4afb9d9
79:cbebaa4b:2457:32916f780f93
116:8b7bacbf:65536:15baf8073f08
127:7666fa5d:65536:26f1a4479d0f
150:71e489b6:10571:269e80bc0e0b
162:c7f57c3e:4492:ab0ae1bddb6e
196:a395ee82:65536:594408f57f7f
215:a395ee82:65536:370126a1b329
256:80a900e0:2707:a07303333baa
319:71e489b6:458752:22d19e5b66b1
333:d35bdbdc:23357:5ee36f903bb9
343:d35bdbdc:2457:9abaa4ee15fb
373:71e489b6:458752:d737ebe82f42
385:a395ee82:65536:ca9a1f23d92a
435:8b7bacbf:393216:a56ae7b27b44
471:d35bdbdc:8002:a76b4b48248f
583:7b5033c1:3367:470373588bef
606:89565ca0:65536:e9f804e20fb7
619:89565ca0:2457:c150ef5a58e2
642:80a900e0:65536:792f35bacfb5
718:da515329:65536:6f2df02d7f8c
763:78332cb0:65536:03543155f9a6
773:78332cb0:2457:b1c383a816e2
793:78332cb0:10213:b387017d5e71
1060:da515329:65536:2bdcfd7dc03b
1073:da515329:1114112:2a7c69c30f19
1078:f931b4a8:65536:94effbdb39e9
1165:c4d067a0:65536:1735b8b0ede9
1236:71e489b6:52605:9b03b08b9f00
```

The assigned missing-result rows are:

```text
908:7b0280bc:2293760:de751956bf70
1206:cbebaa4b:262144:797b50257f73
1218:89565ca0:131072:59e9dfaf9505
1237:f931b4a8:0:e3b0c44298fc
1238:c4d067a0:0:e3b0c44298fc
1240:c7f57c3e:0:e3b0c44298fc
1241:7666fa5d:0:e3b0c44298fc
1242:8b7bacbf:0:e3b0c44298fc
```

Sequences 319 and 373 are the two partial helper rows for `71e489b6`; sequence 435 is the partial helper row for `8b7bacbf`. The helper traces timed out at about 90 seconds and have reasoning hashes but no helper content body. The remaining partial and missing rows are root requests. Rows outside this tail were scanned for archive accounting but are not included in the task findings below.

## Sequential trace totals

Across the 15 selected SQLite copies, the audit read 1,008 messages, 3,304 parts, 3,052 persisted event rows, 138 reasoning parts totaling 1,362,849 bytes, 777 persisted tool calls, and 32 writes/edits. The event pass found 35 unique event contents across 50 occurrences. It recorded seven `tests.py` calls and no classified tool-error records; `7b0280bc` does contain one invalid-tool-use record.

The final solver-source snapshots are hashes of the last observed source in each selected scratch workspace. Intermediate writes and edits, including their hashes, remain in the receipt.

| Task | HTTP complete / partial / missing | Events | Reasoning parts / bytes | Direct model tests | Host final rows | Final solver bytes / SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| `71e489b6` | 153 / 4 / 0 | 597 | 5 / 60,566 | 0 | 0 | 212 / `aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c` |
| `7666fa5d` | 163 / 1 / 1 | 649 | 6 / 54,091 | 0 | 0 | 212 / `aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c` |
| `78332cb0` | 11 / 3 / 0 | 41 | 8 / 51,291 | 1 failed | 2 | 2,032 / `13f97c182009d532cfe1c1a87f3972c573b3f422cd17d665de89a8c69cd47853` |
| `7b0280bc` | 3 / 0 / 1 | 14 | 4 / 797 | 0 | 0 | 212 / `aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c` |
| `7b5033c1` | 4 / 1 / 0 | 17 | 4 / 33,326 | 0 | 1 | 639 / `fb72c12ecd3f8e4a471a3f5873f8498af491acca66ca0a2bb28e4feadac710d2` |
| `80a900e0` | 21 / 2 / 0 | 74 | 17 / 184,169 | 1 failed | 1 | 4,204 / `585028918ddabe5abfd3101db5a4a9543efa1109b66f223d91dfaf948b50d0c1` |
| `89565ca0` | 21 / 2 / 1 | 82 | 18 / 112,954 | 0 | 0 | 4,643 / `5d4726d125258f10bc51c97f15edb7993f7dbc6db9ef93b6d9822b86f6e7f6b0` |
| `8b7bacbf` | 171 / 2 / 1 | 684 | 6 / 44,282 | 0 | 0 | 212 / `aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c` |
| `a395ee82` | 18 / 3 / 0 | 67 | 14 / 117,473 | 2 failed | 1 | 3,116 / `ef091892a2e2881658ad292c163d05fcd15a2e1e17b650b8fd8c75fdc8571150` |
| `c4d067a0` | 12 / 1 / 1 | 47 | 6 / 67,782 | 0 | 0 | 212 / `aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c` |
| `c7f57c3e` | 85 / 1 / 1 | 334 | 5 / 69,033 | 0 | 0 | 212 / `aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c` |
| `cbebaa4b` | 31 / 2 / 1 | 114 | 27 / 275,286 | 1 failed | 0 | 4,050 / `bbe71cd3483d2be55e8d60f1ee3e8dadf5db680d192ce17ecd0c63028ea53d1e` |
| `d35bdbdc` | 8 / 3 / 0 | 30 | 6 / 181,928 | 0 | 3 | 3,156 / `b93a84b003fcd6a9152ab94d5dabfe60e9e6f7000b81def6695d41a5cb7659fd` |
| `da515329` | 52 / 3 / 0 | 206 | 6 / 103,178 | 0 | 0 | 1,060 / `83853ff99a796b7908fa2b9dab9d222658245db69afea30229b80249a810bfb0` |
| `f931b4a8` | 30 / 1 / 1 | 96 | 6 / 6,693 | 1 failed | 0 | 6,733 / `66a77b7b7359c6a793350d0a5675774302e3b89b48f833d3610212b81cbf239` |

## Model-facing tests versus host final checks

The seven direct model-facing `tests.py` calls occurred in six tasks: one each in `78332cb0`, `80a900e0`, `89565ca0`, `cbebaa4b`, and `f931b4a8`, and two in `a395ee82`. Every captured call completed with a training-failure marker and no training-pass marker. The observed failures were:

- `78332cb0`: a mismatch followed by `TypeError` on later training pairs.
- `80a900e0`: a 248/280 training mismatch.
- `89565ca0`: `TypeError: cannot unpack non-iterable int object` on all three training pairs.
- `a395ee82`: two successive mismatches, 424/484 and 478/484.
- `cbebaa4b`: a 420/484 training mismatch.
- `f931b4a8`: `IndexError: list index out of range` on all three training pairs.

These are agent-issued model-facing checks and are not query evaluation. The stable host-side final training record contains eight rows across five tasks: two for `78332cb0`, one for `7b5033c1`, one for `80a900e0`, one for `a395ee82`, and three for `d35bdbdc`. All eight retained booleans are `training_ok_final=true` and `training_verified=true`; the reduced record also retains final source bytes/SHA and a `host_execution_feedback_present` boolean, without prediction, label, score, or feedback-body content. The host checks are independent final checks and must not be conflated with the seven failed agent-issued calls. In particular, `7b5033c1` and `d35bdbdc` have host-side true rows without a captured direct model-facing test in this tail.

## Task-level trace findings

- `71e489b6` and `8b7bacbf` spent long spans in repeated shell inspection. `71e489b6` reached two helper timeouts; `8b7bacbf` reached one. Neither produced a non-stub final solver.
- `7666fa5d` explored an interior/polygon/fill hypothesis with repeated shell calls and no solver write. Its final source remained the 212-byte transform stub.
- `78332cb0` identified separator-row/column structure and wrote a `_segments` solver. Its captured model-facing test failed before later edits; the final source was not directly retested in the captured model trace. Host-side final records are true for both test indices.
- `7b0280bc` emitted an invalid tool call, then brief component/graph reasoning, with no candidate write. Its final source remained the stub.
- `7b5033c1` wrote a component-count/flattening solver without an agent-issued test. Its one host-side final row is true.
- `80a900e0` explored ring, diagonal, checkerboard, and barrier structure. Its direct check failed, followed by a larger late rewrite; its one host-side final row is true.
- `89565ca0` explored frame/noise/border metrics, wrote a 4,643-byte solver, and encountered the unpacking `TypeError`. No host final row is present.
- `a395ee82` explored component/mask/marker placement, failed two direct checks, and then left a 3,116-byte final rewrite. Its one host-side final row is true.
- `c4d067a0` spent its available trace on analysis of a large input and did not write a candidate before its missing-result tail.
- `c7f57c3e` spent a long sequence on repeated analysis of two 18×18 training pairs and did not write a candidate before the missing-result tail.
- `cbebaa4b` analyzed rigid translation and two-object unions, failed one direct check, and wrote a 4,050-byte candidate that was not directly retested in the captured trace.
- `d35bdbdc` wrote and then revised a cross/frame-ring detector. It has no captured direct model-facing test, while all three host final training rows are true.
- `da515329` reasoned about ring and hollow-plus patterns, wrote a 1,060-byte transform, and did not capture a verifier call before the terminal cutoff.
- `f931b4a8` attempted a quadrant/tiling solver, failed with `IndexError`, and its final source still contains an unimplemented `_build_output` path.

The observations above describe what the archived trace and reduced host records establish. They do not establish hidden-query correctness, a competition score, or promotion readiness.
