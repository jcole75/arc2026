# OpenCode base c15 trace audit: assigned final ten

Date: 2026-09-14  
Run: `opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1`  
Scope: `271d71e2`, `89565ca0`, `78332cb0`, `58f5dbd5`, `35ab12c3`, `4c3d4a41`, `c4d067a0`, `7b0280bc`, `f931b4a8`, `6ffbe589`

This is a saved-trace audit of the historical base c15 control. I read the trace objective at `/home/jcole75/.codex/attachments/7f9e0057-30ed-47ee-a34d-120910ab4100/goal-objective.md`, then parsed every available target HTTP request/response and every available target scratch event log, including model-facing messages, streamed reasoning/content metadata, tool inputs/results, source files, verifier runs, rescue stages, compaction requests, timing, token usage, and incomplete tails. Exact duplicate payloads were retained once in the detailed audit source with occurrence links; the machine-readable coverage receipt is [opencode_trace_audit_base_c15_last10_20260914.coverage.json](/home/jcole75/arc2026/docs/experiments/opencode_trace_audit_base_c15_last10_20260914.coverage.json).

No hidden query labels, hidden test outputs, external score, or solver feedback from another run were used. The archive was not replayed against a live solver service. The guard results below are deterministic replay of saved event records with the current `RepeatedObservationGuard.observe` implementation; they are not a live recovery outcome.

## Archive coverage and integrity

The archive is `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1_capture_archive`.

- `CAPTURE_INTEGRITY.json` SHA-256: `b02bbb9ce6f5d33566c2f57424c19c6d8d8e4b73802803a72a406e33e3d2f64a`
- `HTTP_CAPTURE_SHA256_MANIFEST.json` SHA-256: `48618023bba3a585af070d61376f20fd85311072b7810a5162f0661143c94492`
- HTTP capture inventory: 7,765 files, 334,925,331 bytes.
- Archive-wide HTTP pairs: 1,941 requests and 1,941 result captures; all upstream statuses are 200. Of these, 1,880 are complete and 61 are incomplete. There are no missing result captures. An incomplete result contains only its observed prefix, so the unknown tail remains an audit gap.
- The assigned captured subset is 248 target requests: 234 complete and 14 incomplete, with 16,721,055 request bytes and 21,558,225 response bytes. Parsed usage sums over the captured target requests are 5,189,243 prompt tokens and 236,429 completion tokens.
- Seven assigned IDs have scratch and HTTP evidence. `7b0280bc`, `f931b4a8`, and `6ffbe589` are absent from the archive: no scratch directory, session, HTTP sequence, source, verifier, rescue, RLM, or timing evidence was found. They are classified `evidence_absent`, not failed or unsolvable.

The normal system prompt is 9,876 characters, SHA-256 `26886ffef8b1ed04dc9d50e145764221580216594af9ac596304e332bab96906`. The compaction system prompt is 630 characters, SHA-256 `552db0de0af1873a8acd4a631e2548345d4c43192de1d9be69c8feab4b41f80c`.

## Per-task coverage

`complete/incomplete` below refers to captured HTTP responses. Source hashes are the final saved `solver.py` in each scratch directory; the 212-byte hash is the unchanged stub.

| task | HTTP | wall span | usage prompt/completion | tool and verifier activity | final source |
|---|---:|---:|---:|---|---|
| `271d71e2` | 143 = 141/2 | 1,835.907 s | 3,365,931 / 62,278 | 132 bash, 16 read, 2 glob; 67 training REPL calls; no writes, tests, or RLM | stub, 212 B, `aac52ca3…bd7749c` |
| `89565ca0` | 22 = 19/3 | 1,610.869 s | 348,699 / 55,596 | 1 write; 1 training-only test failed with malformed-grid errors and 1/20 match; 11 REPL calls; no RLM | 1,763 B, `a49747e9…577197` |
| `78332cb0` | 16 = 13/3 | 887.177 s | 310,768 / 33,000 | 1 edit plus 1 rescue write; 1 intermediate training test failed pair 2 at 69/85; 4 REPL calls; final saved source passes all 3 local training pairs | 2,831 B, `6a533e7b…8cf4ee` |
| `58f5dbd5` | 23 = 21/2 | 1,299.450 s | 312,189 / 42,443 | 7 edits plus 1 rescue write; 5 training-only tests; final test still fails at 129/133, 130/133, and 161/169; 2 REPL calls | 4,245 B, `879b5250…a1449` |
| `35ab12c3` | 36 = 34/2 | 1,183.384 s | 787,036 / 42,430 | 28 training REPL calls; no writes, tests, or RLM | stub, 212 B, `aac52ca3…bd7749c` |
| `4c3d4a41` | 5 = 4/1 | 553.423 s | 46,874 / 476 | 7 tools, 2 REPL calls; no writes or tests | stub, 212 B, `aac52ca3…bd7749c` |
| `c4d067a0` | 3 = 2/1 | 15.202 s | 17,746 / 206 | 4 tools; no writes, tests, REPL, or RLM | stub, 212 B, `aac52ca3…bd7749c` |

Compaction request sequences were 271: `1147, 1449, 1611, 1913`; 895: `1168, 1546`; 783: `1269, 1271, 1312, 1315, 1336`; 58: `1581`; and 35: `1616, 1619, 1669, 1813, 1888`. Incomplete target sequences were 271: `1165, 1941`; 895: `984, 1005, 1872`; 783: `1269, 1312, 1487`; 58: `1658, 1838`; 35: `1616, 1940`; 4c: `1504`; and c4d: `1939`.

The stage files and hashes are:

- `271d71e2`: `.sandbox/no_write_rescue.events.jsonl` 442,439 B, 419 lines, `a0a56ff7…0dc069`; `.sandbox/solver.events.jsonl` 25,326 B, 21 lines, `50f79538…4c829b`. `opencode.events.jsonl` is an exact duplicate of the rescue log.
- `89565ca0`: `first_candidate_thinking_repair.events.jsonl` 91,169 B, `72f38c5b…18c07`; `no_write_rescue.events.jsonl` 3,060 B, `e8d4c396…9b18e`; `solver.events.jsonl` 29,355 B, `5411cc03…30cea`. The rescue stage contains the one source write.
- `78332cb0`: `first_candidate_thinking_repair.events.jsonl` 19,439 B, `106422c8…c2e29`; `no_write_rescue.events.jsonl` 9,670 B, `8224dd9f…7d5c3`; `solver.events.jsonl` 75,498 B, `6c21fe2f…76d77`. `opencode.events.jsonl` duplicates the first-candidate log.
- `58f5dbd5`: `first_candidate_thinking_repair.events.jsonl` 41,868 B, `f9749a38…a526d82`; `no_write_rescue.events.jsonl` 14,561 B, `a0028acc…50efb0f`; `solver.events.jsonl` 40,211 B, `ed47f393…c0e0d`. `opencode.events.jsonl` duplicates the first-candidate log.
- `35ab12c3`: `no_write_rescue.events.jsonl` 183,086 B, 88 lines, `72d8791e…5ef0dd`; `solver.events.jsonl` 37,579 B, `792613fb…5c17da`. `opencode.events.jsonl` duplicates the rescue log.
- `4c3d4a41`: `opencode.events.jsonl` 45,009 B, `f64ec6c2…187e95`; `solver.events.jsonl` is an exact duplicate.
- `c4d067a0`: `opencode.events.jsonl` 12,977 B, `6c320ce6…367e7`; `solver.events.jsonl` is an exact duplicate.

## Exact duplicate payloads and truncations

Across the seven captured target sessions, 248 request bodies and message payloads reduce to 242 unique hashes. The only non-empty exact request duplicates are compaction retries/replays:

- Request hash `d93b42ab…15fe8a` and message hash `bfe9c7d2…dca065` occur at sequences `1269, 1271, 1312, 1315, 1336` for `78332cb0`.
- Request hash `880dc8f3…9ef54a` and message hash `bdde7f55…f8fce` occur at sequences `1616, 1619, 1669` for `35ab12c3`.

The only exact duplicate response body is the empty SHA-256 `e3b0c442…2b855`, occurring in incomplete/zero-byte captures. It is a capture artifact, not duplicate model output. Full request-level request/response/reasoning/content hashes, finish reasons, incomplete flags, compaction flags, and occurrence sequences are in the coverage JSON.

## Repeated observations and current guard replay

The replay uses the current `src/modules/opencode_arc_efficiency.py` implementation. It strips only `description` from tool arguments, compares normalized completed `bash`, `read`, `glob`, `grep`, and `arc_training_repl` input/output, ignores duplicate event delivery by call ID, and clears the active deque on mutation or an ineligible tool. The six-count test is applied to the active deque of width 12 or 24. A whole-stage duplicate count is not itself a six-in-window trigger.

### `271d71e2`

The rescue log has three relevant exact normalized groups:

- SHA `7d347182…42b3`, the command `python3 -c "import PIL; print('PIL', PIL.__version__)"`, occurs 25 times over event lines `32, 41, 59, 62, 83, 95, 113, 119, 152, 155, 189, 198, 213, 216, 234, 243, 246, 286, 298, 301, 313, 355, 358, 379, 388`. This is a whole-segment count. The current active-window guard fires neither six-in-12 nor six-in-24 because these observations are too widely separated.
- SHA `8d72a7c0…c80d99`, the command `python3 -c "import PIL; print('PIL ok')"`, occurs 34 times over event lines `35, 47, 50, 71, 80, 86, 107, 110, 131, 134, 140, 143, 146, 167, 173, 192, 207, 210, 225, 237, 249, 264, 274, 277, 304, 307, 328, 331, 337, 364, 376, 382, 385, 394`. The span is 832.689 s; the 34 initiating model requests total 64.380 s, 889,626 prompt tokens, and 1,326 completion tokens. The current guard fires **no six-in-12**. It fires the first **six-in-24** at event line 86, completed tool index 29, HTTP sequence 1305, with six occurrences in the active deque. There was no useful late solver write before that point and no write afterward; the saved source remained the 212-byte stub.
- A repeated REPL hypothesis observation occurs twice (SHA `79aeefd0…9ff6e0c`), so it cannot reach either six-count threshold.

The event-line and HTTP-sequence numbers above refer to different layers: the event line is the completed tool record, while sequence 1305 is the model request whose tool call has that call ID. The earlier claim that 271d71e2 fired six-in-12 at line 86 was a replay bug that counted whole-segment occurrences rather than the guard's active deque. The current `observe` replay is authoritative here: 12-window never fires; 24-window first fires at line 86/tool 29/sequence 1305.

### `35ab12c3`

SHA `81e84c58…d0b3dd` occurs 10 times at event lines `31, 37, 40, 52, 65, 68, 75, 81, 84, 87`. It is the same REPL-derived training-object analysis input and output, not solver source progress. The span is 216.513 s; the 10 initiating model requests total 59.958 s, 257,257 prompt tokens, and 2,130 completion tokens. The current guard fires six-in-12 first at event line 68, completed tool index 19, HTTP sequence 1879, and six-in-24 also first fires at line 68 (active deque length 19). There is no useful late write before either trigger and no source write at all. This is also saved-trace replay only.

There are no other normalized observation groups of six or more in the assigned traces. The repeated observations in 271d71e2 and 35ab12c3 are therefore the only loops for which a six-in-12 or six-in-24 exact input/output trigger needs consideration. The 58f5dbd5 edit/test sequence is productive mutation work: source changes reset the guard, and it must not be treated as an observation loop. The 89565ca0 and 78332cb0 traces contain source writes and training tests rather than a repeated unchanged observation loop.

The practical mechanism is stalled inspection after a candidate has not been saved. The conservative fix is to preserve the current candidate before rescue and apply recovery only after the active-window receipt, with a prospectively verified candidate checkpoint. A falsifier is a paired c15 replay with the guard disabled versus enabled on the same prompts/seeds, measuring time to a saved source and host-side training verification; a reduction in tool tail alone is insufficient. No promotion or recovery-quality claim follows from these saved traces.

## Source, verifier, rescue, and host-side verification

The agent-side verifier was training-only as specified by the workspace contract. For `89565ca0`, the sole test run failed on training pairs (two malformed-grid errors and a 1/20 match). For `78332cb0`, the first candidate failed pair 2 at 69/85, but the later saved source passes all three local training pairs. For `58f5dbd5`, five tests show iterative improvement but the final saved source remains imperfect on all three training pairs. The no-write traces leave the stub and have no verifier evidence. These are agent-side tests and are separate from host execution.

I also inspected the remote run read-only at `ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1`.

- `BUDGET_RESULT.json` reports `budget_censored`, 3,600 s budget, 3,722.580 s elapsed, controller return code 1, `SIGTERM`, and no natural completion.
- Read-only pilot records are `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1/text/pilot/records.json`, 13,839,548 bytes, SHA `c5626d85…996b7ba`.
- Merge metadata reports 16 records used, 70 empty slots remaining, and no protocol or structure rejections.
- Among the ten assigned IDs, only `78332cb0` has host rows: rows 10 and 11, test indices 0 and 1, both with source written, training verified, host initial and final execution true, source SHA `6a533e7b…8cf4ee`, and 888.42 s. The other nine assigned IDs have no host records.

This host metadata is kept separate from the saved trajectories. It is not an external score and does not justify a promotion claim.

## Evidence and limits

The detailed source evidence is the archive directory and its per-task scratch paths listed above. The coverage JSON preserves the target HTTP sequence membership, request/response/reasoning/content hashes, completion and truncation flags, compaction sequences, key-file hashes, stage hashes, tool/status counts, exact duplicate occurrences, normalized observation groups, guard receipts, and read-only host metadata. Incomplete HTTP results are the material coverage limitation; absent task IDs have no trace evidence to interpret. No live recovery was run, and the report makes no claim about a future guard run or promotion.
