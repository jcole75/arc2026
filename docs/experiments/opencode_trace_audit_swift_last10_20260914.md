# Swift/vLLM OpenCode ARC trace audit — final 10 planned IDs

Audit date: 2026-09-14 UTC. Scope is limited to the ten planned IDs assigned to this review:

`271d71e2`, `89565ca0`, `78332cb0`, `58f5dbd5`, `35ab12c3`, `4c3d4a41`, `c4d067a0`, `7b0280bc`, `f931b4a8`, `6ffbe589`.

This is a saved-trace audit. I did not restart a solver, run live recovery, alter a service or bundle, or use hidden test labels. The machine-readable receipt is [opencode_trace_audit_swift_last10_20260914.coverage.json](opencode_trace_audit_swift_last10_20260914.coverage.json).

## Evidence and coverage

The primary evidence is the terminal capture archive:

`/media/jcole75/8T/arc2026-runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive`

Its `CAPTURE_INTEGRITY.json` reports 1,381 HTTP requests, 1,371 result metadata records, 1,324 complete responses and 47 incomplete prefix responses. Ten result captures are explicitly absent: sequences `001049, 001056, 001183, 001322, 001331, 001367, 001376, 001379, 001380, 001381`. An incomplete response preserves only the observed prefix; it does not prove what the upstream tail contained. The integrity file SHA-256 is `ab76dd5e9873491dca7bbeec45a1cf7cb62de243f61018051a283d39fd490b47`.

The HTTP manifest contains 5,515 files and SHA-256 `2bda26f4d56382fc975ccdac39a3b5dfb69d1b0e2fd9991ef45d8d256fd12a31`. The scratch manifest contains 838 files and SHA-256 `ff3a82717e8d30be58ec1476c4b6f648ff3d5f3ead3f461c30a1f7e106a118e2`; it has 27 of the planned 30 scratch directories and records the three missing IDs above. These manifests are the exhaustive file inventory; the coverage JSON repeats the hashes for every assigned request and the task-specific source/event artifacts.

The assigned HTTP coverage is 137 requests across seven sessions:

| task | session | request sequences | request bytes | response bytes | complete / prefix / absent | source at archive end |
|---|---|---:|---:|---:|---:|---|
| `271d71e2` | `ses_f61e90db8ffetXwDA4Gy7o2gma` | 9; 723–1376 | 758,637 | 4,813,989 | 7 / 1 (`1359`) / 1 (`1376`) | 212-byte stub; SHA `aac52ca3…bd7749c` |
| `89565ca0` | `ses_f61e84678ffeLXgmtNedxGbN3r` | 51; 749–1374 | 3,599,609 | 4,628,372 | 50 / 1 (`977`) / 0 | 212-byte stub; SHA `aac52ca3…bd7749c` |
| `78332cb0` | `ses_f61e7e4ceffeqjfVcWP47sv7U2` | 23; 762–1331 | 1,808,856 | 4,023,211 | 20 / 2 (`944,956`) / 1 (`1331`) | 3,586-byte candidate; SHA `51ca6a5c…7db4f11` |
| `58f5dbd5` | `ses_f61e6b03dffenMHO1K3Jd4jXZr` | 24; 793–1379 | 1,614,706 | 4,360,932 | 22 / 1 (`1222`) / 1 (`1379`) | 212-byte stub; SHA `aac52ca3…bd7749c` |
| `35ab12c3` | `ses_f61e37fe6ffe20w8vHVqJoO9cn` | 14; 905–1056 | 848,660 | 942,630 | 11 / 2 (`1017,1051`) / 1 (`1056`) | 1,747-byte candidate; SHA `38d13bd8…3ac15b` |
| `4c3d4a41` | `ses_f61dec5a3ffe3np6HZ26jxvg8n` | 3; 1041–1049 | 111,160 | 11,068 | 2 / 0 / 1 (`1049`) | 212-byte stub; SHA `aac52ca3…bd7749c` |
| `c4d067a0` | `ses_f61dd5d14ffeFoDp3SE7eQcNYb` | 13; 1085–1183 | 704,051 | 712,598 | 10 / 2 (`1113,1127`) / 1 (`1183`) | 3,054-byte candidate; SHA `cbf2a732…4f1bf86` |

The three remaining IDs have no local scratch directory and no captured HTTP session. The read-only remote final snapshot also has no records for them. This is an evidence gap, not an unsolvable-task classification.

Across the seven captured IDs there are 132 unique request bodies among 137 occurrences, 267 unique message payloads among 2,268 message occurrences, and 122 unique response bodies among 122 present response bodies. Exact duplicate request bodies were linked by occurrence rather than re-read: `89565ca0` SHA `71748051…801a094` at `977,978,995`; `58f5dbd5` SHA `a89215cc…06566a3` at `1222,1226,1249`; and `271d71e2` SHA `d8c53d0d…4f53ea8d` at `1359,1362`. No present response body was an exact duplicate.

The model-facing task prompt is visible in the captured request bodies, for example `http_capture/000723_post_2e3b96fc12/request.body` and `000905_post_2e3b96fc12/request.body`. It says that `tests.py` uses training pairs only, that test inputs are reasoning-only, and that the host applies the saved program after the turn. The captured `tests.py` copies contain the same explicit “test inputs are never loaded or executed” contract. No query labels or test outputs were used as solver feedback in this audit.

## Task findings

### `271d71e2`

The run performs workspace discovery and training inspection at sequences 723–731. Sequence 731 carries a 1.73 MB model response with 41,821 reasoning characters. Sequence 965 is another 2.96 MB response that ends with `finish_reason=length` after 32,000 completion tokens and 76,213 reasoning characters. No write tool call occurs. A compaction request at 1359 ends in `BrokenPipeError` after a 65,536-byte response prefix; 1362 returns an 83,473-byte compaction summary; 1376 has no result capture. The final `solver.py` is still the 212-byte stub and no `solver_done.json` exists. The root and no-write-rescue event logs contain no completed tools and the solver event log contains nine nonrepeating tools. No six-in-12 or six-in-24 trigger is possible. There is no useful late write to protect or recover, and no live recovery outcome was observed.

### `89565ca0`

The initial trace explores the workspace and all three training pairs through sequences 749–864. Sequence 977 is an incomplete compaction request and 978 is the completed summary. The resumed root/no-write-rescue stage contains 37 completed tools in `.sandbox/opencode.raw.stdout`/`opencode.events.jsonl`, all against the unchanged 212-byte stub. A single quadrant-analysis observation repeats exactly 20 times; a second byte-distinct version repeats eight times. The raw exact pair hash for the 20-copy group is `5510cec17422888e5ed5fbcfbbafa69d76f92c98511a4b51bf962ceff0f28e58`; its input hash is `981ab76b489beeefb9e58ad2f5806a07d019f6533489a95ec36fb4dbe572a3cf`.

The current `RepeatedObservationGuard` replay normalizes tool arguments/results, ignores duplicate event delivery, excludes mutation tools and resets on a solver hash change. On the saved stage file it reports normalized observation SHA `c36db4c983a59f29c044935236156669d8442d9c9d885b63ba37f3fbcfe9f519` at event line 66, completed-tool position 17, with six copies in both a 12-observation and 24-observation window. There are zero mutation events before the trigger. The same event is HTTP sequence 1180. The all-HTTP audit counts eight pre-compaction calls that are absent from the saved root stage file, so the corresponding raw-HTTP position is 25 rather than stage position 17. This reconciles the stage replay and HTTP indexing; they identify the same observation.

The repeated tail from sequence 1110 through 1374 spans about 968 seconds of request time. It contains no source write, no verifier run and no `solver_done.json`. A six-in-12 or six-in-24 exact-input/output guard would have fired before any useful late solver write in the saved trace. This is a counterfactual saved-trace result only: the archive contains no live guarded continuation or recovery outcome. The avoidable-cost estimate is the observed tail duration and repeated tool work, not a claimed score gain.

### `78332cb0`

The initial exploration is captured through sequence 956. Sequence 956 writes a 3,586-byte candidate. Sequence 961 runs the unchanged training-only verifier and reports three errors: pair 0 `ValueError: grid rows must have equal width`, pair 1 `IndexError: list index out of range`, and pair 2 `ValueError: grid rows must have equal width`. Later repair prompts and REPL calls repeat that failure; the saved RLM trace has one helper call (`rlm_calls.jsonl`, 9,495 bytes) and shows API misuse first with an unexpected `max_tokens` keyword and then a missing `context` argument. Sequence 1331 has no response capture after the tool result says `MATCH: top descending`, `MATCH: bot descending`, `done scanning single keys`. The final candidate remains unverified and no `solver_done.json` exists. No saved stage has six identical completed observations in either window; the first write precedes any possible guard trigger. No live recovery outcome is available.

### `58f5dbd5`

Sequences 793–873 contain the initial reads and a 2.59 MB model response with 59,648 reasoning characters. Compaction requests at 1222, 1226 and 1249 are followed by a long no-write-rescue/root stage. The stage has 14 completed tools and one raw exact input/output pair repeated twice (event lines 43 and 49; HTTP sequences 1357 and 1379). It never reaches six in either window, even though later commands are semantically related. Sequence 1379 has no result capture. The final `solver.py` is still the 212-byte stub, with no verifier run, source write or `solver_done.json`. Both six-in-12 and six-in-24 exact triggers are therefore absent in the saved trace; no live recovery outcome was run.

### `35ab12c3`

The model explores the three training pairs through sequence 920; response 920 is 759 KB. Sequence 1017 is an incomplete long analysis response. After the synthetic “initial exploration budget ended before solver.py was changed” instruction, the model writes a 1,747-byte candidate at sequence 1051. Sequence 1056 invokes `tests.py`; its captured tool-result prefix reports training-only failure: pair 0 `307/400` (`0.7675`), pair 1 `ERROR ValueError: min() arg is an empty sequence`, and pair 2 `128/225` (`0.5689`). No later repair completes. The no-write-rescue event has four tools including the write and has no six-copy group, so neither guard window would trigger before the useful write. The final source is unverified and there is no `solver_done.json`; the verifier response tail is a capture gap.

### `4c3d4a41`

Sequences 1041 and 1043 read the workspace and verifier. Sequence 1049 has no result capture while reading the stub and training data. There is no source write, verifier result, rescue stage or completed repeated observation. The final source is the 212-byte stub and no `solver_done.json` exists. Neither guard window can trigger.

### `c4d067a0`

The model explores through sequence 1114; sequence 1113 is an incomplete long response. A candidate is written at sequence 1127 after the synthetic initial-exploration cutoff. Sequence 1131 runs `tests.py` and captures a complete training-only failure: pair accuracies are `493/529` (`0.9319`), `497/529` (`0.9395`) and `513/529` (`0.9698`). Sequence 1177 continues analysis and 1183 has no response capture. The final candidate is 3,054 bytes, unverified, and no `solver_done.json` exists. The no-write-rescue stage has one write tool and no repeated observation group, so neither guard window would trigger before the useful write. No live recovery outcome is available.

### `7b0280bc`, `f931b4a8`, `6ffbe589`

There is no local `scratch_<id>`, no HTTP session mapping and no source, verifier, rescue, RLM or timing trace for any of these IDs. The remote run’s final records snapshot also contains no rows for them. They must remain “not admitted/evidence absent,” not “failed” or “unsolvable.”

## Host verification and final records

The visible `python3 tests.py` calls above are agent-side training checks. They do not establish final host execution on test inputs. The read-only remote file

`/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1/external_budget_snapshots/after_stop/records.json`

has 16,298,317 bytes and SHA-256 `e2354c4803dd6512c752d683e99532eae389d17498333bc3b497708446f1333e`. Its merge stats are `task_count=30`, `query_count=43`, `record_count=17`, `records_used=16`, `filled_attempt_1=16`, `filled_attempt_2=0`, `remaining_empty_slots=70`. The resume manifest places the assigned ten IDs at task orders 20–29, but no record row exists for any of them. Therefore this audit has no host-side final verification, test prediction, score, or promotion evidence for the assigned ten.

## Mechanisms, costs and falsifiers

1. **Unbounded repeated observations can consume the remaining task clock.** In `89565ca0`, the unchanged hypothesis is queried repeatedly after the guard’s exact six-copy condition is already met. A matched prospective run with the same model, task order, prompt, c15 serving and clock can falsify the benefit: record whether a one-recovery six-in-12 policy produces a verified candidate or merely stops a potentially recoverable path. The 24-window replay has the same first trigger here, so it does not add evidence for choosing 24.

2. **Byte-exact detection is narrower than semantic stagnation.** `58f5dbd5` has related analysis and two exact repeated pairs but no six-copy trigger. A normalized guard still does not trigger in its saved 14-tool stage. A future policy should measure false positives and late writes before broadening normalization; this trace alone does not justify a larger semantic detector.

3. **A universal early-write cutoff would lose candidate work.** `78332cb0`, `35ab12c3` and `c4d067a0` all produce writes only after extended exploration. The candidates fail training verification, but the writes are concrete late progress and must be preserved before any stop/recovery. The falsifier is a paired run that records time to first write, first verifier, subsequent repair and verified source, rather than counting fewer tools as success.

4. **RLM helper contract errors are an interface defect.** `78332cb0` spends helper attempts on unsupported `max_tokens` and missing `context` arguments. A small wrapper/API smoke test can falsify this diagnosis by exercising the exact `arc_rlm_support.py` signature before a full task.

5. **Capture integrity needs atomic result receipts.** Broken pipes and missing terminal result bodies occur at the exact points where long reasoning or late verifier evidence matters. A rerun of the capture wrapper with atomic per-request result metadata and explicit prefix status should be accepted only when every request has a complete body or an auditable failure record.

The audit cost here is review of the sealed HTTP and scratch artifacts; no additional model inference or host scoring was charged. These findings are mechanism evidence for the parent’s active guard run, not a promotion claim.

## Primary evidence paths

- Archive integrity: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive/CAPTURE_INTEGRITY.json`
- HTTP manifest: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive/HTTP_CAPTURE_SHA256_MANIFEST.json`
- Scratch manifest: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive/SCRATCH_SHA256_MANIFEST.json`
- Long-loop stage: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive/scratch_all30/scratch_89565ca0/.sandbox/opencode.raw.stdout`
- Long-loop event log: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive/scratch_all30/scratch_89565ca0/.sandbox/opencode.events.jsonl`
- RLM trace: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive/scratch_all30/scratch_78332cb0/rlm_calls.jsonl`
- Assigned request/response hashes and stage receipts: [opencode_trace_audit_swift_last10_20260914.coverage.json](opencode_trace_audit_swift_last10_20260914.coverage.json)

