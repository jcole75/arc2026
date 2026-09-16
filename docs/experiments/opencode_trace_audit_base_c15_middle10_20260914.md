# Base c15 middle-ten OpenCode trace audit (2026-09-14)

This is a bounded, read-only audit of exactly the ten task IDs below from
`opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1`:

`8b7bacbf`, `71e489b6`, `136b0064`, `7666fa5d`, `53fb4810`, `31f7f899`,
`446ef5d2`, `da515329`, `45a5af55`, `7b5033c1`.

It is an evidence report, not a score, promotion, or guard-deployment claim.
No query gold labels, query outputs, test predictions, host score fields, or
promotion fields were read for diagnosis. Training verifier output is kept
separate from host-side records.

## Run and archive provenance

The local archive is
`/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1_capture_archive`.
Its integrity receipt reports 1,941 request/result pairs, 1,880 complete
results, 61 partial results, all upstream statuses 200, no missing result
captures, and no listed integrity issues. The receipt is
`CAPTURE_INTEGRITY.json` (SHA-256
`b02bbb9ce6f5d33566c2f57424c19c6d8d8e4b73802803a72a406e33e3d2f64a`). The
HTTP manifest is `HTTP_CAPTURE_SHA256_MANIFEST.json` (7,765 files,
334,925,331 bytes, SHA-256
`48618023bba3a585af070d61376f20fd85311072b7810a5162f0661143c94492`).

The frozen prepared inputs are `PLAN.json` (SHA-256
`827dcca2a1045ba3d3a41443c63a039f664319c36f5902e5697bde4e57d3355e`) and
the adjacent `PREPARATION_RECEIPT.json` (SHA-256
`8b4c4fc356acdcae3dd1733f7174d70e1053ec11817fc3d4a3fb63a690d4112a`). The
plan identifies Qwen3.8-27B NVFP4, panel
`disjoint_public_eval30_seed20260912`, seed 20260910, task-order seed
20260912, concurrency 15, root context 65,536, root output 32,768, and
`no_write_rescue_max_steps=0`. Query labels and remote query outputs were
disabled. Remote scratch was inspected read-only over the specified SSH
path; no service, bundle, or remote file was changed.

The run was budget-censored by the external 3,600-second inclusive cutoff:
actual elapsed 3,722.5799 seconds, SIGTERM at the cutoff, controller return
code 1, natural completion false, completed marker false, terminal marker
present. The budget receipt is recorded in the machine-readable coverage
file. This means an absent late artifact is an archive/run-boundary fact, not
evidence that an agent chose not to produce it.

## Coverage inventory

I walked every assigned HTTP request directory in sequence order and read the
available request body, result metadata, complete response body or observed
partial prefix, and the model-facing message/tool metadata. Across the ten
IDs there are 1,157 assigned HTTP rows: 1,134 complete and 23 partial, with
zero missing results. The assigned rows contain 100,707,505 request-body
bytes, 74,688,740 recorded response bytes, 20,881.2294 seconds of upstream
duration, usage on 1,150 rows, 1,220 tool calls, 239 `tests.py` mentions, 20
write/edit calls, and seven SSE parse errors. The partial rows are observed
prefixes; their unknown tails remain an explicit audit gap.

The scratch archive contains 35 event-file occurrences mapping to 25 unique
event-file contents. Exact aliases are retained with `duplicate_of` and
SHA-256 fields in the coverage JSON. The deduplicated event ledger contains
3,625 records: 1,137 `step_start`, 1,134 `step_finish`, 1,200 `tool_use`,
and 154 text records. It records 1,107 bash calls, 74 reads, 14 writes, and
five edits; two tool errors are present. Summed event tokens are 27,041,395
input, 807,944 output, and 27,849,339 total. Timing and token fields are
reported per event file and per task in the JSON; they are not treated as
wall-clock or hidden-score measurements.

| task | HTTP rows / complete / partial | root / compaction | tool calls | `tests.py` mentions | writes+edits | unique event records | final `solver.py` | host record |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `8b7bacbf` | 43 / 40 / 3 | 37 / 6 | 40 | 3 | 7 | 150 | 2,521 B implemented | absent |
| `71e489b6` | 37 / 35 / 2 | 33 / 4 | 40 | 2 | 2 | 131 | 2,354 B implemented | absent |
| `136b0064` | 26 / 23 / 3 | 23 / 3 | 27 | 4 | 2 | 82 | 3,398 B implemented | absent |
| `7666fa5d` | 24 / 21 / 3 | 18 / 6 | 20 | 2 | 2 | 76 | 1,815 B implemented | present |
| `53fb4810` | 18 / 15 / 3 | 16 / 2 | 22 | 1 | 3 | 55 | 6,155 B implemented | present |
| `31f7f899` | 72 / 69 / 3 | 68 / 4 | 74 | 2 | 2 | 218 | 1,216 B implemented | present |
| `446ef5d2` | 616 / 614 / 2 | 610 / 6 | 684 | 223 | 0 | 1,922 | 212 B stub | absent |
| `da515329` | 309 / 307 / 2 | 286 / 23 | 294 | 0 | 0 | 952 | 212 B stub | absent |
| `45a5af55` | 8 / 7 / 1 | 8 / 0 | 11 | 1 | 1 | 25 | 2,106 B implemented | present |
| `7b5033c1` | 4 / 3 / 1 | 4 / 0 | 8 | 1 | 1 | 14 | 795 B implemented | present |

The exact assigned sequence ranges, partial sequence numbers and response
hashes, event-file aliases/hashes, source artifact hashes, stage timestamps,
finish reasons, tool-name counts, and per-task token totals are in
`opencode_trace_audit_base_c15_middle10_20260914.coverage.json`. The source
artifact check found `solver.py`, `tests.py`, and any archived training REPL
journal where present. The final solver hashes are recorded there; the two
212-byte files for `446ef5d2` and `da515329` contain the `NotImplementedError`
stub.

## Training tests, source writes, and host records

Training tests were read as agent-side diagnostics only. They do not expose
query labels. Representative observations are:

- `8b7bacbf` has two direct training-test executions with mismatches (the
  first reports accuracies 0.9815, 0.9833, and 0.9500); the final source is
  implemented and has seven write/edit calls in the HTTP trace.
- `71e489b6` has two failed training-test executions, with representative
  accuracies 0.7895 and 0.7695; the final source is implemented.
- `136b0064` has two training-test executions that raise `KeyError`; the
  final source is implemented.
- `7666fa5d` has one observed direct training-test execution with a mismatch
  (representative accuracy 0.9023); the final source is implemented.
- `53fb4810` has one HTTP `tests.py` mention but no completed event-trace
  verifier execution; the final source is implemented.
- `31f7f899` has one event-trace training execution, failed at accuracies
  0.8817, 0.8844, and 0.7143. A rescue-stage write is present, and the final
  source is implemented.
- `446ef5d2` repeats `python3 tests.py` 222 times in rescue; every observed
  execution fails with `NotImplementedError`. Rescue has no write/edit and
  the final source remains the 212-byte stub.
- `da515329` has no completed training-test execution, no write/edit, and the
  same 212-byte stub.
- `45a5af55` and `7b5033c1` have no completed event-trace training verifier
  execution in the saved logs; each has an implemented final source.

Host-side records exist for only five assigned IDs: `31f7f899`, `7666fa5d`,
`53fb4810`, `45a5af55`, and `7b5033c1`. Those records report
`training_verified=true`, `training_ok_final=true`, `source_written=true`,
and `committed_candidate=true`; they also report runtime recovery false. This
host metadata is kept separate from the agent event traces and is not used as
a hidden-test or score result. The other five assigned IDs have no host record
in the inspected read-only remote output.

## Repeated-observation guard replay

The guard results below come from the existing offline replay receipt
`docs/experiments/opencode_observation_guard_replay_c15_repeat_20260914.json`.
It replays saved `no_write_rescue.events.jsonl` traces through the guard with
six repeats and 12- or 24-tool windows. It is not a live recovery result. The
current plan disabled rescue steps (`no_write_rescue_max_steps=0`), so there
was no runtime guard intervention to observe.

| task / loop evidence | six-in-12 | six-in-24 | useful late solver write before trigger? | replay/live interpretation |
|---|---|---|---|---|
| `31f7f899`, maximum exact input/output repeat count 3 | no | no | A rescue write exists; no threshold trigger | saved replay only; no live recovery outcome |
| `446ef5d2`, exact rescue groups up to 126 identical input/output observations | no | **yes**, at completed tool index 32, event line 93, observation SHA `08c584fc…655ca9` | **No**: zero mutations before trigger; rescue has zero writes and final solver is the 212-byte stub | saved-trace trigger only; no live recovery outcome |
| `da515329`, exact rescue groups up to 56 | **yes**, at completed tool index 19, event line 54, observation SHA `1d068c55…071341` | **yes**, same first trigger (24-window effective width 19) | **No**: zero mutations before trigger; rescue has zero writes and final solver is the 212-byte stub | saved-trace trigger only; no live recovery outcome |

The other seven assigned IDs do not reach six identical input/output
observations in either window. `7b5033c1` has no rescue event log, so its
guard fields are unavailable rather than a no-loop proof. For `446ef5d2`, the
six-in-24 trigger occurs before any useful late solver write in the saved
trace. For `da515329`, both triggers occur before any useful late solver write.
These are replay predicates, not claims that a live recovery would have
produced or preserved a candidate. The archived final `solver.py` alone cannot
reconstruct mutation timing; the event log and the zero-mutation replay field
are the evidence used here.

## Limitations and reproducibility

The archive has partial response bodies at the listed sequences, caused by
`BrokenPipeError`; only the observed prefixes were hashed and interpreted.
The run was externally budget-censored, so late missing artifacts cannot be
treated as agent intent. HTTP request rows were assigned by archived session
IDs and sequence metadata, while event files were deduplicated only on exact
content SHA-256 with alias occurrences retained. Training tests were not used
as hidden-test feedback. No sampled-trace pattern is generalized into a run
score or promotion conclusion.

The machine-readable companion is
`docs/experiments/opencode_trace_audit_base_c15_middle10_20260914.coverage.json`.
It includes the scope, archive and prepared-input hashes, run status, exact
HTTP sequence coverage, partial-response metadata, per-task stage/event
inventories, exact duplicate occurrence mapping, source hashes, training
diagnostics, host-record separation, guard-replay rows, and the saved-vs-live
caveats stated above.
