# Generic DSL Group A local event trace audit

This is the bounded Group A audit requested for the terminal run
`opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1`. The assigned task IDs
are `135a2760`, `136b0064`, `247ef758`, `269e22fb`, `271d71e2`, `31f7f899`,
`35ab12c3`, `38007db0`, `446ef5d2`, `45a5af55`, `4c3d4a41`, `53fb4810`, and
`58f5dbd5`. The governing objective is
`/home/jcole75/.codex/attachments/7f9e0057-30ed-47ee-a34d-120910ab4100/goal-objective.md`.

The audit read only the local scratch trees at
`/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1_trace_archive/scratch/scratch_{ID}/`.
It streamed every available `*.events.jsonl` in 64 KiB chunks, parsed each line
sequentially, retained every file size and full SHA-256, linked byte-identical
aliases, and deduplicated tool events only when the exact `callID` matched.
Calls with different callIDs were retained even when their payloads matched.
The machine-readable receipt is
[opencode_generic_dsl_events_a_20260914.coverage.json](/home/jcole75/arc2026/docs/experiments/opencode_generic_dsl_events_a_20260914.coverage.json).

No HTTP request or response capture was present in this local archive. This
report therefore does not audit forwarded prompts, partial HTTP responses,
missing request results, query coverage, or a causal score. No query labels or
hidden outputs were used, and no active run, task label, ledger, or dashboard
was changed.

This is full file/line **structural coverage** with selected substantive
payloads reviewed at the cited lines. The bounded previews in the receipt do
not prove semantic review of every unique long model text or tool result; that
deeper sequential-content audit remains open alongside the HTTP capture.

## Coverage

All 13 requested scratch directories were present. They contain 45 event-file
occurrences totaling 6,672,004 bytes and 5,288 JSONL lines. Those occurrences
resolve to 32 unique byte contents totaling 3,675,432 bytes; the 13 aliases are
the per-task `opencode.events.jsonl` copies. The receipt's `file_inventory`
contains the full size and SHA-256 for every occurrence, while
`unique_file_contents` records the alias map.

Across the unique event contents the audit found 897 step starts, 895 step
finishes, 917 tool calls after exact-callID deduplication, and 130 model text
events. Tool counts were 806 `bash`, 89 `read`, 16 `write`, 5 `edit`, and one
`invalid`. The saved step telemetry sums to 22,272,890 provider token units;
that is trace telemetry, not an independent billing receipt. Every JSON line
parsed successfully. Two repair traces have an unclosed tail: `446ef5d2`
`first_candidate_thinking_repair.events.jsonl` ends at 7 starts/6 finishes,
and `58f5dbd5` ends at 9/8. `35ab12c3` has empty 0-byte
`no_write_rescue.events.jsonl` and `opencode.events.jsonl`; those are empty
evidence, not completed rescue stages. A nonempty first-candidate repair exists
for seven tasks, and a nonempty no-write rescue exists for eleven.

`part.metadata.compaction_continue=true` appears in 38 saved synthetic text
events. These are local compaction-continuation markers; no HTTP-level context
reconstruction is claimed.

| task | unique stage evidence | steps / tools / text | trace tokens | solver writes / tests.py calls / verifier results | final solver |
|---|---|---:|---:|---:|---|
| `135a2760` | solver + rescue + repair | 27 / 30 / 14 | 657,081 | 2 / 1 / 1 | 2,705 B, implemented |
| `136b0064` | solver + rescue + repair | 19 / 20 / 8 | 393,218 | 2 / 1 / 1 | 3,427 B, implemented |
| `247ef758` | solver + rescue + repair | 9 / 12 / 4 | 198,335 | 2 / 1 / 1 | 3,586 B, implemented |
| `269e22fb` | solver + rescue | 428 / 428 / 22 | 10,773,149 | 0 / 0 / 0 | 212 B, stub |
| `271d71e2` | solver + rescue | 77 / 78 / 6 | 1,906,109 | 0 / 0 / 0 | 212 B, stub |
| `31f7f899` | solver + rescue | 230 / 225 / 20 | 6,057,586 | 0 / 0 / 0 | 212 B, stub |
| `35ab12c3` | solver; empty rescue aliases | 6 / 9 / 0 | 99,481 | 0 / 0 / 0 | 212 B, stub |
| `38007db0` | solver + rescue + repair | 15 / 17 / 7 | 363,810 | 4 / 1 / 1 | 1,631 B, implemented |
| `446ef5d2` | solver + rescue + partial repair | 33 / 34 / 27 | 790,399 | 1 / 1 / 1 | 2,744 B, implemented |
| `45a5af55` | exact solver/opencode alias | 6 / 9 / 1 | 110,579 | 1 / 0 / 0 | 1,633 B, implemented |
| `4c3d4a41` | solver + rescue | 10 / 14 / 3 | 210,295 | 0 / 0 / 0 | 212 B, stub |
| `53fb4810` | solver + rescue + repair | 21 / 23 / 12 | 430,148 | 4 / 3 / 3 | 4,941 B, implemented |
| `58f5dbd5` | solver + rescue + partial repair | 16 / 18 / 6 | 282,700 | 2 / 2 / 2 | 3,027 B, implemented |

All 13 final `solver.py` files parse as Python. Full solver hashes, stage
hashes, line counts, timestamps, status counts, and bounded evidence refs are
in the JSON receipt; the repeated 212-byte stub hash is
`aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c`.

Classification correction: an earlier scanner counted the native `write` to
`/workspace/explore.py` in `135a2760` as a solver mutation. The corrected
receipt checks the native tool's `filePath`: Group A has 18 solver writes,
including two in `135a2760`, and 10 solver writes in the last quarter of
their task trajectories. The earlier receipt hash was
`7fe154c7cccce637f68f76dbe6cc8e8c70dc20a42243092cb45d8c8fed046e79`;
it is superseded by the current hash recorded in the research ledger. This
correction does not change the event-file, tool-call, verifier or DSL-use counts.

## Concrete mechanism evidence

The optional generic DSL was not actually adopted in this group. None of the
917 retained tool arguments imports `dsl` or `arc_dsl_bridge`, and none of the
13 final solvers imports either module. There are only four reference calls:
`4c3d4a41` reads `arc_dsl_quickstart.md` at
`solver.events.jsonl:8`; `269e22fb` reads that quickstart at
`no_write_rescue.events.jsonl:266` and later cats it at line 636, then cats
`arc_dsl_bridge.py` at line 727. No DSL primitive call or DSL-backed solver
write follows. This is exposure/use evidence, not evidence that the library
cannot help.

The strongest no-progress mechanism is an exact tool-input/result loop that
continues through rescue and compaction:

- `269e22fb` has 422 rescue steps, 10,700,575 trace tokens, no write, no
  `tests.py` call, and the 212-byte stub. Its largest exact group repeats one
  `bash` analysis call 109 times; the saved tool durations give a 4,130 ms
  excess lower bound after retaining the first call. The next two groups repeat
  59 and 36 times, with 2,204 ms and 1,297 ms excess tool-time lower bounds.
  Eleven compaction-continuation markers occur in the same rescue trace. The
  full exact signature hash and bounded first/last references are in the
  receipt under this task's `repeated_exact_tool_signatures`; raw examples are
  at `no_write_rescue.events.jsonl:78` onward and the late DSL reads are at
  lines 266, 636, and 727.
- `31f7f899` has 224 rescue steps, 5,936,251 tokens, no write, no verifier
  call, and the same stub. Its largest exact `bash` group repeats 54 times
  with a 2,255 ms excess tool-time lower bound; the next groups repeat 27 and
  17 times. Ten compaction-continuation markers are present. The final saved
  model text at `no_write_rescue.events.jsonl:566` still describes a hypothesis
  under refinement rather than a candidate checkpoint.
- `271d71e2` has 71 rescue steps, 1,772,043 tokens, no write, no verifier
  call, and the same stub. Its top exact groups repeat 18, 14, and 11 times
  with 832 ms, 595 ms, and 405 ms excess tool-time lower bounds. Three
  compaction-continuation markers are present. Its saved final objective text
  at `no_write_rescue.events.jsonl:209` still lists the unresolved pair-2
  hypothesis and implementation as the next move.

These tool-duration values are measurable lower bounds only: they exclude
model generation, prompt processing, queueing, and the time spent deciding to
repeat a call. The three traces are therefore evidence for a persistent
no-progress loop, not a claim that all their wall time is directly removable.

The remaining no-candidate cases show different failure modes. `35ab12c3`
has six solver steps and no text, rescue, repair, write, or verifier evidence;
its two empty rescue-stage files leave a recovery-coverage gap. `4c3d4a41`
reads the DSL quickstart but never writes a candidate and ends at the stub.
Both are distinct from the long repeated-analysis loops.

Several tasks show useful late reasoning after an early failed candidate, so a
universal early repair cutoff would be unsafe. In `135a2760`, the model-facing
verifier fails at `first_candidate_thinking_repair.events.jsonl:6` with
training mismatches. The model then identifies the spurious full-width period
at line 40, changes the complexity-aware score at line 44, and writes a final
2,705-byte solver at line 57; its text at lines 52 and 56 says both pairs now
match. There is no saved `tests.py` pass result after that write. In
`38007db0`, the verifier reports a shape failure at
`first_candidate_thinking_repair.events.jsonl:2`, then the model fixes border
selection at lines 5, 15, and 23 and performs later solver writes, but no pass
receipt is saved. In `53fb4810`, three verifier results progress from
`325/336` to `326/336` at repair lines 23 and 43, while text at line 50
corrects the earlier data reading and the final source is written at line 51.
In `58f5dbd5`, the first verifier reports a `ValueError` at repair line 2, a
later test reports `106/133` at line 14, and the repair tail ends unclosed
after additional inspection; the final solver is nevertheless a 3,027-byte
implementation. `446ef5d2` similarly has a failed verifier at repair line 2,
a rescue write, and an unclosed repair tail at 7/6 steps with no later write.

`136b0064` and `247ef758` also have failed model-facing training verifier
results and later repair writes. Their text reports a re-derived general rule
(`136b0064` repair line 25) and 8-connected stamping/rotation details
(`247ef758` repair line 5), but neither trace contains a training-pass result.
`45a5af55` writes on its final solver step after text saying both examples are
confirmed; it has no verifier call, so the claim remains unverified in this
local evidence. All ten recorded verifier results are failures; none is a
saved pass result.

## General fix and falsifying experiments

The general harness fix supported by these traces is a progress-aware,
stage-persistent watchdog. Canonicalize `(tool, exact input, exact observed
result)`, count repetitions across compaction and rescue transitions, preserve
the current `solver.py` atomically, and require a bounded recovery action after
a threshold such as six identical observations in 12 or 24 completed calls.
The recovery action should either write and run the training verifier or end
the task with an explicit `no_progress` receipt so the scheduler can admit
another task. Keep a finite task-local rescue/repair budget. Permit late repair
when the model has produced a new hypothesis or source mutation, since the
135a2760, 38007db0, and 53fb4810 traces show useful late changes after failed
checks. Require a final actual `python3 tests.py` result after the last solver
write before marking a task verified.

The falsifying experiment is a paired, fixed-panel replay with the same model,
prompt, concurrency, task order, and seed: current unguarded rescue/repair
versus the exact-observation watchdog plus finite per-task budget. Record each
trigger, whether a useful write or training pass occurs afterward in the
unguarded trace, candidate-validity and training-pass rates, completed-task
coverage, and correct outputs per charged hour. Reject or loosen the watchdog
if it fires before a later control write that yields a valid training candidate,
or if guarded correct outputs per charged hour fall.

For the DSL specifically, run a matched no-library versus optional-library
arm with a concise import/smoke contract and instrumentation for quickstart
read, primitive import, primitive call, source write, verifier progress, and
time. The current Group A trace predicts zero causal DSL benefit unless the
interface makes actual use measurable; a result unchanged on tasks that never
import the library would falsify any claimed primitive-use explanation.

The coverage receipt is intentionally bounded: it retains complete file/task
inventory and exact evidence references, while raw event payloads remain in
the archive at their recorded paths and are not copied into the report.
