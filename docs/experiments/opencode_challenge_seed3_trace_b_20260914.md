# Seed-3 challenge-order trace audit (assigned 15 tasks)

This is a bounded, read-only audit of the assigned tasks from
`opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1`:

`71e489b6`, `7666fa5d`, `78332cb0`, `7b0280bc`, `7b5033c1`, `80a900e0`,
`89565ca0`, `8b7bacbf`, `a395ee82`, `c4d067a0`, `c7f57c3e`, `cbebaa4b`,
`d35bdbdc`, `da515329`, and `f931b4a8`.

The machine-readable receipt is
[opencode_challenge_seed3_trace_b_20260914.coverage.json](opencode_challenge_seed3_trace_b_20260914.coverage.json).
It retains the file and payload hashes needed to reproduce the joins without
putting long bodies into this report. No active run configuration, queue,
remote state, or solver workspace was modified. Query gold labels and held-out
labels were not read or used as solver feedback.

**Primary-agent correction:** "No successful final training verifier" below
refers only to `tests.py` calls made by the model. The host harness later
reruns `tests.py` against the final source and records `training_ok_final`.
Four correct outputs in this assigned group passed that host check despite
no successful model-facing `tests.py` result. Requiring an extra model-issued
test is not yet supported by a score-time comparison. See the
[consolidation](opencode_challenge_seed3_trace_consolidation_20260914.md).

## Evidence coverage

The sealed HTTP manifest contains 3,693 files and 265,664,433 bytes. Its
integrity receipt reports 924 requests, 920 result captures, 859 complete
results, 61 incomplete results, and no archive issues. Four result captures are
missing globally: `000895_post_2e3b96fc12`, `000896_post_2e3b96fc12`,
`000908_post_2e3b96fc12`, and `000919_post_2e3b96fc12`. The assigned session
join covers 654 HTTP requests: 650 root requests (619 complete, 29 partial,
2 missing) and four helper requests (three complete, one partial). The assigned
partial/missing root sequences are:

`86, 103, 106, 109, 113, 240, 245, 260, 266, 328, 353, 451, 463, 526,
531, 570, 572, 585, 607, 641, 771, 775, 828, 845, 850, 896, 903, 905,
908, 910, 922`; helper sequence `904` is partial. The two assigned missing
results are 896 (`da515329`) and 908 (`89565ca0`). Partial HTTP bodies are
retained by size and SHA-256 in the receipt; their unrecorded tails are not
treated as semantically observed.

The scratch subset contains 354 files and 13,521,645 bytes across the 15
tasks. The original scratch manifest excludes `.local` (as well as standard
cache/config/vendor directories), so OpenCode SQLite was audited from the
separate sealed `sqlite_all30` archive. That archive contains all 30 task
DB/WAL/SHM sets, 90 files and 161,002,504 bytes, all integrity checks `ok`;
the assigned 45 files total 87,997,840 bytes. The SQLite rows were read in
session then `time_created,id` order. Across the assigned tasks this gives 820
messages, 2,693 parts, 9,082 event rows, 203 reasoning parts (1,614,244 raw
text bytes), and 631 tool parts. Reasoning was read in full in sequential
chunks; 65,536-byte chunk hashes and per-part hashes are in the receipt.
Event aliases were SHA-deduplicated before counting. The canonical event files
contain 1,715 lines, 342 bash calls, 228 unique bash commands, and 114 exact
repeat occurrences.

During pre-audit handling, a transient local WAL checkpoint was observed in a
copied SQLite tree. The audit generator itself opened the copied databases
with SQLite URI `mode=ro` and did not write or checkpoint them. The parent
restored the archive from the terminal source and verified that all 90 files
now exactly match the original manifest, with no extras; the final archive is
filesystem-read-only. The receipt records the sealed manifest hashes and the
ordered read-only pass; its generation preceded that final restore. The other
scratch-excluded directories were not audited,
so this report makes no claim about their contents.

## Main findings

### No assigned task reached a successful final training verifier

There were nine direct `tests.py` invocations, covering eight tasks because
`d35bdbdc` was tested twice. Every invocation completed with a `FAILED on
training pairs` result. Seven tasks had no direct `tests.py` invocation at all:
`71e489b6`, `7666fa5d`, `7b0280bc`, `7b5033c1`, `80a900e0`, `a395ee82`, and
`f931b4a8`.

The failing invocations were `78332cb0` (shape mismatch), `89565ca0` (shape
mismatch), `8b7bacbf` (training accuracy failure), `c4d067a0` (three pair
accuracy failures), `c7f57c3e` (official test failure), `cbebaa4b` (two pair
accuracy failures), `d35bdbdc` (both invocations failed), and `da515329`
(shape mismatch). These are training-label verifier results only. A custom
scratch diagnostic in `c7f57c3e` printed `MATCH`, but the official
`tests.py` invocation failed; the custom diagnostic is therefore not evidence
of a passing candidate.

The direct verifier gate should be mandatory before finalization: save a
candidate, run the official training verifier, retain the candidate and its
feedback, then require a bounded repair/retest or mark the task censored.
A paired run with this gate, the same prompts/order/seed/model, and the same
startup-inclusive budget can falsify whether it improves correct outputs per
hour.

### Large no-write and repetition cost was measurable

`71e489b6` spent 3,818,334 event tokens across 130 bash calls, with only 64
unique commands and 66 exact repeats. Its repeated REPL probes revisited ring
and neighbor hypotheses; the final `solver.py` remained the 212-byte starter
stub. `7666fa5d` spent 3,631,304 event tokens across 130 bash calls, with 86
unique commands and 44 repeats, plus two invalid tool events; it also ended at
the 212-byte stub. `80a900e0` performed analysis of a checkerboard/diagonal
hypothesis but never wrote a candidate. Across the canonical event streams,
342 bash calls included 114 exact repeat occurrences. The SQLite totals are
483 bash commands, 364 unique, and 119 repeat occurrences when helper/stage
rows are included.

The mechanism is an unconstrained analysis loop with no source-progress or
verifier-progress requirement. A practical falsifiable fix is a repeated
command/no-source-change watchdog that forces a candidate-plus-verifier step
or a bounded stop while preserving the best source. Compare the watchdog
against an otherwise identical run and charge its own control overhead.

### Several final rewrites were never retested

The ordered SQLite writes and verifier rows show a recurring late-write gap:

* `78332cb0` wrote a first candidate, failed `tests.py`, then wrote the final
  2,189-byte solver with no subsequent official test.
* `c4d067a0` wrote a 5,134-byte candidate, failed the verifier, then wrote the
  final 4,630-byte solver without retesting.
* `c7f57c3e` failed the official verifier, continued scratch diagnostics, and
  ended with the 3,258-byte solver without an official post-final test; one
  step also ended by length.
* `cbebaa4b` failed after its first 5,078-byte solver and later wrote the
  final 4,755-byte solver without a retest.
* `d35bdbdc` failed twice, then edited the final solver without a third test.

For `89565ca0`, `8b7bacbf`, and `da515329`, the tested candidate itself
failed and no successful repair followed. The general fix is an atomic
write/test checkpoint: the file called final must be the exact file tested,
or the task is explicitly marked unverified. A paired replay can measure
whether this costs more time than it recovers in valid outputs.

### Reasoning and helper behavior varied by task

The complete ordered reasoning shows several useful but unfinished lines of
attack:

* `78332cb0` eventually isolated all-6 separator rows/columns and a block
  ordering rule, but the corrected extraction code was not retested.
* `7666fa5d` developed a plausible flood-fill/interior hypothesis for closed
  color-4 shapes but looped without writing.
* `7b0280bc` analyzed colored components and graph-like routing, then wrote a
  4,218-byte candidate without a verifier run. `7b5033c1` wrote a
  component-count flattening candidate after long analysis, also without a
  verifier.
* `89565ca0` inferred frame/noise summaries but its final 1,213-byte solver
  failed. `8b7bacbf` explored several wall/connectivity hypotheses and ended
  with a 1,195-byte ring/fill heuristic that failed.
* `a395ee82` wrote a 2,466-byte component/mini-map placement solver without a
  verifier. `f931b4a8` wrote a 1,301-byte quadrant/tiling solver without a
  verifier.
* `da515329` spent 177,843 reasoning bytes on hollow-plus/pinwheel paths but
  its 1,449-byte candidate still produced shape mismatches.

The `71e489b6` root session launched a child/helper session to resolve the
ring rule. The child is present in SQLite and has four joined HTTP requests
(897–904), but ended with an empty final reasoning part and no returned answer.
The `cbebaa4b` RLM call log records two helper calls timing out at about 90
seconds with empty content and `TimeoutError`; those calls did not provide
usable solver feedback. These helper costs are retained in the SQLite/event
receipts and should be included in any future score-time accounting.

## Per-task terminal state

Reasoning bytes below are raw SQLite reasoning text bytes, not model output
token counts. Solver hashes and sizes are the final `solver.py` files in the
scratch capture.

| task | reasoning parts / bytes | final solver (bytes, SHA-256 prefix) | writes / tests | terminal evidence |
|---|---:|---|---:|---|
| `71e489b6` | 10 / 18,498 | 212, `aac52ca3…` | 0 / 0 | no-write loop; child helper incomplete |
| `7666fa5d` | 6 / 10,087 | 212, `aac52ca3…` | 0 / 0 | repeated REPL; two invalid tool events |
| `78332cb0` | 23 / 217,165 | 2,189, `4bf3a166…` | 2 / 1 | verifier failed; final rewrite untested |
| `7b0280bc` | 6 / 6,226 | 4,218, `0aaa07bd…` | 1 / 0 | graph/component candidate, unverified |
| `7b5033c1` | 5 / 68,744 | 2,856, `e1f8a069…` | 1 / 0 | flatten candidate, unverified |
| `80a900e0` | 6 / 56,025 | 212, `aac52ca3…` | 0 / 0 | analysis stopped before write |
| `89565ca0` | 18 / 184,232 | 1,213, `01406842…` | 1 / 1 | verifier failed; no repair |
| `8b7bacbf` | 31 / 272,279 | 1,195, `25247587…` | 3 / 1 | verifier failed; no repair |
| `a395ee82` | 6 / 10,468 | 2,466, `048e7059…` | 1 / 0 | candidate written without verifier |
| `c4d067a0` | 9 / 72,841 | 4,630, `a6424251…` | 5 / 1 | verifier failed; final rewrite untested |
| `c7f57c3e` | 30 / 209,837 | 3,258, `c39bf469…` | 15 / 1 | official verifier failed; scratch diagnostic disagreed |
| `cbebaa4b` | 10 / 112,754 | 4,755, `a42eace0…` | 2 / 1 | verifier failed; two RLM timeouts; final rewrite untested |
| `d35bdbdc` | 14 / 128,555 | 2,198, `020c86cc…` | 3 / 2 | both verifier runs failed; final edit untested |
| `da515329` | 24 / 177,843 | 1,449, `4f6504da…` | 1 / 1 | verifier failed on shapes |
| `f931b4a8` | 5 / 68,690 | 1,301, `e2ec0b33…` | 1 / 0 | quadrant candidate without verifier |

The writes column counts SQLite write/edit/todowrite rows for the task,
including scratch analysis files; it is not a count of distinct `solver.py`
versions. The final solver hash/size column identifies the terminal source
captured in the task workspace.

The full hashes, exact write/edit paths, verifier-output hashes, timestamps,
event counts, training journal errors, stage aliases, and per-request HTTP
joins are in the coverage JSON. This table deliberately shortens hashes only
for readability.

## Audit limits and next experiment

The HTTP archive is complete at the archive level, but 30 assigned root/helper
responses are partial and two assigned result files are missing. Long complete
bodies were hash-inventoried rather than copied into this report; semantic
claims for those bodies come from the event and SQLite records. The separate
SQLite archive closes the scratch `.local` gap, while other excluded scratch
directories remain outside scope. No conclusion is made about unobserved
tails or excluded files.

The strongest next bounded test is a paired challenge-order replication with:
(1) a progress watchdog for repeated/no-write loops, (2) candidate checkpoints,
(3) mandatory official training verification after every final rewrite, and
(4) explicit accounting for helper timeout and queue cost. Keep the task panel,
model, seed, order, serving, prompt, and startup-inclusive budget fixed, and
compare correct outputs per hour rather than token reduction alone.
