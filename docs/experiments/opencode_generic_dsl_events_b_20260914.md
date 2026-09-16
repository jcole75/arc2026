# OpenCode generic DSL terminal trace audit: bounded group B

Scope: the 13 requested IDs were audited from the local scratch roots under
/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1_trace_archive/scratch/.
The audit read every available .sandbox/*.events.jsonl line sequentially and
hashed each final solver.py. Exact byte-identical event files are linked once;
tool calls are deduplicated by exact call ID. The complete bounded receipt is
in opencode_generic_dsl_events_b_20260914.coverage.json.

All 43 available event files parsed with zero JSON errors. Raw coverage is
8,614,122 bytes and 5,310 lines. After exact duplicate linkage, the 13 task
views contain 2,804 unique events, 856 unique tool calls, and 22,885,231
reported step tokens. Partial event capture is explicit for 78332cb0
(6 starts/5 finishes), 8b7bacbf (27/26), and c7f57c3e (42/41). The other
duplicate-name views of those captures have the same gap.

There is no copied HTTP capture in this archive. This is therefore not a full
forwarded-request audit: HTTP payloads, server-side timing, queueing, and
hidden-test execution are unknown. No active run, task label, ledger, or
dashboard was changed.

## Coverage and captured outcome

| ID | Events / calls | Starts / finishes | Tool calls | REPL calls: total / unique / repeats | tests.py | Outcome |
|---|---:|---:|---|---:|---:|---|
| 62593bfd | 516 / 150 | 166 / 166 | bash 147, read 3 | 146 / 25 / 121 | 0 | Long edge-relocation loop; 212-byte stub |
| 71e489b6 | 112 / 31 | 33 / 33 | bash 21, edit 1, read 8, write 1 | 16 / 16 / 0 | 2 | Tuple repair; all three training pairs mismatch |
| 7666fa5d | 421 / 124 | 135 / 135 | bash 120, read 4 | 61 / 54 / 7 | 0 | Long diagonal-band loop; stub |
| 78332cb0 | 20 / 7 | 6 / 5 | bash 1, read 6 | 0 / 0 / 0 | 0 | Read-only partial tail; stub |
| 7b5033c1 | 44 / 14 | 12 / 12 | bash 7, read 6, write 1 | 5 / 5 / 0 | 0 | Naive flattening write; unverified |
| 80a900e0 | 50 / 15 | 15 / 15 | bash 10, read 3, write 2 | 5 / 5 / 0 | 0 | Diamond/ray write; unverified |
| 89565ca0 | 289 / 92 | 94 / 94 | bash 89, read 3 | 51 / 19 / 32 | 0 | Frame/noise loop; stub |
| 8b7bacbf | 91 / 27 | 27 / 26 | bash 16, read 9, write 2 | 7 / 7 / 0 | 1 | Ring fill; runtime errors and 60/64 mismatch |
| a395ee82 | 65 / 21 | 19 / 19 | bash 13, read 6, write 2 | 5 / 5 / 0 | 1 | Exploratory match claim; verifier still mismatched |
| c7f57c3e | 143 / 42 | 42 / 41 | bash 25, read 10, write 2, edit 4, grep 1 | 6 / 6 / 0 | 4 | Float-index repair; later mismatch; partial tail |
| cbebaa4b | 145 / 44 | 38 / 38 | bash 26, read 15, write 2, edit 1 | 5 / 5 / 0 | 1 | Search mapping bug fixed at tail; no re-test |
| d35bdbdc | 24 / 9 | 6 / 6 | bash 1, read 7, write 1 | 0 / 0 / 0 | 0 | Frame/center-chain write; unverified |
| da515329 | 884 / 280 | 290 / 290 | bash 277, read 3 | 276 / 54 / 222 | 0 | Long plus/X loop; stub |

There were nine captured verifier runs in five tasks, all failures; none
reported a training pass. No solver_done.json or equivalent completion receipt
was present in any scratch directory. The JSON receipt contains every event
file size, line count, SHA-256, event-type count, parse result, solver hash,
duplicate link, and evidence line reference.

The table's `write` counts are native tool calls, not necessarily solver
mutations: `8b7bacbf` wrote `/tmp/opencode/analyze.py` once and `solver.py`
once. The corrected structural receipt counts only the latter as a solver
write. This distinction does not change the nine failed verifier observations.

## Findings

The advertised DSL was not exercised. Canonical tool inputs contain no
arc_dsl_bridge invocation, DSL primitive call, or import dsl. The only
DSL-related actions were reads of arc_dsl_quickstart.md in
7b5033c1/.sandbox/solver.events.jsonl:22 and
cbebaa4b/.sandbox/solver.events.jsonl:11. This is a concrete non-use finding,
not evidence that the DSL is ineffective. Add bridge/import/primitive-call
telemetry and a one-command smoke check. Falsify the bottleneck diagnosis with
paired fixed-seed arms for no library, optional docs, and docs plus bridge
telemetry, measuring code size, errors, training fit, and time.

Four tasks show measurable repeated REPL work without a solver write or
verifier: 62593bfd made 146 calls from 25 exact command strings (121 repeats),
7666fa5d made 61/54 (7), 89565ca0 made 51/19 (32), and da515329 made 276/54
(222). That is 534 calls and 382 exact repeats. The repeat count is
measurable; no wall-clock saving is claimed because the forwarded HTTP and
complete charge breakdown are absent. Cache exact commands against immutable
REPL state, keep a small hypothesis ledger, and escalate after consecutive
no-new-evidence probes. Replay with caching and compare unique evidence,
first-verifier time, and fit; reject the cache if state-dependent probes alter
the inferred rule.

The verifier traces show implementation defects that a cheap smoke contract
could catch. 71e489b6 has the tuple error then three mismatches at
opencode.events.jsonl:2,8. 8b7bacbf has unpacking errors and a 60/64 mismatch
at :2. c7f57c3e has float indexing then repeated 300/324 mismatches at
:46,63,94. cbebaa4b localizes the failed search to an integer dict value at
:104,110. a395ee82 has three mismatches at :2; its separate exploratory
match=True appears at :21 before the final write at :24-25. After every
write/edit, run one training-input transform, assert rectangular integer-grid
output, run the supplied verifier, and checkpoint the candidate. Falsify with
a same-cap replay that measures runtime-error iterations and training fit.

Useful late reasoning was not always converted into evidence: a395ee82 was
not re-tested after the final write; cbebaa4b ended after the mapping fix; and
78332cb0, 8b7bacbf, and c7f57c3e have unbalanced tails. Use an atomic rescue
phase of save-candidate, smoke, verifier, and final receipt. A prospective
paired replay should measure post-write verifier completion and correct
outputs; do not impose a universal early cutoff if it loses late candidates.

Canonical event types are only step_start, text, tool_use, and step_finish.
There is no compaction, recovery, or HTTP event. Prompt text mentioning
compaction is not evidence that compaction occurred. Repeated environment
reads are visible, but their time cost is not estimated here. Long unique
reasoning/tool payloads were read for mechanism and outcome; raw payloads are
not reproduced in the receipt.

## Evidence boundary

This is a local terminal DSL-stage audit only. It does not establish the
forwarded system/task prompt, HTTP request count, hidden-test behavior,
charged wall-clock score, or a competition result. Those are explicit gaps
until the HTTP capture is copied and audited.
