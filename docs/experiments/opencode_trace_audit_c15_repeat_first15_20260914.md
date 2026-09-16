# Trace audit: c15 repeat first 15 tasks

This audit covers the first 15 task IDs in frozen bundle order for
opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1:

a395ee82, 247ef758, 38007db0, cbebaa4b, d35bdbdc, c7f57c3e, 62593bfd,
269e22fb, 135a2760, 80a900e0, 8b7bacbf, 71e489b6, 136b0064, 7666fa5d,
53fb4810.

The frozen bundle is
/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1_prepared/bundle.
The immutable HTTP archive is
/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1_capture_archive/http_capture.
The assigned scratch copy is
/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1_capture_archive/scratch_first15.
The remote scratch trees were read-only inventoried and copied with an SSH tar
stream; no remote run files, active workloads, or shared source were changed.
The adjacent machine-readable receipt is
opencode_trace_audit_c15_repeat_first15_20260914.coverage.json.

## Run validity and scope

The run was budget-censored by the external startup-inclusive 3,600-second
cutoff. BUDGET_RESULT.json reports 3,722.5799 seconds elapsed, a terminal
marker observed, no completed marker, natural_completion=false, controller
returncode 1, and SIGTERM at Unix time 1789353143.4293. The archive therefore
supports a retrospective trace audit only. This report makes no claim about a
full-hour score effect, score comparison, or promotion.

The plan used Qwen3.8-27B NVFP4, c15 concurrency, context 65,536, and
max-output 32,768 on panel disjoint_public_eval30_seed20260912. It specifies
solver-tool-first operation, detailed training feedback, query_labels_deployed=false,
max_unmodified_solver_steps=6, no_write_rescue_timeout=inf, and
no_write_rescue_max_steps=0. The last two settings are central to the long
no-write tails below.

No query gold labels, test predictions, host score fields, or promotion fields
were read. Training verifier output was retained only as development evidence.

## Method and integrity coverage

I followed each assigned root session and compaction request in HTTP sequence
order. I read request bodies, result metadata, complete SSE responses, partial
response prefixes, tools and arguments, finish reasons, timestamps, usage,
prompt text, training-repl journals, and final files. I read every unique
root, repair, rescue, and explicit helper event file sequentially. Exact event
file SHA-256 aliases were hashed once and linked to every occurrence; this
prevents the common .sandbox/opencode.events.jsonl alias from being counted as
a second trajectory.

The archive contains 7,765 files and 334,925,331 bytes. It has 1,941 request
directories, 1,941 request bodies, and 1,941 result receipts. The integrity
receipt reports 1,880 complete response bodies and 61 partial prefixes, with no
missing result and no hash mismatch; every upstream status is 200. The archive
manifest SHA-256 is
48618023bba3a585af070d61376f20fd85311072b7810a5162f0661143c94492.

The remote inventory for these 15 trees had 466 regular files and 99,430,287
bytes. The local copy matches those counts and bytes exactly, including hidden
.sandbox content. Twelve transient .training-repl.sock sockets were present
remotely and intentionally omitted from the tar copy because sockets are not
regular trace content. The original remote trees remain preserved.

The copied trees contain 56 event-log occurrences and 41 unique event-file
contents, with 15 exact alias links. The unique event review covers 2,345
events, 651 step starts, 645 step finishes, 652 tool uses, 32 writes or edits,
17 direct tests.py executions, three tool errors, and 1,373,851 completion
tokens. These are trace counters, not a claim of wall-clock cost.
The JSON receipt retains each trace path, stage role, line count, byte size,
SHA-256, session ID, and archived-complete flag, together with every assigned
HTTP request range and partial-body hash.

## Per-task coverage

The sequence range is the minimum-to-maximum HTTP sequence assigned to the
task. “Event files” is occurrence count / exact-content count. “Steps” is
start/finish/tool-use count from unique event contents. “Tests” counts direct
tests.py execution commands parsed from event tool rows; HTTP-side
tests.py mentions are broader and are not substituted for execution.

| task | HTTP seq range | HTTP turns (root+compaction) | complete / partial | event files | steps start/finish/tools | writes / edits | tests | journal rows | records | scratch files / bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a395ee82 | 6–149 | 14 (13+1) | 11 / 3 | 4 / 3 | 11 / 11 / 13 | 2 / 1 | 2 | 3 | 1 | 32 / 4,306,351 |
| 247ef758 | 1–147 | 15 (14+1) | 12 / 3 | 4 / 3 | 12 / 12 / 14 | 2 / 1 | 2 | 4 | 2 | 32 / 4,515,462 |
| 38007db0 | 5–115 | 5 (5+0) | 4 / 1 | 2 / 1 | 4 / 4 / 6 | 1 / 0 | 0 | 2 | 2 | 27 / 2,781,646 |
| cbebaa4b | 14–1936 | 153 (138+15) | 151 / 2 | 3 / 2 | 151 / 151 / 141 | 0 / 0 | 0 | 2 | 0 | 29 / 12,873,120 |
| d35bdbdc | 15–1931 | 175 (164+11) | 173 / 2 | 3 / 2 | 173 / 173 / 166 | 0 / 0 | 0 | 0 | 0 | 24 / 13,143,562 |
| c7f57c3e | 4–480 | 17 (15+2) | 15 / 2 | 4 / 3 | 15 / 15 / 20 | 2 / 0 | 1 | 6 | 1 | 32 / 5,385,355 |
| 62593bfd | 12–1919 | 27 (24+3) | 25 / 2 | 4 / 3 | 26 / 24 / 30 | 2 / 0 | 1 | 7 | 0 | 35 / 6,396,532 |
| 269e22fb | 7–1929 | 74 (66+8) | 71 / 3 | 4 / 3 | 71 / 71 / 72 | 2 / 1 | 2 | 51 | 2 | 35 / 8,308,626 |
| 135a2760 | 3–1884 | 33 (28+5) | 31 / 2 | 4 / 3 | 32 / 31 / 31 | 1 / 0 | 1 | 4 | 0 | 32 / 6,088,734 |
| 80a900e0 | 13–441 | 21 (18+3) | 19 / 2 | 4 / 3 | 19 / 19 / 19 | 1 / 1 | 1 | 5 | 1 | 32 / 5,070,391 |
| 8b7bacbf | 9–1918 | 43 (37+6) | 40 / 3 | 4 / 3 | 41 / 40 / 39 | 4 / 3 | 2 | 11 | 0 | 34 / 6,928,275 |
| 71e489b6 | 2–1739 | 37 (33+4) | 35 / 2 | 4 / 3 | 36 / 35 / 39 | 2 / 0 | 2 | 17 | 0 | 32 / 6,686,078 |
| 136b0064 | 11–1924 | 26 (23+3) | 23 / 3 | 4 / 3 | 24 / 23 / 24 | 1 / 1 | 2 | 0 | 0 | 27 / 5,593,722 |
| 7666fa5d | 10–914 | 24 (18+6) | 21 / 3 | 4 / 3 | 21 / 21 / 19 | 2 / 0 | 1 | 9 | 1 | 32 / 5,538,467 |
| 53fb4810 | 8–983 | 18 (16+2) | 15 / 3 | 4 / 3 | 15 / 15 / 19 | 1 / 1 | 0 | 1 | 1 | 31 / 5,813,966 |

The 36 assigned partial response sequences are:

* a395ee82: 89, 99, 149; 247ef758: 108, 114, 147; 38007db0: 115.
* cbebaa4b: 179, 1936; d35bdbdc: 178, 1931; c7f57c3e: 84, 480.
* 62593bfd: 71, 1919; 269e22fb: 81, 87, 1929; 135a2760: 212, 1884.
* 80a900e0: 174, 441; 8b7bacbf: 92, 96, 1918; 71e489b6: 106, 1739.
* 136b0064: 186, 201, 1924; 7666fa5d: 325, 362, 914; 53fb4810: 206, 224, 983.

All 36 assigned partials have result receipts with complete=false; none is a
missing result directory. Usage is absent on 14 of the 682 assigned turns. The
partial body is an observed prefix and cannot prove what the missing SSE tail
would have contained.

## Findings

### 1. Two unbounded no-write rescue loops are the dominant avoidable cost

cbebaa4b ends with a 212-byte solver.py stub, SHA-256 prefix
aac52ca38db07660, identical to the d35bdbdc final stub. It has 153 HTTP turns,
151 unique event steps, 141 event tools, no write or edit event, no direct
tests.py execution, no retained record, and no solver_done marker. Its event
tokens total 3,969,652, and its assigned HTTP duration sum is 3,134.410
seconds. The two partial tails are sequences 179 and 1936. Its rescue trace
repeats exact command/output groups nine, eight, eight, four, and four times;
the repeated commands are large bash Python analyses of connected components,
object anchors, and movement deltas.

d35bdbdc has the same unchanged 212-byte solver stub and SHA-256, 175 HTTP
turns, 173 unique event steps, 166 event tools, zero writes or edits, zero
direct tests, no journal rows, no retained record, and no solver_done marker.
Its event tokens total 4,439,345, and its assigned HTTP duration sum is
3,085.337 seconds. The partial tails are 178 and 1931. Its rescue trace repeats
one endpoint/ring analysis command 36 times and a closely related touching-5
analysis 23 times, then repeats several smaller variants.

Together these two tasks account for 324 steps, 307 event tools, 8,408,997
unique-event token units, and 6,219.746 seconds of summed upstream request
duration. The duration and token totals are concurrent accounting; they are an
upper-bound cost-at-risk for the tails, not 6,219 seconds of wall-clock time.
The exact repeated command counts are the falsifiable signal. A fair
counterfactual cannot be inferred from a retrospective trace, so the full tail
is reported as avoidable-cost opportunity rather than claimed savings.

Both tasks had already read solver.py and tests.py in their initial root
response. Their behavior therefore does not reduce to first-turn workspace
discovery. The stronger mechanism is harness enforcement: the plan explicitly
sets no_write_rescue_timeout=inf and max rescue steps to zero, so the rescue
stage has no finite progress budget even after repeated identical diagnostics.
The user-facing task prompt says to write a solver, run the training verifier,
and stop after training success, but those instructions are not a controller
guard.

### 2. Explicit helper traces timed out without a usable result

Only 62593bfd and 269e22fb contain explicit rlm_calls.jsonl helper traces; the
other .sandbox/opencode.events.jsonl files are exact repair/rescue aliases, not
new delegated helper trajectories. Each explicit helper file has a started row
and a finished row. Both finished rows have finish_reason=null, usage={},
usage_incomplete=true, empty content, and TimeoutError: timed out after about
90.0 seconds.

The 62593bfd helper prompt is 2,059 characters and asks for a vertical
top-or-bottom translation rule. The 269e22fb helper prompt is 3,930 characters
and asks for 20x20 outputs reconstructed from variable-position crops after
several dead-end hypotheses. Neither helper returned content that could drive
the solver. The measured helper timeout accounting is about 180 seconds total.
This is a helper lifecycle and fallback problem; the prompt-specific choice to
delegate a difficult hypothesis may contribute, but the trace does not support
a quality or score conclusion.

### 3. Writes and training feedback are unevenly gated

The unique event scan finds 17 direct tests.py executions. Concrete training-only
feedback includes TypeError on a395ee82, IndexError and mismatches on
247ef758, a 120-second shell timeout on 62593bfd, KeyError on 136b0064,
NotImplementedError on 80a900e0, and 0.9023 training accuracy with mismatches
on 7666fa5d. These are development signals only; no query outputs were used.

The records file contributes 11 assigned rows across eight task IDs, all with
training_verified=true and source_written=true. Seven assigned tasks have no
retained record: cbebaa4b, d35bdbdc, 62593bfd, 135a2760, 8b7bacbf, 71e489b6,
and 136b0064. No copied tree contains solver_done.json. A record flag is useful
coverage evidence, but it cannot replace a missing final trace tail or an
independently auditable completion marker.

### 4. Full prompt batching guidance helps discovery inconsistently

The captured system prompt is the full 9,876-character OpenCode prompt,
SHA-256 26886ffef8b1ed04dc9d50e145764221580216594af9ac596304e332bab96906.
The forwarded prompt has the same hash and no filter removal; this is not a
prompt-ablation arm. The first 15 initial root responses issued 38 tool calls,
128,048 prompt tokens, 1,361 completion tokens, and 215.573 seconds of summed
request duration. Eight of 15 initial responses read both solver.py and
tests.py. Seven of 15 second root responses read either routine file.

The full prompt contains an explicit independent-tool batching rule, but the
rule did not produce both routine reads on every first response. The two
unbounded no-write tasks did read both files initially, so adding more prompt
wording is unlikely to cure that mechanism. The prompt-specific, falsifiable
fix is a single concrete initial-read instruction: after the workspace listing,
issue independent reads of solver.py, tests.py, and training metadata in one
response when available. On a fresh matched development panel, measure at
least 7/15 first turns containing both reads while keeping prompt growth below
the current full-prompt cost. Separately measure no-write tails and verifier
receipts; do not use this audit to infer score effects.

## Harness versus prompt classification

The evidence supports the following separation:

* Harness or lifecycle: infinite rescue timeout with zero max rescue steps,
  failure to stop on exact repeated diagnostic input/output, helper timeout
  rows with no usable fallback, no atomic solver_done receipt, and external
  budget termination before natural completion. These mechanisms are directly
  visible in plan, event, helper, and budget metadata.
* Prompt scheduling: first-turn batching is uneven despite the generic
  independent-tool sentence; a concrete same-response read instruction is a
  testable improvement. The full generic OpenCode persona also spends context on
  policies that were not invoked by the captured bash/read/write/edit stream.
* Solver-specific behavior: the actual ARC hypotheses, mismatches, and
  verifier errors vary by task. This audit records those facts but does not
  turn them into a query score or model-quality claim.

## Falsifiable fixes

1. Add a progress watchdog to rescue. After two consecutive model turns with no
   solver.py content hash change and no new diagnostic signature, force one
   executable candidate plus tests.py, then stop or cap rescue. Count filesystem
   hashes as well as explicit write/edit tools so shell writes cannot evade the
   guard. Acceptance: no unbounded no-write tail, no unchanged stub after a
   rescued task, and a bounded repeated-command count. Preserve a late
   verifier exception by allowing a reset when a new candidate or new verifier
   evidence appears.
2. Make helper timeouts terminal for that helper attempt. Emit the timeout,
   elapsed seconds, and empty-result state atomically; suppress immediate
   identical retries and return control to local candidate/test work.
   Acceptance: every helper attempt has a terminal receipt, no silent empty
   result, and lower helper-timeout cost on a paired development panel.
3. Gate delivery on a candidate plus a verifier receipt. Preserve the prior
   solver, write the new candidate, run the unchanged training verifier, and
   emit solver_done.json with candidate hash, test output hash, and timestamp.
   Acceptance: records, filesystem state, and marker agree for every retained
   candidate.
4. Preserve partial-tail semantics in the capture finalizer. Always emit
   result metadata, cancellation reason, observed byte count, and body hash for
   a BrokenPipe or SIGTERM tail, including zero-byte tails. Acceptance: no
   missing result directories under forced cancellation and no false complete
   flag.
5. Separate queue/startup termination from run-budget reporting. Either start
   the owned budget after startup or retain the current conservative rule while
   marking the run invalid for score comparison. Acceptance: natural completion
   is required before any score or promotion statement.

## Limits and artifacts

This audit does not claim a score effect, full-hour score, promotion, or
general solver quality. Summed token and duration fields are concurrent trace
accounting. Partial responses expose prefixes only. Training verification is
label-safe development evidence, and no query gold labels or predictions were
read. The remote run, active GH200 work, and shared source were left untouched.

The complete per-file hashes, event alias links, stage/request coverage,
partial-body details, helper rows, prompt hashes, records, integrity receipts,
and budget fields are in
docs/experiments/opencode_trace_audit_c15_repeat_first15_20260914.coverage.json.
