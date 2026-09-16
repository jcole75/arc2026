# Trace audit: legacy-repeat first 15 public-eval tasks

This audit covers the first 15 frozen task IDs of
`opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1`:

`a395ee82, 247ef758, 38007db0, cbebaa4b, d35bdbdc, c7f57c3e, 62593bfd, 269e22fb, 135a2760, 80a900e0, 8b7bacbf, 71e489b6, 136b0064, 7666fa5d, 53fb4810`

The frozen bundle is at
`/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1_prepared/bundle`. The raw capture archive is at
`/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1_capture_archive/http_capture`. Assigned remote scratch trees were copied to
`/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1_capture_archive/scratch_assigned` with an SSH tar stream; the original GH200
run was left untouched. The local pilot records are at `/home/jcole75/arc2026/eval_out/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1/text/pilot/records.json`.

## Method and scope

I grouped every captured POST by its session affinity, identified the 15 assigned
root sessions and their compaction requests, and read the available request body,
SSE response body, partial SSE tail, result metadata, prompt, tool calls/results,
finish reasons, timestamps, and usage. Every unique trajectory event payload in
root, repair, rescue, and helper logs was read sequentially; exact duplicate event
payloads were hashed once and linked to every alias. I also inspected the retained
training-verifier feedback and generated candidate writes. Query inputs were treated
as private signatures only; no query gold labels, test predictions, or scores were
used.

The assigned scratch copy has 473 regular files and 109,982,763 bytes. The trace subset (event/raw/REPL/journal/helper files) is hashed in the adjacent coverage JSON. It contains 55 event-log appearances, 40 unique event-content SHA-256 hashes and 15 exact duplicate aliases. The unique event review covers 3,564 events, 1,084 step starts, 1,083 step finishes, 1,092 tool-use events, 26 writes, 9 edits, and 21 actual `python3 tests.py` executions. Their summed `step_finish` token counters are 27,727,765; these are trace accounting units, not wall-clock time.

## Capture coverage and gaps

The archive scan found 1,639 POST directories with 1,639 `request.json`, 1,639 request bodies, 1,631 result files, 1,570 complete-body files, and 69 partial-body files. The adjacent manifest covers 6,549 files and 314,861,186 bytes with transfer exit 0; all 3,262 request/response body hashes checked against result metadata matched.

The integrity receipt reports 1,570 complete results and 61 explicit `BrokenPipeError` partials. The direct archive scan adds eight request directories without `result.json`; these account for eight of the 69 partial files, so the receipt's 61 partial count is result-file-backed only. In the assigned scope there are 1,119 HTTP turns (1,045 root and 74 compaction), 1,083 complete bodies, and 36 partial tails. Four assigned tails lack result metadata: `cbebaa4b` sequence 1638 (0 bytes), `62593bfd` sequence 1637 (0 bytes), `8b7bacbf` sequence 1634 (0 bytes), and `7666fa5d` sequence 1538 (524,288 bytes). The other 32 assigned partials have result metadata and `BrokenPipeError`; all partial details, sizes, hashes, and durations are in the coverage JSON.

| task | root + compaction HTTP turns | complete / partial (missing-result sequences) | canonical stages: events / steps / tools; writes, edits, tests | event step tokens | retained records |
|---|---:|---:|---|---:|---:|
| a395ee82 | 7+3=10 | 8 / 2 (none) | rescue 8/2/1 w1 e0; solver 21/6/8 | 221,939 | 1 |
| 247ef758 | 18+2=20 | 18 / 2 (none) | repair 41/11/10 w1 e0 t2; rescue 4/1/1 w1 e0; solver 21/6/9 | 463,871 | 2 |
| 38007db0 | 53+2=55 | 54 / 1 (none) | rescue 169/48/45 w6 e3 t7; solver 21/6/9 | 1,319,665 | 2 |
| cbebaa4b | 234+15=249 | 248 / 1 (1638) | rescue 742/242/232; solver 23/6/8 | 6,509,249 | 0 |
| d35bdbdc | 10+2=12 | 9 / 3 (none) | repair 7/2/2 w1 e0 t1; rescue 4/1/1 w1 e0; solver 23/6/8 | 188,258 | 3 |
| c7f57c3e | 33+5=38 | 35 / 3 (none) | repair 38/9/14 w1 e0 t1; rescue 63/20/18 w1 e0; solver 19/6/7 | 817,395 | 1 |
| 62593bfd | 22+4=26 | 23 / 3 (1637) | repair 55/16/12; rescue 3/1/1 w1 e0; solver 20/6/8 | 610,430 | 0 |
| 269e22fb | 443+12=455 | 454 / 1 (none) | rescue 1357/448/439; solver 24/6/8 | 12,136,376 | 0 |
| 135a2760 | 33+3=36 | 33 / 3 (none) | repair 91/25/25 w1 e1 t4; rescue 7/2/3 w1 e0; solver 22/6/7 | 730,223 | 0 |
| 80a900e0 | 13+2=15 | 12 / 3 (none) | repair 18/5/5 w1 e0 t1; rescue 4/1/1 w1 e0; solver 22/6/8 | 262,766 | 1 |
| 8b7bacbf | 101+12=113 | 111 / 2 (1634) | rescue 433/105/107; solver 20/6/8 | 2,806,994 | 0 |
| 71e489b6 | 22+2=24 | 21 / 3 (none) | repair 45/13/12 w1 e1 t2; rescue 8/2/3 w1 e0; solver 21/6/7 | 403,501 | 2 |
| 136b0064 | 23+1=24 | 21 / 3 (none) | repair 33/9/9 w2 e4 t2; rescue 20/6/8 w1 e0; solver 22/6/7 | 414,912 | 1 |
| 7666fa5d | 25+4=29 | 26 / 3 (1538) | repair 74/19/21 t1 starts20; rescue 3/1/1 w1 e0; solver 20/6/8 | 573,451 | 0 |
| 53fb4810 | 8+5=13 | 10 / 3 (none) | repair 8/2/1 w1 e0; rescue 7/2/1 w1 e0; solver 23/6/9 | 268,735 | 1 |

All assigned root stages reached six completed solver steps under the configured
`max_unmodified_solver_steps=6`. No assigned scratch tree contains
`solver_done.json`. Twelve rescue stages wrote `solver.py`, but only
`38007db0` ran a real `python3 tests.py` in its rescue stage; a rescue write by
itself is not a training-pass receipt. The records file has 22 records overall,
14 for assigned tasks across nine task IDs; 12 assigned records report
`training_verified=true` and `source_written=true`, while six assigned IDs have no
retained record. Those record fields are evidence coverage, not a substitute for
missing trace tails or a solver marker.

## Prompt batching and repeated discovery

The captured legacy root system prompt is 9,876 characters, SHA-256
`b32ac40d6b93548cf0915aa9ab7eb9de9890bff6b6b38bbee8cc67c0ae4f9f44`. It includes the generic OpenCode
persona, webfetch/Task policy, response-format/style/lint guidance, and an explicit
independent-tool batching instruction. The short reference prompt used for the
paired comparison is 1,846 characters, SHA-256
`adc8ddcbcf9614e0b35f0c9ffc37a4ca38d9ce53d59526fc7e8f64a875c663a5`.

The current `legacy_repeat` first-root responses issued 37 parsed tool calls,
128,048 prompt tokens, 1,491 completion tokens, and 244.770296 seconds of summed
upstream request duration. The short arm reference issued 20 calls, 102,098
prompt tokens, 856 completion tokens, and 203.802805 seconds. Thus this legacy
capture adds 25,950 prompt tokens (+1,730 per task), 17 initial calls, 635
completion tokens, and 40.967491 seconds of per-request duration. Duration sums
are concurrent upstream accounting, not wall-clock time. The current numbers are
computed from this `legacy_repeat` capture; the older `ctx65k` comparison table in
the short-arm report is a separate archive and should not be mixed with them.

| task | legacy first sequence / calls | both solver.py + tests.py in first response | second root sequence / calls | routine solver/tests read in second response |
|---|---:|---|---:|---|
| a395ee82 | 16 / 2 | no | 31 / 3 | yes |
| 247ef758 | 12 / 3 | yes | 26 / 2 | no |
| 38007db0 | 6 / 3 | yes | 28 / 2 | no |
| cbebaa4b | 11 / 2 | no | 20 / 2 | yes |
| d35bdbdc | 2 / 3 | yes | 32 / 2 | no |
| c7f57c3e | 9 / 2 | no | 18 / 2 | yes |
| 62593bfd | 5 / 2 | no | 19 / 2 | yes |
| 269e22fb | 1 / 2 | no | 17 / 3 | yes |
| 135a2760 | 4 / 2 | no | 22 / 3 | yes |
| 80a900e0 | 15 / 3 | yes | 29 / 2 | no |
| 8b7bacbf | 3 / 2 | no | 21 / 2 | yes |
| 71e489b6 | 8 / 3 | yes | 27 / 2 | no |
| 136b0064 | 10 / 3 | yes | 33 / 2 | no |
| 7666fa5d | 14 / 2 | no | 23 / 2 | yes |
| 53fb4810 | 7 / 3 | yes | 25 / 1 | no |

Seven of 15 legacy first responses batch both routine files, versus two of 15 in
the short reference. Eight of 15 legacy second root responses read either routine
file, versus 13 of 15 in the short reference. The evidence supports a narrow
scheduling effect: the explicit batching sentence reduces serial routine discovery,
while the long generic prompt increases context/prefill and response cost. It does
not establish a quality or score effect. The useful part of the legacy guidance is
therefore the one initial-read rule; the generic webfetch/Task/style/lint text was
not invoked by these traces.

A falsifiable prompt change is to keep the short ARC contract and add one sentence
that, after the initial listing, independent reads of `solver.py`, `tests.py`, and
training metadata should be issued in one response. On a fresh paired panel/seed,
accept it only if at least 7/15 first turns contain both routine reads, initial
prompt growth stays below 1,730 tokens per task, and candidate verification plus
score-time are measured separately.

## General findings

### Unbounded no-write rescue loops

`cbebaa4b` is the clearest unchanged-diagnostic loop. Its canonical
`.sandbox/no_write_rescue.events.jsonl` (SHA-256
`0b93f99b443ff25af2a7f9dc4709fedad24a04a70d1625f27c7309f676443d9e`)
has 242 completed steps and 229 tool calls across lines 1–742, with zero writes,
zero edits, and zero actual verifier invocations. The same coordinate-print command
with output hash `4f673b3fe4cf...` occurs 29 times (28 repeats; event lines 374,
383, 401, 426, 444, 447, 459, 465, then through 738), and the same
`comps(g,color)` REPL command/output occurs 21 times (20 repeats; lines 322, 377,
410, 413, 435, 456, 468, 471, then through 741). The rescue tail consumes
6,416,602 step-finish token units. Its run-level HTTP duration sum is 3,053.525
seconds, which is not a wall-clock claim.

`269e22fb` is larger. Its canonical rescue log (SHA-256
`564a9ac03daa5e4c67eadf279b6f247414b1ae96e7760a350a570a8e361938a8`)
has 448 completed steps and 439 tool calls across lines 1–1,357, with zero writes,
zero edits, and zero verifier invocations. Three exact command/output groups account
for 297 repeat occurrences: 112 calls of the input/output comparison (lines 158
through 1,341), 94 calls of a `train[4]` horizontal-shift comparison (lines 97
through 1,353), and 94 calls of the matching `out[:8][:10]` comparison (lines 103
through 1,356). The rescue tail consumes 12,025,613 step-finish token units; its
run-level HTTP duration sum is 2,883.714 seconds. This task had already performed
routine initial reads, so the loop is independent of the first-turn batching effect.

`8b7bacbf` is a smaller but still material no-write tail: 105 completed steps,
107 tool calls, zero writes/edits/verifier invocations, and 2,694,107 event token
units in lines 1–433. A `walls_components` REPL analysis repeats ten times (nine
repeats at lines 322, 330, 338, 346, 350, 354, 366, 374, 378, 414), while
`solver.py`, `tests.py`, and README reads recur. It is less dominated by one exact
command than the two larger loops, so a watchdog should permit a small window for
new signatures before forcing code/test progress.

These three tasks are an affected count of 3/15 and a direct cost of 795 completed
no-write rescue steps, 775 tool calls, and 21,136,322 event token units. The most
conservative avoidable-cost bound is the full rescue tail; the exact-repeat counts
are the falsifiable mechanism signal. The configured run has
`no_write_rescue_timeout=inf` and `no_write_rescue_max_steps=0`, so it supplies no
finite guard. A general fix is a progress watchdog that fires after two identical
command/output pairs or two diagnostic turns without a `solver.py` change, forces
one rough candidate plus `python3 tests.py`, and then stops or caps rescue attempts.
The experiment must preserve a late-verification exception: `38007db0` is a useful
counterexample, with rescue lines 9, 25, 36, 47, 58, 69, and 161 running the
training verifier; line 161 reports both training pairs passed, and text line 164
summarizes the verified conflict-rule fix. A universal early cutoff would destroy
this productive late path.

### Candidate writes without a final verifier receipt

The rescue stage wrote `solver.py` for 12/15 assigned tasks, but only
`38007db0` executed `python3 tests.py` in that stage. Examples of concrete repair
feedback are `247ef758` repair line 2 / HTTP sequence 122 (training mismatch),
`c7f57c3e` repair line 2 / sequence 243 (`list.append()` TypeError),
`136b0064` repair line 2 / sequence 259 (`_shape_pattern` arity TypeError), and
`7666fa5d` repair line 2 / sequence 83 (training mismatch). Other repair logs show
similar training-only mismatches before a later write. Several rescue stages then
write a candidate without a test execution, and none leaves `solver_done.json`.
The exact write/test/stopping inventory is in the coverage JSON.

The general fix is an atomic candidate-delivery gate: preserve the previous
candidate, write `solver.py`, run the unchanged training verifier, and require
`solver_done.json` or an equivalent receipt before accepting the candidate. This
can be falsified on a matched panel by measuring time to first verified candidate,
verified-candidate coverage, and final outputs without query labels. It should
retain a late productive path like `38007db0` rather than impose a universal step
cutoff.

### RLM helper timeouts

Only `c7f57c3e` and `8b7bacbf` have `rlm_calls.jsonl`. Each makes two helper
attempts (lines 1–4), both ending `TimeoutError: timed out`, for 360.016507
seconds of measured helper timeout accounting and no returned helper content. Treat
one timeout as a negative result for that task, avoid immediately retrying the same
helper family, and fall back to local code/test progress. Compare one-helper versus
two-helper policies on paired development tasks using verifier progress per charged
helper second. The corresponding helper HTTP POSTs are capture sequences 391 and
443 for `c7f57c3e`, and 1222 and 1336 for `8b7bacbf`; all four are partial
`BrokenPipeError` responses with no session header and are inventoried in the JSON.

### Prompt and capture gaps

The partial tails by task are:

`a395ee82` 342,375; `247ef758` 122,938; `38007db0` 81; `cbebaa4b` 1638 [missing result: 1638]; `d35bdbdc` 265,292,584; `c7f57c3e` 243,514,1357; `62593bfd` 93,100,1637 [missing result: 1637]; `269e22fb` 1635; `135a2760` 240,257,1628; `80a900e0` 234,248,711; `8b7bacbf` 229,1634 [missing result: 1634]; `71e489b6` 303,328,874; `136b0064` 259,305,493; `7666fa5d` 83,86,1538 [missing result: 1538]; `53fb4810` 158,181,451

The 32 result-backed tails are explicit `BrokenPipeError` captures. The four
missing-result tails have unknown final SSE state and duration, so no conclusion
about their final model stop is made. Sequence 1538 of `7666fa5d` is a large
524,288-byte partial; sequences 1638/1637/1634 are zero-byte tails. A capture
finally path should always emit result metadata and terminal cancellation state,
including zero-byte tails; a forced BrokenPipe smoke test can falsify that fix.

## Guidance classification

Useful guidance is narrow: the ARC-specific training-only/no-query-execution
contract, explicit initial independent reads, a persistent REPL, and a verifier
receipt. The generic legacy persona, webfetch/Task policy, response-format/style/
lint instructions, and comments guidance were not used by any captured tool stream
and add context without evidence of solver benefit.

The main missing control is a finite diagnostic budget. The traces show that first
reads are not the root cause of the two severe loops, and a fixed universal timeout
would be unsafe because `38007db0` improves after multiple failed verifier attempts.
Use progress-aware state change and verifier improvement as the gate.

## Audit accounting and remaining limitations

This audit launched no model inference, GPU job, or remote process and charged 0
competition-inference seconds/tokens. It copied 109,982,763 bytes of assigned
scratch once, hashed the 473 files, read the 40 unique event payloads sequentially,
and reviewed the assigned HTTP requests and tails. Local audit work is kept
separate from the competition clock. The remote run and active/queued GPU jobs were
not touched.

Remaining limitations are explicit: 36 assigned response tails lack a confirmed
final SSE terminator; four lack result metadata; six assigned tasks have no retained
pilot record; no `solver_done.json` appears in the copied scratch; and the task
outputs were not score-checked because query labels were excluded. The adjacent
coverage JSON records each assigned task's request/response range, partial sizes and
hashes, all trace-file hashes/duplicate links, stage line counts, finish reasons,
tokens, helper calls, and retained-record fields.
