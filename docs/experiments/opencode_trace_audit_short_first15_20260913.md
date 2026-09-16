# Trace audit: short-prompt first 15 public-eval tasks

This audit covers the first 15 frozen task IDs assigned to the short-prompt arm of
opencode_rlm27_prompt_short_n30_c16_20260913_v1:

`a395ee82, 247ef758, 38007db0, cbebaa4b, d35bdbdc, c7f57c3e, 62593bfd,
269e22fb, 135a2760, 80a900e0, 8b7bacbf, 71e489b6, 136b0064, 7666fa5d,
53fb4810`.

The frozen bundle is at
/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_short_n30_c16_20260913_v1_prepared/bundle.
The local pilot records are at
/home/jcole75/arc2026/eval_out/opencode_rlm27_prompt_short_n30_c16_20260913_v1/text/pilot/records.json.
The raw short capture is at
/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_short_n30_c16_20260913_v1_capture_archive/http_capture.
The matched legacy control capture is at
/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c16_disjoint_20260913_v4/text/http_capture.

## Method and coverage

I grouped every POST capture by its x-session-id, anchored each assigned session
to its initial task request, and parsed every available SSE response body in
sequence. Tool calls were reconstructed by index, including calls whose arguments
arrived over multiple SSE chunks. I inspected prompts, request metadata, tool-call
arguments, response completion state, timestamps, token usage, and the retained
pilot record fields. I did not use gold query outputs, hidden labels, or scores to
diagnose any behavior.

The short archive contains 1,434 POST directories. 1,373 responses are complete
and 61 are explicit BrokenPipe tails with response.body.partial; every directory
has request.json, request.body, result.json, and either response.body or
response.body.partial. All 2,868 request/response body hashes agree with the
corresponding result.json metadata. The 61 partial responses are therefore trace
gaps at the response tail, rather than missing files. Ten partials lasted longer
than 60 seconds and three longer than 300 seconds, but those durations are
per-request upstream durations and must not be summed as wall-clock loss.

The 15 assigned sessions account for 704 HTTP model turns and 710 reconstructed
tool calls. 668 assigned responses are complete and 36 are partial; all 36 have
response.body.partial and result.json complete=false. Usage metadata is present
for 683 of the 704 turns. The assigned sessions cover the full initial request for
each task, but some continuations terminate in a partial tail. The archive has no
missing assigned request directory.

| task | HTTP turns | complete | partial sequences | tool calls | write/edit calls | retained records |
|---|---:|---:|---|---:|---:|---:|
| a395ee82 | 27 | 24 | 93, 103, 469 | 29 | 7 | 1 (test 0) |
| 247ef758 | 17 | 15 | 243, 402 | 17 | 4 | 2 (tests 0,1) |
| 38007db0 | 23 | 20 | 117, 131, 306 | 24 | 5 | 2 (tests 0,1) |
| cbebaa4b | 128 | 126 | 206, 1426 | 117 | 0 | 0 |
| d35bdbdc | 31 | 29 | 264, 1237 | 39 | 8 | 3 (tests 0,1,2) |
| c7f57c3e | 35 | 33 | 214, 1193 | 34 | 5 | 1 (test 0) |
| 62593bfd | 19 | 16 | 285, 327, 577 | 17 | 1 | 2 (tests 0,1) |
| 269e22fb | 221 | 220 | 1424 | 213 | 0 | 0 |
| 135a2760 | 32 | 29 | 112, 123, 1166 | 41 | 2 | 0 |
| 80a900e0 | 28 | 25 | 121, 144, 1103 | 29 | 3 | 1 (test 0) |
| 8b7bacbf | 50 | 47 | 171, 197, 1421 | 49 | 1 | 0 |
| 71e489b6 | 33 | 31 | 135, 1409 | 38 | 3 | 0 |
| 136b0064 | 14 | 12 | 270, 454 | 15 | 2 | 1 (test 0) |
| 7666fa5d | 31 | 28 | 195, 221, 1355 | 31 | 1 | 0 |
| 53fb4810 | 15 | 13 | 280, 424 | 17 | 3 | 1 (test 0) |

The pilot records file contains 19 records for nine of the assigned task IDs.
Eighteen retained records have training_verified=true and source_written=true.
The retained 53fb4810 record has training_verified=false and source_written=false
with no error string; the other six assigned IDs have no retained record in this
copy. This is a record-coverage limitation, not evidence that those six tasks
failed. The retained records report rlm.helper_calls=0. No delegated Task/helper
call is present in the raw short SSE tool stream; the stream only contains bash,
read, write, and edit calls. The remote scratch workspaces named in retained
records are not mounted in the local output, so their filesystem contents cannot
be audited beyond the captured requests and responses.

## Prompt comparison and serial workspace discovery

The actual first captured system prompts are recorded in
/home/jcole75/arc2026/eval_out/opencode_rlm27_prompt_short_n30_c16_20260913_v1/SYSTEM_PROMPT.json
and
/home/jcole75/arc2026/eval_out/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1/SYSTEM_PROMPT.json.
The short prompt is 1,846 characters, SHA-256
adc8ddcbcf9614e0b35f0c9ffc37a4ca38d9ce53d59526fc7e8f64a875c663a5. It is a
focused ARC contract: inspect training examples, write transform(grid), keep
query inputs for reasoning only, and stop when training passes. The legacy prompt
is 9,876 characters, SHA-256
b32ac40d6b93548cf0915aa9ab7eb9de9890bff6b6b38bbee8cc67c0ae4f9f44. It adds the
generic opencode persona, webfetch and Task-tool policy, a concise four-line
response rule, comment and style rules, lint/typecheck requirements, and an
explicit instruction that independent tool calls must be batched.

The raw paired evidence for d35bdbdc is direct. In short capture sequence 000001,
/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_short_n30_c16_20260913_v1_capture_archive/http_capture/000001_post_2e3b96fc12/response.body
contains one initial bash call, ls -la /workspace. In legacy capture sequence
000001,
/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c16_disjoint_20260913_v4/text/http_capture/000001_post_2e3b96fc12/response.body
contains the same listing plus independent reads of solver.py and tests.py in
the same model response.

The first-turn comparison for all 15 matched task sessions is below. A routine
read means that the reconstructed tool arguments mention solver.py or tests.py;
the second-turn column reports whether either file was read in the next model
response.

| task | short first (sequence/calls) | legacy first (sequence/calls) | short second routine read | legacy second routine read |
|---|---|---|---|---|
| a395ee82 | 9 / 1 | 9 / 2 | yes | yes |
| 247ef758 | 11 / 1 | 8 / 2 | yes | yes |
| 38007db0 | 7 / 1 | 4 / 1 | yes | yes |
| cbebaa4b | 10 / 2 | 13 / 3 | yes | no |
| d35bdbdc | 1 / 1 | 1 / 3 | yes | no |
| c7f57c3e | 15 / 1 | 12 / 2 | yes | yes |
| 62593bfd | 2 / 1 | 14 / 2 | yes | yes |
| 269e22fb | 13 / 3 | 6 / 3 | no | no |
| 135a2760 | 12 / 1 | 15 / 3 | yes | no |
| 80a900e0 | 8 / 1 | 16 / 3 | yes | no |
| 8b7bacbf | 14 / 3 | 3 / 2 | no | yes |
| 71e489b6 | 4 / 1 | 11 / 3 | yes | no |
| 136b0064 | 6 / 1 | 2 / 3 | yes | no |
| 7666fa5d | 16 / 1 | 10 / 2 | yes | yes |
| 53fb4810 | 5 / 1 | 5 / 2 | yes | yes |

Short initial responses issued 20 tool calls: 13 tasks issued only the listing,
cbebaa4b added a workspace read, and 269e22fb and 8b7bacbf read solver.py and
tests.py immediately. Legacy initial responses issued 36 calls: seven tasks read
both routine files, six read one of them, two did not read either. Thus the
short arm generated 13/15 second-turn routine discoveries, compared with 8/15 in
the legacy arm. The short routine second turns consumed 98.340 seconds of model
decode duration and 1,741 completion tokens in aggregate (7.565 seconds and 134
completion tokens per turn). The legacy routine second turns consumed 63.977
seconds and 765 completion tokens (7.997 seconds and 95.6 tokens per turn).
These are sums of request durations, not wall-clock time.

The legacy prompt costs more even where its extra calls help. Across the first
15 responses, short initial calls used 102,098 prompt tokens, 856 completion
tokens, 20 tool calls, and 203.803 seconds of model duration. Legacy used
128,048 prompt tokens, 1,388 completion tokens, 36 tool calls, and 242.108
seconds. The matched prompt-token difference is exactly 1,730 per task; the
legacy initial-duration increase is 38.305 seconds total, or 2.554 seconds per
task. The evidence supports a narrow causal mechanism: removing the generic
parallel-tool instruction increases serial discovery of routine files, while the
long prompt adds decode and context cost. It does not show that the generic
boilerplate improves solving quality.

Some legacy calls are useful parallel discovery and should not all be labeled
waste. The clearly redundant examples are a395ee82 sequence 9, which reads the
workspace and autonomous-artifact-contract.txt but neither solver.py nor tests.py
before the next turn reads all four files, and 269e22fb sequence 6, whose bash
call combines ls with cat autonomous-artifact-contract.txt even though the
contract is already in the system prompt. The remaining extra calls are mostly
productive routine reads. The generic Task-tool, webfetch, lint/typecheck,
four-line-output, and comment guidance is unrelated to this ARC workspace and
was not used by the captured tool stream; it is context and scheduling noise.

The falsifiable prompt fix is to retain the short ARC contract and add one
specific sentence: after the initial workspace listing, issue independent reads
of solver.py, tests.py, and the training-data metadata in the same response when
they are available. On the same frozen panel and seed, this should reduce the
short arm's routine second-turn rate from 13/15 toward the legacy 8/15 or lower
without importing the legacy persona. A useful acceptance metric is at least
7/15 first turns containing both solver.py and tests.py, while keeping initial
prompt growth below the legacy 1,730-token increase.

## Findings in the longer trajectories

The first-turn scheduling effect is separate from two severe no-write loops.

* 269e22fb has 221 HTTP turns and 213 tool calls, including 209 bash calls and
  no write or edit call. Its initial turn already read solver.py and tests.py;
  the next turn read arc_data.json and README.md. It then runs 191 distinct
  exploratory REPL/bash commands, with one diagonal-consistency command repeated
  15 times. Its response text explicitly says “I've been looping” at sequence 521,
  “I've been stuck in a loop” at sequence 631, and “This is a 2D cellular
  automaton” at sequence 526, but the trace continues
  through sequence 1424, whose 55,266-byte response is a BrokenPipe partial.
  The aggregate upstream model durations are 3,044.664 seconds and completion
  usage is 143,759 tokens; the large duration is concurrent-request accounting,
  not a claim of 50 minutes of wall time. There is no retained pilot record.

* cbebaa4b has 128 HTTP turns and 117 tool calls, including 111 bash calls and
  no write or edit call. Sequence 83 is a 563.99-second text-only response;
  later objective summaries repeatedly restate the same pin-docking hypothesis.
  At sequence 218 the model says it will commit the docking hypothesis, but the
  subsequent requests remain REPL/bash analysis and never write solver.py. The
  trace ends at sequence 1426 with a partial response and no retained record.
  Aggregate upstream model durations are 3,185.932 seconds, with 148,408
  completion tokens and 3,037,343 prompt tokens.

These are not explained by the initial parallel-read ablation: 269e22fb already
performed both routine reads in its first response, and cbebaa4b reached a full
routine read in its second response. The user task prompt already says to replace
the stub and run tests after the initial reads, so the missing control is a
general diagnostic-stop guard rather than more task-specific ARC hints. A
falsifiable harness fix is to count consecutive diagnostic turns after the first
workspace reads and, after two turns without a solver.py write, require a rough
executable hypothesis, run tests.py, and then refine. Measure zero-write tails,
training verification, and total tool calls on a fresh matched panel; do not
allow the guard to execute query inputs.

The remaining partial tails are mixed. Some occur after writes or repeated
training verification and may be client cancellation/compaction; others end
while a model is still reasoning. For example, 135a2760 sequence 1166 is an
unfinished 2,621,440-byte response lasting 633.559 seconds, and 7666fa5d
sequence 1355 is a 720,896-byte partial lasting 201.460 seconds. Those tails
must remain marked incomplete. The archive is sufficient to audit available
content, but not to assert final solver state for the six tasks without retained
records.

## Guidance classification and gaps

Useful legacy guidance is narrowly identifiable: the explicit independent-tool
batching rule is consistent with the 7/15 first turns that read both routine
files, compared with 2/15 under the short prompt. The short prompt's ARC-specific
rules are also useful: no query execution, training-only verification, and a
clear stop condition. Retain these constraints.

Unhelpful or confusing material is the generic opencode persona and policy text:
webfetch/Task-tool instructions for an offline workspace, four-line response
limits, comment/style rules, and lint/typecheck demands. They consume 1,730
prompt tokens per first turn and cause at least the contract-only reads observed
in a395ee82 and 269e22fb. The data does not justify claiming that every extra
legacy read is waste; routine parallel reads are useful.

Missing guidance is an explicit same-response initial-read hint and a hard
no-write diagnostic budget. The first is supported by the paired first-turn
counts. The second is supported by 269e22fb and cbebaa4b, where the existing
stop wording did not stop hundreds of analysis calls. Both fixes can be tested
without looking at query labels or gold outputs.

The principal evidence gaps are: response tails for 36 assigned partial turns,
no local scratch workspaces, no retained records for cbebaa4b, 269e22fb,
135a2760, 8b7bacbf, 71e489b6, and 7666fa5d, and no usage metadata on 21
assigned turns. The adjacent JSON receipt records these gaps and the exact
capture sequences. No running or queued GPU job was touched.
