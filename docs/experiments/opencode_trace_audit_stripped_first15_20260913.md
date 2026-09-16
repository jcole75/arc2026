# Trace audit: stripped-prompt first 15 public-evaluation tasks

This audit covers the first 15 task IDs in the frozen bundle for
`opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1`, in bundle order:

`a395ee82, 247ef758, 38007db0, cbebaa4b, d35bdbdc, c7f57c3e, 62593bfd,
269e22fb, 135a2760, 80a900e0, 8b7bacbf, 71e489b6, 136b0064, 7666fa5d,
53fb4810`.

The machine-readable coverage receipt is
`docs/experiments/opencode_trace_audit_stripped_first15_20260913.coverage.json`.
The immutable capture archive is
`/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1_capture_archive`.
The copied scratch trees are under
`/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1_capture_archive/scratch_first15`.
The remote scratch source was
`ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1/text/pilot/scratch`.

## Run validity

The run is an infrastructure failure, not a completed 3,600-second comparison.
`BUDGET_RESULT.json` reports `status=infrastructure_failure`,
`reason=systemd_RuntimeMaxSec_included_predecessor_queue_wait`, unit result
`timeout`, and 3,288.3259 seconds from `STARTED` to the systemd controller exit.
The controller ended before the owned budget cutoff and the Docker worker was
then stopped. `score_comparison_valid=false`. This report therefore makes no
claim about a full-hour score effect or a prompt-quality result.

## Method and preservation

I used the frozen task order and mapped every captured POST to its
`x-session-id`, then read each assigned request and response in sequence. For
complete and partial SSE bodies I reconstructed reasoning, content, tool-call
arguments, finish reasons, usage, timestamps, and response gaps. I read every
unique root, repair, rescue, and helper/opencode event trace in each copied
`.sandbox`, plus every `training_repl_journal.jsonl` entry. Exact event-file
content was SHA-256 deduplicated while retaining each occurrence and role.

Only the 15 explicitly assigned remote scratch trees were copied, using an
explicit-name SSH tar stream. The copy did not mutate the remote source or the
active GH200 workload. The 15 local trees contain 465 regular files and
106,262,769 regular-file bytes; remote per-tree regular-file counts and bytes
match exactly. All 15 hidden `.sandbox` directories are present. The remote
trees had 13 transient Unix training sockets; these non-regular sockets were
omitted by tar and are recorded as an expected copy omission. The event trace
inventory contains 56 occurrence files, 41 unique event contents, and 15 exact
aliases. Its canonical occurrence manifest SHA-256 is
`bc1e08bfdc0b50dba3b193ff4a0dc615aa04c0285f0aaaad11a647bb9826fe44`.

The HTTP archive has 1,044 request directories, 1,028 `result.json` files, 976
complete response bodies, 67 `response.body.partial` files, and 16 missing
result files. All 1,044 request-body hashes, 938 forwarded-body hashes, and
1,028 result request/response hashes checked without mismatch. The archive
manifest covers 5,098 files and 303,550,117 bytes with SHA-256
`fd6e710256664e01d1e0cba19c83dccad7efa6294adc97d97d58e78a5c712951`.

The assigned sessions account for 782 HTTP turns: 699 root requests using the
824-character stripped prompt and 83 compaction requests using the 630-character
continuation prompt. There are 749 complete bodies, 32 partial bodies, and six
missing `result.json` files. Five of those six missing-result requests retain a
partial body; sequence `001044` has neither a result nor a response body. The
assigned missing-result sequences are `000881`, `000883`, `000896`, `001036`,
`001043`, and `001044`. Usage is present for 768 of the 782 assigned turns.
Partial bodies are observed prefixes only; their unknown tails remain audit
gaps.

No query gold labels, query outputs, predictions, or host score fields were
used. The training verifier output was read only as training feedback.

## Per-task coverage

`Events` is occurrence/unique event-file count after exact-content hashing.
`HTTP` is total `(root + compaction)` turns. `W/E` counts explicit `write` and
`edit` tool events whose paths are `solver.py`; shell commands that write a file
are called out separately below. `Tests` is a strict count of commands that
actually invoke `python3 tests.py`; it excludes `cat`, `wc`, and heredoc writes
that merely mention the filename. `Journal` counts training-repl journal rows.
`Records` counts retained record rows for the task.

| task | events | HTTP (root+comp) | partial / missing result | dedup steps start/finish | dedup tools | solver W/E | tests | journal | records |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| a395ee82 | 4/3 | 14 (13+1) | 2 / — | 12/12 | 16 | 1/1 | 1 | 4 | 1 |
| 247ef758 | 4/3 | 30 (27+3) | 2 / — | 28/28 | 30 | 3/2 | 3 | 0 | 2 |
| 38007db0 | 2/1 | 5 (4+1) | 1 / — | 4/4 | 7 | 1/0 | 0 | 1 | 2 |
| cbebaa4b | 4/3 | 35 (29+6) | 2 / 896 | 34/33 | 43 | 1/0 | 2 | 8 | 0 |
| d35bdbdc | 4/3 | 21 (19+2) | 3 / — | 18/18 | 18 | 3/1 | 2 | 1 | 3 |
| c7f57c3e | 4/3 | 35 (30+5) | 2 / — | 33/33 | 33 | 2/0 | 1 | 10 | 1 |
| 62593bfd | 4/3 | 34 (31+3) | 3 / 881 | 32/31 | 32 | 0/0 | 0 | 4 | 0 |
| 269e22fb | 4/3 | 35 (32+3) | 3 / — | 32/32 | 40 | 1/0 | 1 | 17 | 2 |
| 135a2760 | 4/3 | 24 (21+3) | 2 / — | 22/22 | 22 | 3/2 | 3 | 4 | 1 |
| 80a900e0 | 3/2 | 358 (326+32) | 0 / 1044 | 357/357 | 496 | 0/0 | 0 | 176 | 0 |
| 8b7bacbf | 4/3 | 40 (35+5) | 2 / 1036 | 39/38 | 37 | 0/0 | 0 | 14 | 0 |
| 71e489b6 | 3/2 | 93 (80+13) | 2 / 1043 | 91/91 | 80 | 0/0 | 0 | 51 | 0 |
| 136b0064 | 4/3 | 13 (12+1) | 3 / — | 10/10 | 13 | 1/1 | 1 | 2 | 1 |
| 7666fa5d | 4/3 | 25 (22+3) | 2 / 883 | 24/23 | 20 | 1/0 | 1 | 0 | 0 |
| 53fb4810 | 4/3 | 20 (18+2) | 3 / — | 17/17 | 19 | 2/0 | 1 | 4 | 1 |

Across deduplicated event contents there are 753 step starts, 749 step
finishes, 906 tool calls, 30 explicit write/edit events, 41 tool-error events,
and 1,343,704 step-finish output tokens. The tool names are `bash` 777,
`read` 95, `write` 23, `edit` 7, and `glob` 4. No distinct delegated helper
call is present; the retained records report `rlm.helper_calls=0` wherever a
record exists. A helper/opencode event filename is often an exact alias of a
repair trace rather than a second execution.

The pilot records file contains 19 rows globally and 14 rows for nine of the
assigned tasks. All 14 assigned rows say `training_verified=true` and
`source_written=true`, but no copied task tree contains `solver_done.json`.
The six assigned tasks without retained records are `cbebaa4b`, `62593bfd`,
`80a900e0`, `8b7bacbf`, `71e489b6`, and `7666fa5d`. Record fields are retained
metadata, not independent proof of a completion marker.

## Training feedback and artifact-state discrepancy

The unique event traces contain 296 training-repl journal rows. The strict
command audit finds 16 actual `python3 tests.py` invocations across ten tasks.
Their captured output prefixes report mismatches or exceptions, including an
initial `TypeError: 'int' object is not subscriptable` for `247ef758`, repeated
`TypeError: can only concatenate tuple (not "int") to tuple` for `cbebaa4b`,
and a `ValueError: not enough values to unpack (expected 4, got 3)` during a
`135a2760` repair. The other direct invocations report non-perfect training
match counts. The trace does not contain a directly observed training-pass line
for these invocations. A further 16 event commands matched the broad
`tests.py` heuristic but were inspection or write commands, such as
`cat solver.py tests.py`, `wc -l solver.py tests.py`, and `cat > solver.py`.
Counting those as tests would overstate verifier coverage.

This makes the retained-record claims and the available trace evidence
non-equivalent: the records claim 14 verified rows, while the copied traces
show no `solver_done.json` and no direct pass output. I preserve both facts and
do not infer query performance or a hidden score from either one.

## Findings that are primarily harness or lifecycle issues

The strongest avoidable-cost finding is the rescue/termination policy. The
frozen plan sets `no_write_rescue_timeout=inf` and `no_write_rescue_max_steps=0`.
Three tasks have no explicit `write` or `edit` event after exact trace
deduplication:

* `80a900e0`: 357 starts/357 finishes, 496 tools, 8,991,147 total step tokens,
  121,332 output tokens, 0 explicit writes/edits, 0 strict tests, and 176
  journal rows. Exact input/output exchanges repeat 87 times for the `numba`
  version probe with `head -2`, 70 times for the same probe with `head -1`, and
  48 times each for the `networkx`, `numpy`, and `scipy` version probes. The
  trace runs through 358 HTTP turns and ends at missing result sequence 1044.
* `71e489b6`: 91 starts/91 finishes, 80 tools, 2,367,662 total step tokens,
  138,665 output tokens, 0 explicit writes/edits, 0 strict tests, and 51
  journal rows. Exact exploratory REPL exchanges repeat 10, 9, and 8 times.
  It reaches 93 HTTP turns and missing result sequence 1043.
* `8b7bacbf`: 39 starts/38 finishes, 37 tools, 834,127 total step tokens,
  127,460 output tokens, 0 explicit writes/edits, 0 strict tests, and 14
  journal rows. Its captured bash stream includes a `cat > solver.py` heredoc
  mention, so the explicit tool-event count alone cannot prove that no shell
  mutation occurred. It ends at missing result sequence 1036.

The 80a900e0 and 71e489b6 repeats are exact request/observed-output signatures
after alias deduplication, so they are concrete repeated work. They are not a
claim that every exploratory command in those tasks was useless; the evidence
supports a stagnation guard and a finite rescue budget. `cbebaa4b` also repeats
the same `solver.py`, `tests.py`, and `arc_data.json` reads four times each, has
two direct failing test invocations, and ends at missing sequence 896. Its two
explicit writes include `/workspace/solver.py`, so it is a separate repeated
diagnostic case rather than a pure no-write case. `62593bfd` writes helper files
under `/tmp/opencode` and `/workspace`, and its shell heredoc writes
`solver.py`; a harness that counts only `write` tools misses that mutation.

These cases are not explained by prompt boilerplate. `80a900e0` did not write
even though it began with no routine-file read, while `71e489b6` did read both
routine files in its first response. `cbebaa4b` reached the routine reads on its
second response and still repeated analysis. The task contract already says to
write `solver.py`, run the training verifier, and stop after training passes.
The missing control is therefore a lifecycle guard: bounded diagnostics,
stagnation detection, filesystem-level artifact detection, and reliable
completion recording.

The capture layer has its own independent gap: 32 assigned partial response
bodies and six missing result files prevent claims about their unknown tails.
The 14 turns without usage metadata and the four unmatched step starts in the
deduplicated event inventory are additional accounting gaps. These are not
model-quality evidence.

## Findings that are prompt-instruction specific

The first captured original system message is 1,846 characters with SHA-256
`d420da907e55f5abbfe476e4e11fc2542da3906f648b59ac0c7b6a8cae019826`. The
model-facing stripped message is 824 characters with SHA-256
`dc395afa801265588da2e2ccd0145240f287abb736d48a1350f755021a94896a`, a
1,022-character reduction. The first request's forwarded user task message is
unchanged (SHA-256
`68672f27b599abaaa3d45459a431c1ab4eb2faa01ebbee87617e09a4bcc93b1b`). The
filter marked 938 root requests as stripped; the 106 compaction requests use a
different 630-character continuation message, which is why the all-captured
filter flag is false in the receipt.

In the stripped arm, 8/15 first root responses read both `solver.py` and
`tests.py`, 12/15 next root responses performed at least one of those routine
reads, and the first responses issued 39 tool calls using 98,183 prompt tokens
in aggregate. The earlier short-prompt audit on the same frozen task order
reported 2/15 first responses with both routine reads, 13/15 second-response
routine discoveries, 20 first-response tool calls, and 102,098 first-response
prompt tokens. This is useful scheduling evidence: removing the recognized
OpenCode boilerplate coincided with more same-response routine reads and about
3,915 fewer first-response prompt tokens in this captured pair. It is not an
isolated causal or quality estimate because decoding, trajectory length, and
the infrastructure cutoff differ.

The safe prompt-specific intervention is small: keep the ARC-specific
training-only/query-forbidden contract and add one explicit sentence telling
the model to issue independent reads of `solver.py`, `tests.py`, and training
metadata in the first response after the workspace listing. Do not add the
unrelated web, Task, lint, style, or output-persona boilerplate. On a fresh
fixed-panel rerun, the falsifiable scheduling target is at least 7/15 first
responses containing both routine reads while keeping the added first-response
prompt cost below the legacy control's 1,730-token per-task increase. This
target measures scheduling only; it cannot establish solving quality without a
completed, independently scored run.

## Falsifiable harness fixes

1. Replace the infinite no-write rescue with a finite per-task diagnostic
   budget. After two consecutive model turns with no observed `solver.py`
   filesystem change, require a bounded verifier invocation or terminate the
   task with an explicit `stagnation` status. The guard must inspect filesystem
   state and shell writes, not only `write`/`edit` tool names. Acceptance data:
   zero unbounded no-write tails, exact repeated-tool counts, training verifier
   outcomes, and per-task token/elapsed accounting on a new matched panel.
2. Hash each normalized tool input and observed output and stop or change mode
   after a small repeated-exchange threshold. The threshold should make the
   87/70/48/48 environment-probe repetitions and the 10/9/8 REPL repetitions
   impossible while preserving one or two legitimate retries.
3. Emit an atomic completion record only after a committed solver file and a
   separately captured verifier result. Add a `solver_done.json` or equivalent
   marker whose hash, task ID, and verifier status are cross-checked against
   the final scratch tree. This resolves the current 14-record versus
   zero-marker discrepancy.
4. Make the HTTP capture finalizer write `result.json` in a `finally` path and
   record whether a response body is complete, partial, or absent. Preserve
   the observed partial prefix and its hash, but never classify a missing
   result as a complete turn.
5. Measure the external budget from the run's own `STARTED` timestamp and keep
   predecessor queue time outside the run unit's `RuntimeMaxSec`, or start a
   fresh unit after the predecessor reaches its terminal marker. A rerun should
   end with a valid budget receipt before any score comparison is attempted.

The full per-file, per-request, per-task, prompt, event-deduplication, record,
and gap inventory is in the JSON receipt named above. No active GH200 c15 run
or shared source was stopped or modified during this audit.
