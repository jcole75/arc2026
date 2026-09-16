# Trace audit: seed-3 challenge-order run, assigned group A

This is the bounded full trace audit for terminal run
`opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1`. The assigned
IDs are `135a2760`, `136b0064`, `247ef758`, `269e22fb`, `271d71e2`, `31f7f899`,
`35ab12c3`, `38007db0`, `446ef5d2`, `45a5af55`, `4c3d4a41`, `53fb4810`,
`58f5dbd5`, `62593bfd`, and `6ffbe589`.

I reviewed the saved event files and task artifacts sequentially, then read the
persisted OpenCode SQLite message/part/event rows in chronological order. I
also joined the sealed HTTP capture to these tasks through the exact
`x-session-id` values. The machine-readable file and per-file/per-request
inventory are in
[opencode_challenge_seed3_trace_a_20260914.coverage.json](/home/jcole75/arc2026/docs/experiments/opencode_challenge_seed3_trace_a_20260914.coverage.json).
This is an evidence audit, not a score or solver-quality claim. I did not read
or use held-out query labels, query outputs, or a hidden score.

**Primary-agent correction:** References below to a missing or failed
"verifier" mean a `tests.py` invocation *inside the model-facing session*.
The host harness independently reruns `tests.py` on the final source after
the session. Its `training_ok_final` result is present in the run records;
several tasks without a model-facing final pass still passed this host check
and produced correct test outputs. A mandatory additional model-facing test
is therefore a hypothesis, not an established safety fix. See the
[consolidation](opencode_challenge_seed3_trace_consolidation_20260914.md).

## Evidence layers and coverage

The three layers answer different questions and are kept separate:

- The copied scratch archive has 342 files for these 15 tasks, 4,113,955
  bytes, and all assigned task directories present. I streamed every available
  event JSONL in bounded sequential chunks. There are 53 event-file
  occurrences, 38 unique byte contents, and 15 exact aliases. The unique event
  contents account for 1,804,639 bytes. All 53 JSONL occurrences parsed with
  zero parse errors. Counting each unique content once gives 240 step starts,
  237 finishes, 249 tool calls, 152 model text events, 18 solver writes or
  edits, and 9 `python3 tests.py` calls. All 9 captured verifier results are
  training failures; no training pass is saved. Three unique stage contents
  end with an unmatched step start: `271d71e2` repair (10/9), `35ab12c3`
  repair (5/4), and `6ffbe589` rescue (25/24).
- The sealed SQLite manifest is
  `SQLITE_SHA256_MANIFEST.json`, SHA-256
  `9e308e3ea4b580861bd3512808057721de310fb4df3d59882a1d8a998b10ed8c`.
  The full archive contains 90 DB/WAL/SHM files and 161,002,504 bytes. The
  assigned 15 tasks account for 45 files and 73,004,664 bytes. The original
  integrity checks were OK for all assigned DBs. Their persisted rows contain
  373 messages, 1,098 parts, 3,633 events, 249 tool parts, 191 text parts
  (463,759 characters), 149 reasoning parts (1,511,966 characters), and 32
  compaction parts. This layer supplies the long reasoning that is absent from
  the scratch event snapshots; its per-part chronological hashes are in the
  coverage receipt.
- The sealed HTTP manifest is
  `HTTP_CAPTURE_SHA256_MANIFEST.json`, SHA-256
  `98e9a64aa529daccd17778b3ce222304fd26abb8d0ab51de2d6fea4ef00673f4`.
  It contains 3,693 files and 265,664,433 bytes, with 924 requests and 920
  result receipts globally and no archive issues. The assigned sessions have
  268 requests: 237 complete and 31 `complete=false`. Result-reported response
  bytes total 82,095,082; captured response files, including the two missing
  result prefixes, total 83,536,874. The missing result receipts are request
  sequences 895 (`271d71e2`) and 919 (`6ffbe589`). The 31 incomplete assigned
  sequences, exact duplicate request groups, and per-task request/result hash
  aggregates are in the receipt; the sealed HTTP manifest retains every
  archive-file hash and size. Parsed
  usage in complete response bodies totals 4,877,610 prompt, 854,511
  completion, and 5,732,121 total tokens. The normal system prompt is 9,876
  characters with SHA-256
  `26886ffef8b1ed04dc9d50e145764221580216594af9ac596304e332bab96906`;
  compacted requests use the 630-character prompt with SHA-256
  `552db0de0af1873a8acd4a631e2548345d4c43192de1d9be69c8feab4b41f80c`.

The scratch archive excludes `.local`, so it cannot by itself show persisted
reasoning. The SQLite archive closes that specific gap. There is one persisted
OpenCode session per assigned task, no child/helper session in the HTTP join,
no `rlm_calls.jsonl`, and no `llm_query`/`make_helper` call in the saved journal,
event, or SQLite tool records. The 14 available REPL journals contain 100
parsed rows; their keys are only `time`, `code`, `stdout`, `error`, and
`output_limit`.

Audit-process provenance: an initial local audit subprocess opened the copied
SQLite DBs with default `sqlite3.connect` instead of `mode=ro`/`immutable`. It
issued only `SELECT` and `PRAGMA` statements, but SQLite checkpointed and
removed the local WAL/SHM sidecars. No SQL data write or schema change was
issued. The parent restored the copied tree from the sealed terminal source
with checksum rsync; all 90 DB/WAL/SHM files then matched the original sealed
manifest exactly, with no extras. I did not query the restored sealed tree
again; the receipt uses the sealed manifest hashes and the chronological DB
metrics already extracted.

## Per-task matrix

`HTTP` is total/complete/incomplete request count. `S/F/T` is unique scratch
step starts/finishes/tool calls after exact byte-alias handling. Reasoning
characters come from SQLite reasoning parts. A final source file is not treated
as verified unless a post-write training result is captured.

| task | HTTP | seq | S/F/T | reasoning chars | final `solver.py` | captured training evidence |
|---|---:|---:|---:|---:|---|---|
| `135a2760` | 16/14/2 | 8–315 | 14/14/16 | 5,314 | 5,723 B, implemented | 2-pair `TypeError`; no post-fix test |
| `136b0064` | 11/10/1 | 6–425 | 10/10/9 | 106,693 | 212 B stub | no test |
| `247ef758` | 18/15/3 | 11–500 | 15/15/14 | 131,583 | 2,933 B, implemented | first fail; second p0 passed, p1 145/150, p2 135/140 |
| `269e22fb` | 31/28/3 | 9–373 | 28/28/29 | 84,987 | 3,042 B, implemented | one fail: 80/400, 59/400, 269/400, 123/400, 33/400 |
| `271d71e2` | 23/20/3 | 409–895 | 21/20/24 | 204,175 | 11,519 B, implemented | 37/64, 180/289, 90/144; unclosed tail |
| `31f7f899` | 10/10/0 | 122–385 | 10/10/8 | 74,985 | 212 B stub | all three `NotImplementedError` |
| `35ab12c3` | 15/12/3 | 487–829 | 13/12/11 | 127,645 | 4,877 B, implemented | 389/400, 315/324, 186/225; unclosed repair |
| `38007db0` | 9/7/2 | 3–120 | 7/7/10 | 19,004 | 1,641 B, implemented | no test |
| `446ef5d2` | 23/20/3 | 269–924 | 20/20/19 | 181,774 | 6,343 B, implemented | no test |
| `45a5af55` | 8/7/1 | 317–407 | 7/7/9 | 19,499 | 463 B, implemented | no test |
| `4c3d4a41` | 9/8/1 | 501–710 | 8/8/8 | 85,008 | 3,909 B, implemented | no test |
| `53fb4810` | 23/20/3 | 10–486 | 20/20/22 | 137,056 | 6,909 B, implemented | 325/336, 277/299; no post-write test |
| `58f5dbd5` | 13/11/2 | 453–691 | 11/11/12 | 77,795 | 3,563 B, implemented | no test |
| `62593bfd` | 28/25/3 | 12–768 | 25/25/28 | 233,992 | 2,357 B, implemented | 494/532, 854/900; no post-write test |
| `6ffbe589` | 31/30/1 | 711–919 | 31/30/30 | 22,456 | 212 B stub | no test; unclosed rescue tail |

All three final stubs have the same 212-byte source hash
`aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c`.
None of the 15 scratch trees contains `solver_done.json`. The full final-source
hashes, all stage hashes/sizes, timestamps, and request rows are in the JSON
receipt.

## Findings

### 1. Candidate delivery and final verification are disconnected

Twelve tasks ended with a non-stub source file, but none has a saved
`solver_done.json`, and no captured verifier result passes after the last source
write. The strongest concrete cases are:

- `247ef758` improved from the first failed verifier (199/216, 137/150,
  129/140) to a second run where pair 0 passed and pairs 1/2 reached 145/150
  and 135/140. The model then changed 4-connectivity to 8-connectivity; no
  final test follows that edit.
- `135a2760` received a two-pair `TypeError: 'int' object is not
  subscriptable`. SQLite reasoning correctly diagnosed the bad nested
  `defaultdict` indexing and described the fix, but the repaired 5,723-byte
  source was not retested.
- `35ab12c3` reached 389/400, 315/324, and 186/225, then wrote a
  convex-hull/partner-line candidate. Its repair event ends with an unmatched
  start and has no later verifier result.
- `53fb4810` reached 325/336 and 277/299, then corrected the plus/strip
  interpretation and wrote a 6,909-byte candidate. There is no post-write
  verifier result.

This means “implemented” in the matrix is a persistence observation, not a
training-verified or scored result. It also means an early universal repair
cutoff would discard useful late hypotheses, while accepting a late write
without a final verifier is unsafe.

### 2. Three tasks consumed the available path without delivering a candidate

`136b0064` spent 106,693 persisted reasoning characters deriving per-color
stamps and a row-packing rule, but left scene-dependent column placement
unresolved and retained the stub. `31f7f899` ran the verifier against the stub
and repeated the `NotImplementedError` result for all three training pairs.
`6ffbe589` spent 22,456 reasoning characters comparing rotations and border
residuals through two compactions, then ended with the 212-byte stub and an
unclosed rescue tail. These are distinct from a bad candidate: the terminal
artifact is absent or still the initial stub.

### 3. Several candidates were written after materially failing feedback

The event and SQLite layers agree on the direction of repair but not on a
successful endpoint. `269e22fb` first produced five mismatches, with exact
accuracies 0.2000, 0.1475, 0.6725, 0.3075, and 0.0825; later reasoning explored
symmetry/periodicity and wrote a sliding-window template matcher without a
final test. `271d71e2` produced 0.5781, 0.6228, and 0.6250 training accuracy;
its later reasoning derived a framed-box slide/fill rule, but the final write
is not present in the event capture and no final test is present. `62593bfd`
produced 0.9286 and 0.9489 on its two captured training pairs, then wrote a
lane-assignment candidate without a post-write test.

### 4. Compaction, length stops, and incomplete tails are measurable audit risk

The HTTP layer contains 38 compacted system requests across the assigned
sessions; the persisted SQLite layer records 32 compaction parts. Exact
compaction request repeats occur at sequences `392,394,413` (`136b0064`),
`357,374` (`31f7f899`), `726,728,757,758,774` (`35ab12c3`), `539,540`
(`446ef5d2`), `702,710` (`4c3d4a41`), `670,671,681` (`58f5dbd5`), and
`199,201,212` (`62593bfd`). These are capture-level identical request bodies;
they are retained as occurrences and not silently collapsed. SQLite finish
records include length stops in `135a2760`, `247ef758`, `31f7f899`,
`446ef5d2`, `4c3d4a41`, and `62593bfd`.

Thirty-one assigned HTTP responses are incomplete. Sequences 895 and 919 have
captured response prefixes but no `result.json`; the unknown SSE tails cannot
be reconstructed. At the scratch layer, the three unmatched starts listed
above leave possible reasoning/tool tails unknown. These are explicit gaps,
not evidence of a successful stop or a failed solver by themselves.

### 5. Tool and helper provenance is clean but the advertised helper path was unused

Each assigned task maps to one root OpenCode session. No second session is
identified by an exact forwarded prompt join, no RLM/helper JSONL exists, and
no helper invocation appears in the event, journal, or persisted tool parts.
The model-facing contract advertised `llm_query`/`make_helper`, but this run's
behavior contains no helper result to audit. The receipt retains the exact
session mapping and all request hashes so a future helper arm can be compared
without inferring a helper from token totals.

## Recommended falsifiable harness checks

1. Require an atomic candidate checkpoint and a final `python3 tests.py` pass
   after the last `solver.py` write before emitting `solver_done.json` or
   marking a task verified. Preserve the last candidate and verifier output
   when the task is cut off.
2. Add a finite rescue budget and a progress key such as
   `(solver.py hash, verifier-output hash, current hypothesis hash)`. On a
   repeated key, force a bounded new hypothesis/write/test action or end the
   task with an explicit `no_progress` reason. Do not stop all late repair:
   `135a2760`, `247ef758`, `35ab12c3`, `53fb4810`, and `62593bfd` show that
   late reasoning can change the candidate or improve a failed test.
3. Make compaction retain the current rule, candidate hash, exact decisive
   training feedback, and next bounded action. Emit a terminal capture marker
   when the process ends during a step so an unmatched start is distinguishable
   from a missing export.
4. Keep the three evidence layers in every future receipt: scratch event
   content, persisted SQLite reasoning, and forwarded HTTP request/response
   metadata. Validate sidecar preservation with manifest hashes before any
   audit reader opens a DB; use `mode=ro`/`immutable` or a separate writable
   copy for analysis.

These checks are structural and falsifiable on a paired replay. This report
makes no claim about hidden correctness, no claim that every non-stub source is
correct, and no claim that the run's compacted or incomplete tails are
reconstructible.

## Immutable inputs and outputs

- Report: `/home/jcole75/arc2026/docs/experiments/opencode_challenge_seed3_trace_a_20260914.md`
- Coverage receipt: `/home/jcole75/arc2026/docs/experiments/opencode_challenge_seed3_trace_a_20260914.coverage.json`
- Goal: `/home/jcole75/.codex/attachments/7f9e0057-30ed-47ee-a34d-120910ab4100/goal-objective.md`
- Archive: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1_capture_archive`
- Scratch manifest: `SCRATCH_SHA256_MANIFEST.json`, SHA-256
  `9cab6fd071e01494e848d727d890ad707a419de2f0b06de02c7cfaee656d2c44`
- SQLite manifest: `SQLITE_SHA256_MANIFEST.json`, SHA-256
  `9e308e3ea4b580861bd3512808057721de310fb4df3d59882a1d8a998b10ed8c`
- HTTP manifest: `HTTP_CAPTURE_SHA256_MANIFEST.json`, SHA-256
  `98e9a64aa529daccd17778b3ce222304fd26abb8d0ab51de2d6fea4ef00673f4`
- Capture integrity receipt: `CAPTURE_INTEGRITY.json`, SHA-256
  `9caa8aac03035f5d99aeda27217fb994c5d08173b2623a4d5337a8fc8c4456bc`

The report and JSON receipt are additive audit artifacts. No active run,
queue, model server, configuration, task data, or prediction file was changed.
