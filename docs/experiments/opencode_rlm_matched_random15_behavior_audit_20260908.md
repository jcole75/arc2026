# Random15 RLM behavior audit

This is a label-safe, read-only audit of the completed text-reference run
`opencode_rlm_matched_random15_20260908`. The final lifecycle markers are from
the 8T archive at 17:28:40 UTC. Native SQLite metadata was re-read at
18:15:11 UTC from the explicit 15-task list. The SQLite query used
`PRAGMA query_only=ON`; no prompts, query outputs, expected outputs, or labels
were returned or saved. The machine-readable report is
[`opencode_rlm_matched_random15_behavior_audit_20260908.json`](/home/jcole75/arc2026/docs/experiments/opencode_rlm_matched_random15_behavior_audit_20260908.json).

All 15 task scratch directories contain a persistent training REPL journal:
149 cells in total, median 8 per task, range 4–37. Five task groups contain
REPL errors, 14 entries total: `2d0172a1` (5), `7b3084d4` (4), `88bcf3b4`
(1), `8f3a5a89` (3), and `aa4ec2a5` (1). The remaining ten journals have no
recorded cell error. The longest journal is `2d0172a1`; the largest recorded
REPL stdout is 20,148 bytes. These are activity and failure counters, not a
claim that every error wasted model work.

The native agent produced 693 tool parts: 404 `bash`, 195 `read`, 56
`edit`, 28 `write`, 4 `glob`, 2 `grep`, 3 invalid calls, and 1 `todowrite`.
Eighteen tool parts have status `error`. Output text was reduced to byte
lengths and exact hashes during the audit: 1,171,512 bytes total, maximum
23,142 bytes, 64 outputs above 4 KiB, and 7 above 16 KiB. There are 57 exact
same-tool output groups with 176 duplicate occurrences beyond the first; the
largest group repeats 31 times. This identifies repeated inspection or stable
diagnostics as a measurable efficiency target, while leaving open whether an
individual repetition was intentional.

A subsequent input-and-output hash audit narrows this interpretation. The
31-fold group is a 26-byte `edit` acknowledgment, not evidence that the same
edit was repeated. Of the 176 duplicate output occurrences, 111 are `read`
responses (290,826 repeated bytes); 106 of those repeat the exact same input
and output (243,699 bytes). Only two `bash` occurrences repeat both input and
output. All 693 calls and 1,171,512 output bytes reconcile with the earlier
counters. Repeated reads remain a useful state-ledger measurement, but these
counts do not establish that omitting reads preserves score or reduces wall
time. The reproducible metadata-only reader is
`scripts/audit_opencode_tool_repetition.py`; results are in
`opencode_rlm_matched_random15_repetition_detail_20260908.json`.

The recursive helper was attempted in four task groups (`2d0172a1`,
`aa4ec2a5`, `dd6b8c4b`, and `faa9f03d`). Every call reached the external
90.002–90.006 second timeout. Each terminal record has zero final-content
bytes, no finish reason, empty usage, and `usage_incomplete=true`; the saved
reasoning fields are nonempty (13,474–19,842 bytes). No first-SSE or
first-final-content timestamp was recorded. The run therefore demonstrates no
usable helper delivery within the configured deadline, but it does not show
whether a longer deadline would help. Helper benefit cannot be separated from
the root solver/REPL behavior using this run.

The final records cover all 15 task IDs and 23 query rows, and every row has
`training_ok_final=true`. Two multi-query tasks have one row with
`submission_candidate_available=false`; that is a candidate-availability
detail, separate from the training verification flag. No correctness claim is
made here.

The next efficient comparison should first measure helper delivery under the
same 15-way serving profile with explicit first-SSE, first-final-content,
terminal-content, usage, and timeout timestamps. Separately, use the existing
state-ledger/inventory treatment as a one-factor ablation and compare REPL
errors, tool-call count, duplicate-output count, and task wall time. These
measurements preserve the uncapped solver policy and avoid interpreting the
observed repetition as justification for an arbitrary task ceiling.

Provenance: the native SQLite audit script is
[`audit_opencode_native_sqlite_20260908.py`](/home/jcole75/arc2026/scripts/audit_opencode_native_sqlite_20260908.py),
SHA-256 `836578dc161c1358f07e4e3e94eaee9e3afeedfcf8394e8cdc6c424975cae7c1`.
The final native metadata snapshot is
[`opencode_rlm_matched_random15_final_native_sqlite_20260908.json`](/home/jcole75/arc2026/docs/experiments/opencode_rlm_matched_random15_final_native_sqlite_20260908.json),
and the output-length/hash counters are in
[`opencode_rlm_matched_random15_final_tool_metrics_20260908.json`](/home/jcole75/arc2026/docs/experiments/opencode_rlm_matched_random15_final_tool_metrics_20260908.json).
