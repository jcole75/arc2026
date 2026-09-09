# Interim 9B autonomous-artifact delivery audit

The first six completed unique tasks were examined using task records and tool
traces, without reading query solutions. Four had not replaced the solver stub.
Three of those four ended by asking whether to implement their analysis.
The autonomous artifact instruction therefore did not reliably produce code.

Two tasks did write code. One passed all visible training pairs; the other
failed training verification. This is delivery and training evidence, not a
public-evaluation score claim. All six recorded protocol audits were clean.
The active run and its queued successors were not modified.

The hash-bound interim metadata receipt is
`/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908/DELIVERY_INTERIM_AUDIT_20260909.json`.

The existing evaluator already supports `no_write_rescue`, which resumes the
same session only if solver.py is still a stub. Before launching another full
9B panel, compare its historical receipts and test a matched delivery-continuation
arm, or use the already frozen pseudocode handoffs to test 9B strictly as coder.
Any continuation must count all initial and follow-up time and tokens, use only
artifact presence and training checks as its trigger, and remain a distinct
experiment. Do not repair historical submissions in place or route using
query scores. There is no evidence yet that this recovers enough correct
answers within the runtime target.


## Dashboard task accounting repair

The incremental host observer now carries completed-task seconds, token usage,
code-delivery status, and training verification into each public task row.
It uses one shared-solver record per task rather than summing duplicate query
rows. Unknown values remain unavailable; token usage remains a lower bound.
The dashboard had previously discarded these fields, leaving blank per-item
tokens/time despite aggregate usage being present. The active table now shows
separate code-delivery, training-check, and official test-score columns.

For example, current task16b78196 records a written solver, training PASS,
876.04 task seconds, and at least1,307,557 tokens; its official test score is
zero. This distinction is evidence that artifact delivery or training fit
alone does not establish generalization. This metadata update changes neither
solver settings nor official score computation. The two named local public
observers were restarted to load it; remote generation/controllers were not
restarted. Twenty-nine focused observer/dashboard tests passed.

## Current autonomous-run snapshot (2026-09-09T03:23:06Z)

This update audits only the current run at
`/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908`.
The source records contain 22 query-row projections for 14 unique task IDs.
`QUEUED` and `STARTED` are present, while `COMPLETED` and `TERMINAL` are
absent, so these are interim record counts rather than a final 15-task result.
The current records SHA-256 is
`59df1125bfe61ce33c8347536acb0b39954389b854cb4f3220a54cf41b91eec9`.

The metadata-only receipt is
`/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_delivery_interim_20260909/DELIVERY_INTERIM_RECEIPT.json`
(SHA-256
`51e076c92032265575ec41e0c61c0761fe1ad25c5c4583794c04a4978a220819`).
It contains no prompts, solver text, tool arguments/results, query outputs,
labels, or scores. It classifies the retained `solver_source_final` field in
memory with AST only.

The current 14-record delivery breakdown is:

| retained source / verifier field | count |
| --- | ---: |
| AST-nonstub `solver_source_final` | 8 |
| AST-stub `solver_source_final` | 5 |
| source field missing from the record | 1 |
| `source_written=true` | 8 |
| `training_verified=true` | 1 |
| `training_ok_final=true` | 1 |
| `submission_candidate_available=true` | 1 |

All 14 records carry the same autonomous-artifact contract receipt, have one
solver segment, and report zero recursive helper calls. The contract was
therefore present in the retained metadata; the five stub classifications do
not establish that the contract was absent. The single source-missing record,
`2d0172a1`, has a native solver return code of zero but its retained training
failure signature is `AttributeError: 'Predictor' object has no attribute
'solve'`. This is an artifact/training-verification failure, not evidence of
a model-server crash.

The usage fields in the current records sum to 75,575,015 input tokens and
2,549,517 output tokens (78,124,532 reported total tokens; 3,143 reported
steps). These are record-level usage fields and should be treated as a
reported lower-bound/accounting view, not as a causal wall-time measure.
The retained native-event count is 9,911. Tool traces contain 3,000 named
events: 2,785 `bash`, 131 `read`, 33 `edit`, 28 `write`, 13 `glob`, 7
`invalid`, 2 `grep`, and 1 `task`. There are 27 events with error status and
7 invalid-tool-name events. The largest per-task tool totals are 541, 496,
396, and 270; counts alone cannot distinguish productive analysis from
repetition. No retained tool event name contains `permission`, so a
permission-event count is zero; this does not prove that no permission-like
language occurred in model text, which was not inspected here.

The wrapper metadata reports `context_compaction.enabled=false` and zero
compaction-log entries for all 14 records. That establishes only the absence
of wrapper-recorded compaction entries; it does not establish that native
OpenCode auto-compaction did or did not occur. Reasoning token counts are
unreported in these records, so no reasoning-cost conclusion is drawn.

The most promising narrow, label-safe follow-up is a future-only transport
diagnostic that leaves the autonomous artifact contract and model settings
unchanged: validate tool schemas before generation, fail closed on an invalid
tool name or repeated tool-status error, and persist the first nonstub source
checkpoint with the same training-only verifier metadata. The 27 error-status
and 7 invalid-name events make this a testable delivery hypothesis, while the
current evidence does not prove that tool friction caused the zero official
points. The arm should compare only delivery/training metadata and preserve
all query scoring host-side; it should not introduce a score-triggered repair
or a small arbitrary time/token cap.

## Selected failed-trajectory inspection (2026-09-09T03:35:52Z)

I inspected only the retained solver-stage reasoning and tool-event metadata
for `4c7dc4dd`, `2d0172a1`, and `7b3084d4`. Query rows, predictions, host
scores, labels, tool arguments, and ordinary tool outputs were excluded; only
short error diagnostics were classified. All three records
carry the same autonomous contract receipt: schema
`opencode-autonomous-artifact-contract-v1`, contract SHA-256
`2f8e5b2a08ff56b294ef44d083ecd1616e7c85aabd73f9c3c92a58f612ba50c6`, and
the additive instruction path `./autonomous-artifact-contract.txt`.
`prompt_appended=false` is consistent with the instruction-file route; it is
not evidence that the contract was absent.

| task | retained artifact state | solver-stage evidence | observed behavior |
| --- | --- | --- | --- |
| `4c7dc4dd` | initial and final source are the 212-byte stub; `source_written=false` | 102 tool events: 96 bash, 5 read, 1 bash error; no write/edit event | Repeated syntax/quoting and hypothesis-debugging cycles; the model described a write difficulty but never invoked the write tool. No tool denial or permission event is evidenced. |
| `2d0172a1` | no retained `solver_source_final`; `source_written=false` | 496 events: 478 bash, 11 read, 1 completed write, 5 status errors, 1 malformed-tool event; 530 model steps | Long exploratory analysis with repeated syntax/shape debugging. The malformed event reports JSON parsing failure for a bash request; write/edit calls also have error status. The retained training failure is `AttributeError: 'Predictor' object has no attribute 'solve'`. The final reasoning asks whether to continue or request clarification, contrary to the autonomous contract. |
| `7b3084d4` | initial and final source are the 212-byte stub; `source_written=false` | 24 events: 22 bash, 2 read; no error or invalid-tool event and no write/edit event | Partial pattern analysis ended without an implementation or artifact save. There is no tool-transport failure in the retained trace. |

The three records all show `code_delivery.enabled=false` and
`no_write_rescue_ran=false`. Thus the evidence separates three behaviors:
`7b3084d4` stopped without attempting delivery despite clean tool metadata;
`4c7dc4dd` remained exploratory and reported a write difficulty without a
write-tool attempt; and `2d0172a1` combined a malformed bash request and
failed write/edit events with a generated-code training error. The last error
is an artifact/training failure, not evidence that the model server or the
tool permission layer crashed.

The contract asks for autonomous execution, a general `solver.py`, training
only verification, resolving ambiguity without asking the user, and saving
the artifact. Only `2d0172a1` visibly violates the no-clarification clause in
its retained reasoning, but all three fail the save-and-deliver outcome. The
clean 24-event trace for `7b3084d4` and the absence of a write-tool event for
`4c7dc4dd` mean that a blanket tool-permission diagnosis is unsupported.
Conversely, the malformed bash request and failed write/edit statuses on
`2d0172a1` are concrete transport/friction signals, although they do not
explain the other two tasks.

The most direct future harness intervention is an opt-in, training-only
missing-artifact continuation: at normal stage end, if no nonstub source
checkpoint exists, issue one autonomous rescue instruction to save the best
current `solver.py` and rerun the training verifier, while preserving and
counting all prior time/tokens. Ordinary bash/glob errors should remain
nonfatal and be retained in telemetry; only a terminal missing-artifact state
should trigger the rescue. This tests delivery recovery without query-label
feedback, score-triggered routing, or a new arbitrary step/time cap.

## Research decision after trajectory inspection

The earlier metadata-only suggestion to fail closed on invalid tool names or
repeated tool-status errors is superseded by the trajectory inspection. Ordinary
recoverable tool errors should remain nonfatal. The next delivery hypothesis is
one continuation on terminal missing-artifact state, with training-only feedback
and full prior accounting, not an error-triggered abort. No setting of the active
autonomous 9B run or queued matched 27B control was changed by this audit.
