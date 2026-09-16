# Short teacher analysis followed by executable coding

The active 9B pilot reuses a 771.322264-second 27B teacher pass, charging its
full 582,720 tokens and all 15 tasks. One teacher response reached a natural
final; 14 are explicitly labelled unfinished analysis. These are fallible
notes, not validated programs. The fixed public random15 panel has 23 queries
and six previously disclosed exposure IDs; this is not untouched confirmation.

At September 10 00:44:51 UTC, the host observer verified 8 completed tasks and
11 query records, with 2.0/15 official-equivalent top-1 and top-2 points.
Coder startup-inclusive observed time was 1038.15 seconds; including the
teacher gives 1809.48 seconds (30.16 minutes). The earliest host-captured score
was already 2.0/15 at 725.93 coder seconds, or 24.95 teacher-inclusive minutes.
These are observation times, not reconstructed exact first-solve timestamps.
Seven tasks remained unfinished. This interim result does not meet the goal.

The exact run is `opencode_teacher_analysis_to_9b_random15_20260909_hashfix1`.
The first attempt failed before inference because the wrapper omitted the
validated handoff hash from a child command. The new attempt passes that
argument; hash validation was retained. The failed attempt is separate from
solver accuracy results.

The first-five-completed-task delivery audit found:

- Two tasks stopped after training verification and have protected solver
  escrow records. Their official query correctness was independently scored
  on the host.
- One task ended after emitting malformed tool-call markup as plain text,
  leaving the stub unchanged. This is a delivery failure, not a timeout.
- Two tasks wrote code but returned with failed training verification. One
  ended with a summary of intended next steps instead of continuing execution.
- Token counts are present under each stage's `model_result.usage`, despite
  empty top-level `usage` dictionaries. Counts must be deduplicated by task
  and include the teacher charge; completed-step accounting is a lower bound.

Evidence is bound to the records hash in
`eval_out/opencode_teacher_analysis_to_9b_random15_20260909_hashfix1/EARLY_DELIVERY_AUDIT.json`.
The host observer runs every 45 seconds and saves immutable coherent checkpoints.
No query labels or score feedback are sent to the solver, and no live generation
settings were changed in response to these results.

The next control gives the identical teacher notes to a 27B coder.
It will distinguish the usefulness of the short teacher pass from the 9B
implementation limitations. It was staged and queued on the GH200 at
September 10 01:02 UTC, with dispatcher PID 1452208 verified live. The queue
requires the existing 9B controller to exit with a terminal marker and the GPU
to have no compute processes before dispatch. Missing observations cannot
trigger a replacement launch. The new coder has a 3,600-second global budget
including startup, plus the separately charged 771.322264-second teacher;
per-task timeouts remain disabled. Budget censoring preserves checkpoints and
is distinguished from natural completion. Model precision,
speculation and context allowances differ and must remain disclosed; this
is a practical pipeline comparison, not a model-size-only ablation.

At 01:05:25 UTC the 9B observer had 13/15 completed tasks, still 2/15 top-2,
at 50.73 teacher-inclusive minutes. Four completed programs passed training;
two of those failed the query outputs. Training verification therefore cannot
be treated as an official solve. Two tasks were still running. The frozen
generation policy was unchanged. Exact interim accounting is in
`eval_out/opencode_teacher_analysis_to_9b_random15_20260909_hashfix1/INTERIM_DECISION_20260910T0106.json`.
