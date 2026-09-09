# Native-control content audit: 8e5c0c38

This is a bounded content audit of task `8e5c0c38`, `test_index=0`, from
`opencode_rlm_27b_native_continue_control_random15_20260909_importfix1`.  The
selected row was read from the remote GH200 records snapshot
`/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_native_continue_control_random15_20260909_importfix1/text/pilot/records.json`,
whose current SHA-256 was
`2cca4acf500941b606f5a6f7c467742f532f10bcbcec86b5489bc9ced6956079`.

I read the task prompt, model reasoning and final stage summary, tool names and
arguments, training-only verifier status, and run settings.  I did not read
query solution files, host scores, submission files, or the task's `attempt_1`
and prediction artifacts.  The audit fields report
`protocol_clean=true`, no forbidden execution, no host/label attempt, no solver
output inspection, and no network attempt.

## What the model actually did

The 1,642.56-second stage used 27 model steps, 18 bash calls, 10 reads, one
write, and one edit.  It reported 484,902 input tokens and 92,791 output
tokens.  The first explicit write of `solver.py` was tool 27 at 1,614.151 s,
or 98.27% of the stage.  A training-only verifier then failed with
`ValueError: max() arg is an empty sequence`; the next event added an empty-set
guard.  The host's training-only snapshot passed at 1,642.312 s.  This is a
legitimate repair, but it occurred after nearly the entire run had elapsed.

The reasoning was not empty or purely circular.  It made several real
hypothesis changes: local/noise rules, canonical glyph and 2x2/stroke
interpretations, symmetry checks, and finally a max-symmetry-axis rule.  The
final stage summary describes the same progression and says the resulting
solver matched both training pairs.  The useful geometric work was therefore
present, but it was delayed by repeated manual redraws and index recounting.

The content contains strong signs of that inefficiency: 251 occurrences of
“let me”, 231 of “hmm”, 199 of “symmetr”, 269 of “axis”, and 46 of “what if”.
These counts are diagnostic of style rather than a quality metric, but the tool
trace confirms repeated re-grounding: `solver.py`, `tests.py`, and
`arc_data.json` were each read three times.  Several long sections revisit the
same coordinates after noting that manual indexing was unreliable.  The
model eventually replaced visual parsing with programmatic component and
symmetry analysis, which should have happened near the beginning.

There was no unsupported tool use.  The model used the training REPL and
training verifier only; it made no helper-model calls even though two bounded
calls were available.  It did not execute or copy the visible test inputs.

## Why the prompt and harness permitted the delay

The prompt simultaneously says to “read ... all test inputs” and then says not
to execute or copy them.  That is label-safe, but it invites unnecessary
analysis of visible test layouts when only the training pairs can be checked.
The prompt also says to iterate until every training pair passes, with no
intermediate artifact requirement.  In this row, `stage_timeout=None`,
`max_agent_steps=0`, `max_unmodified_solver_steps=0`, and
`no_write_rescue_timeout=0.0`; code delivery was disabled.  Thus nothing
required a provisional executable solver before the long analysis.

The metadata records three native synthetic-continuation events even though the
wrapper settings say native continuation and ordinary wrapper context
compaction were disabled.  The follow-up provenance check below resolves this
as an automatic OpenCode native-compaction event, rather than a wrapper
intervention or a fabricated accounting row.

## Recommended intervention

1. Keep the train-only verifier and all audit protections.  Change the prompt
   to say that test grids are context-only and should not be analyzed beyond
   what is necessary to understand the task; direct all hypothesis checks to
   training data.
2. Require a provisional `solver.py` after a small bounded inspection budget,
   such as 4–6 tool calls or 120–180 seconds.  Run `tests.py` immediately,
   then allow refinement.  Save the provisional source and its verifier result
   atomically so a late or interrupted trajectory remains useful.
3. Ask for one compact, program-generated feature table early: per-color
   components, bounding boxes, changed training cells, candidate axes, and
   train-pair agreement.  Require each subsequent hypothesis to add a new
   training check or be discarded.  This would have replaced repeated manual
   grid indexing with a small number of falsifiable checks.
4. Add a cheap pre-write syntax/edge smoke test for candidate code.  The
   observed empty-`kept_cols` failure was caught only after the final write;
   a local guard or verifier fixture could have caught it before the final
   artifact milestone.
5. For speed experiments, retain `stop_on_training_pass`, but add an optional
   bounded second-candidate pass only after the first candidate passes.  The
   current row had `post_code_second_candidate=false`; this is a quality
   choice, separate from the late-write problem.
6. Log per-step context/continuation identifiers and cumulative input tokens.
   If a continuation occurs, expose it in the dashboard and avoid forcing
   repeated initial-file reads unless the context was actually reset.

The first intervention to test is the early-artifact gate with the same panel,
model, and concurrency.  It is label-safe and directly measures whether the
long pre-write interval can be converted into usable completed attempts.  This
single trajectory cannot establish a score change or prove that every long
interval is wasted; it shows that the run contained useful reasoning but
provided no artifact until 98% of its allotted stage had elapsed.

## Follow-up: provenance of the three continuation events

In the frozen runner sources (`src/modules/opencode_arc_runner.py`,
`extract_native_compaction_continue_events` at lines 708–755, command construction
at 1671–1675, and result assembly at 2922–2957), the
`extract_native_compaction_continue_events` function counts
only event parts with all three native fields: `type=text`, `synthetic=true`,
and `metadata.compaction_continue=true`.  It keys the count by native part ID,
ignores duplicate emissions, and labels the source
`opencode.events.jsonl.part.synthetic.metadata.compaction_continue`.  The
function's source comment says this telemetry is independent of wrapper
compaction accounting.  The command builder adds `--pure` when no continuation
plugin digest is supplied; the runner's own comment identifies `--pure` as the
normal native-OpenCode mode.  The optional ARC plugin is separately validated
and mounted only when its digest is supplied.

The selected control row provides the decisive run evidence:

- `native_compaction_continue_plugin_enabled=false`;
  plugin SHA/path/scope are null and isolated-plugin mode is false.
- The control workspace contains no
  `.opencode/plugins/arc-compaction-continue.js` and no
  `compaction-continuation.jsonl` hook receipt.
- The three event parts have distinct IDs, `duplicate_events_ignored=0`, and
  each text is exactly the stock 100-character OpenCode continuation prompt.
  None contains the ARC replacement text.
- The wrapper fields remain
  `context_compaction.enabled=false`, `threshold_chars=0`, and
  `tail_chars=0`.  Those fields disable the wrapper's own context-compaction
  layer; they do not disable native OpenCode compaction.

The three events are therefore automatic upstream native compactions observed
in the control's event stream.  “Synthetic” describes the native event part;
it does not mean that the audit fabricated the event after the run.  The
repeated `solver.py`/`tests.py` reads may still reflect model re-grounding
after those events, but this evidence does not establish that causally.

This does not invalidate the intended matched pair.  The preparation contract
binds the same source, model, panel, seed, context, and resource settings, and
the only arm-specific generation flag is the optional continuation plugin:
control has no plugin, while treatment replaces the exact native default text
when a native marker occurs.  Both arms should therefore receive native
compaction; treatment additionally changes the continuation text.  The
treatment records were not present in this audit, so the expected symmetry is
not yet empirically verified.  Future paired analysis must report native-event
counts and exact continuation text per task, and must describe the control as
“no ARC continuation override,” not “no compaction.”
