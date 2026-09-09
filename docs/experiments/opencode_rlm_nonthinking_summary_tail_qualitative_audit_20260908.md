# Qualitative tail audit: nonthinking-compaction random15

As of **2026-09-08T22:55:06.157414Z**, this read-only review inspected metadata plus redacted recent
reasoning/tool traces for tasks 6e4f6532 and 4c7dc4dd. It did not read query
answers, hidden labels, host scores, or solver-output files.

## Findings

Both sessions show real iterative training-data analysis, but the durable
artifact path is the concern:

- 6e4f6532 has 112 reasoning blocks. Its last five total 78,401 characters and
  contain five hypothesis markers. It repeatedly revisits exact-coordinate and
  gap/object-placement hypotheses and creates fresh extraction scripts. Its
  first analysis write was 21:34:45.838Z, about 30.1 minutes after session
  start. It made 26 write/edit calls, all targeting analysis files or
  arc_data.json; none explicitly targeted solver.py.
- 4c7dc4dd has 122 reasoning blocks. Its last five total 69,656 characters and
  contain nine hypothesis markers. It explicitly revisits an earlier component
  interpretation, marks it wrong, and branches through maze/wire/relationship
  hypotheses while creating many scratch scripts. Its first analysis write was
  21:49:24.284Z, about 44.8 minutes after session start. It made 35 write/edit
  calls, again with no explicit solver.py target.

At the 22:53Z metadata sample, both solver.py files were still 212 bytes and
neither had solver_done.json. This supports “analysis before durable source
publication” for the observed snapshot, but does not rule out transient shell
writes.

The generic continuation sentence appeared 18 times for 6e4f6532 and 19 times
for 4c7dc4dd as identical 100-character user/build/text messages after
compaction. It is therefore a native continuation/harness event rather than
evidence that the model independently asked the user for clarification. One
exact compaction-text hash was repeated in 6e4f6532; none was repeated in
4c7dc4dd. No exact reasoning-block duplicate was found in either task, so the
evidence supports repeated hypothesis branching and context churn more strongly
than literal loop replay.

Trace friction was present but not terminal by itself: 6e4f6532 had one bash
status error and two denied writes; 4c7dc4dd had two denied writes, one edit
mismatch, and one failed glob. Both continued after these events.

## Recommended one-factor correction

After the local native-REPL diagnostic passes, run a pre-registered
autonomous-artifact-contract arm with the current
qwen27_nonthinking_matched compaction route held constant. Change only the
already-prepared contract flag that requires a runnable solver.py checkpoint
during exploration. Measure first durable source publication and hash, training
verification, compaction/continuation counts, tool/REPL counts, task wall time,
and capture completeness. Keep model, panel, seed, concurrency, context/output,
native token reservation, server profile, and host-only scoring fixed. Do not
combine this with native-REPL, helper-token, state-ledger, or additional prompt
changes.

This is a delivery/trajectory hypothesis, not an accuracy claim. The trace
evidence cannot establish that the contract will improve score or wall time.

## Evidence paths

- plan: eval_out/opencode_rlm_nonthinking_summary_random15_20260908/bundle_text_arm/PLAN.json
- command: eval_out/opencode_rlm_nonthinking_summary_random15_20260908/bundle_text_arm/COMMANDS.json
- remote databases: /lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_nonthinking_summary_random15_20260908/text/pilot/scratch/scratch_6e4f6532/.local/share/opencode/opencode.db and scratch_4c7dc4dd/.local/share/opencode/opencode.db
- remote scratch root: /lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_nonthinking_summary_random15_20260908/text/pilot/scratch
