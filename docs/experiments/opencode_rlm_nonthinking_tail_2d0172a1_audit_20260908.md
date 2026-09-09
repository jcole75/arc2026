# Nonthinking compaction tail audit: `2d0172a1`

As of **2026-09-09 00:20:06 UTC**, I read the active nonthinking-compaction scratch trace for task `2d0172a1` and the completed training traces for `6e4f6532` and `aa4ec2a5`. The read was remote and read-only. I did not open query inputs, query outputs, host scores, or candidate correctness data; raw reasoning is summarized only as counters.

The active `2d0172a1` trace covers about **11,720.7 seconds (3.26 hours)** and, at the observation snapshot, contains 332 step starts, 331 step finishes, 325 tool calls, and 233 text events. Tool use is dominated by `bash` (183), reads (65), edits (41), and writes (34), with 2 write errors, 3 edit errors, and 1 grep error. Repeated reads include `solver.py` (14) and `tests.py` (12); many edits target temporary `fit*.py` helpers. The persistent REPL journal has 7 calls, one syntax error, and a longest inter-call gap of 776.6 seconds.

The strongest delivery signal is the workspace state: `solver.py` is still 212 bytes at the snapshot, while the completed comparators ended with 8,088 bytes (`6e4f6532`) and 3,630 bytes (`aa4ec2a5`). The active trace therefore shows extensive analysis and helper-file churn without a durable solver artifact yet. This supports delayed artifact production in the observed tail; it does not establish that native compaction alone caused the delay or that no earlier candidate existed.

The native event stream contains 46 same-length synthetic continuation markers with one repeated payload hash. The treatment configuration preserves root-model thinking and routes only native compaction to the compact alias, so the continuation activity is real evidence that compaction boundaries occurred. The repeated marker is a plausible continuity burden, but the trace does not isolate its wall-time contribution from model and tool work. Reported step usage is 7,260,302 input and 1,130,058 output tokens for the active snapshot; these are provider `step_finish` fields and should not be interpreted as complete cached-context accounting.

The next one-factor test should remain the queued autonomous-artifact-contract arm. It directly tests the observed durable-source gap without adding a second prompt or runtime factor. Preserve source-write and post-compaction timestamps in its receipt. If that arm still leaves the initial solver stub, then isolate one post-compaction continuation reminder or state-ledger treatment; do not combine those treatments. No accuracy or promotion claim follows from this audit.

Evidence paths:

- Active scratch: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_nonthinking_summary_random15_20260908/text/pilot/scratch/scratch_2d0172a1`
- Completed comparator scratches: `.../scratch_6e4f6532` and `.../scratch_aa4ec2a5`
- Frozen local run metadata: `/media/jcole75/8T/arc2026-runs/opencode_rlm_nonthinking_summary_random15_20260908`
- Machine-readable receipt: [opencode_rlm_nonthinking_tail_2d0172a1_audit_20260908.json](opencode_rlm_nonthinking_tail_2d0172a1_audit_20260908.json)
