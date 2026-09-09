# OpenCode RLM trajectory fidelity audit — task `7b3084d4`

This audit examines three retained native compaction summaries from the
longest task in the frozen random-15 panel.  It is a process audit, not an ARC
score, and it did not load query labels or execute the solver on test inputs.
The machine-readable receipt is
[`opencode_rlm_trajectory_fidelity_audit_7b3084d4_20260908.json`](opencode_rlm_trajectory_fidelity_audit_7b3084d4_20260908.json).

The task record is index 8 of the pilot record set, SHA-256
`c9c0acceed7386aefe104a8212b4bc579b8939b69ce66a72118042d63cd955f3`.  It ran
for **8,552.34 seconds**, contained 107 tool calls, and used only seven REPL
cells (`[1, 6, 10, 11, 12, 87, 90]`).  The solver remained a six-line stub
until the final write at tool index 106.  Repeated blob, crop, leak, and
permutation scripts occupied much of the interval before a durable solver
artifact existed.

## Findings

The clearest issue is a delayed correction across a compaction boundary.
Sequence 594's request body contains `AssertionError: p0 blobs=5`, but the
later `KeyError: 0` and schema check were not present in that request.  The
continuation at sequence 599 then established that `train[0]` is a dictionary
with `input` and `output` keys and corrected the five-blob count as a phantom
caused by iterating dictionary keys.  The evidence supports a correction that
became available after sequence 594; it does not show that the summary dropped
correction evidence that was already available at its boundary.

Summary 540 accurately preserves the immediate `StopIteration`, but also
retains prompt-visible test-grid observations and an inherited leak model
while the current solver is still a stub.  Prompt-visible test observations
are allowed for conceptual reasoning; they must remain explicitly
prompt-only, with no copied input, solver execution, or prediction artifact.
Summary 586 accurately records the helper counter and empty helper content,
yet carries a previously verified pipeline as history without a current
artifact or hash.  These are useful observations about the ledger, not
verified current solver facts.

The practical failure mode is reconstruction: the agent repeatedly rebuilt
the same intermediate state after compaction, made schema mistakes, spent a
helper call with the wrong argument count, and delayed the first non-stub
solver write until the end.  A summary that is merely prose did not preserve a
canonical accessor, durable solver hash, verifier result, or the distinction
between current facts and inherited hypotheses.

## Recommended working ledger

Every compaction boundary should carry a small atomically written ledger with:

- the task ID and exact training-data schema (`list[dict]` with `input` and
  `output` grids);
- train-pair count, solver path/hash/status, and the last verifier command and
  result;
- persistent REPL variable names and helper calls used/remaining;
- durable artifact paths and hashes;
- open hypotheses separately from verified facts;
- blocked errors together with their correction; and
- explicit prompt-only/test-access status.

The first analysis script should also construct the canonical pair accessor and
run a small schema sanity check before any derived count is accepted.  The
agent should write a training-verified candidate as soon as the core rule
passes, then continue analysis only if needed.  Compaction should retain
constraints and state needed to continue, tag prompt-visible test observations
as `prompt_only` and `non_executed`, and keep test copies, executions, and
predictions out of workspace artifacts.

The retained raw summaries are under
`/media/jcole75/8T/arc2026-runs/opencode_rlm_trajectory_audit_7b3084d4_20260908/raw_summaries/`.
Their response hashes are recorded in the JSON receipt.  No raw summary text
is copied into the receipt.
