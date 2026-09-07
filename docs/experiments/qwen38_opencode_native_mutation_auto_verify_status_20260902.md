# OpenCode native-mutation auto-verification status

## Status

Prepared and CPU-tested only. The feature is opt-in and is not present in the
already-pushed Kaggle version 2 notebook. No GPU gate has been launched. The
user currently owns the GH200, so this work must not contact, reserve, stop, or
launch on that host until the user explicitly releases it and a fresh ownership
check passes.

## Mechanism

`scripts/eval_opencode_precommit_reconcile_arc2.py` adds the optional
`--native-mutation-auto-verify` path. After each new native OpenCode `write` or
`edit` mutation of `solver.py`, the host runs the existing immutable
training-only verifier once for that source hash. The result is either:

- a full training pass, which is escrowed and ends the model stage immediately;
- a bounded diagnostic report returned to the same model session; or
- a cached no-op for an already-seen source hash.

The report contains compile status, exact training-pair count, bounded first
differences, and accuracy deltas. Test inputs and query labels remain absent
from the executable workspace, are never run by the verifier, and are never
returned to the model. The feature is mutually exclusive with the rejected
custom atomic-commit tool and requires code-only, prompt-only test inputs, an
isolated OpenCode sandbox, and an auditable same-session resume. The default is
off and follows the existing code path.

Current implementation SHA-256:
`dd32cf848c7973d2258185c66e1993cfdc4c9838c68c488a8fe610b0bfc4f5ce`.
Focused test SHA-256:
`5c5eba020f0d0254c8e261d319807f0ca3e8360cf8c7f67a9f7ad624d0a576de`.
Eight focused native-mutation and atomic-commit tests pass, including explicit
default-off, failed-mutation same-session resume, bounded feedback, full-pass
escrow, and distinct segment-artifact naming.

## Counterfactual engagement evidence

The frozen matched compact-SFT OpenCode archive was inspected read-only; its
auditor report SHA-256 is
`b5003cc4d737537fda210068644dfd36e74131d5b0fa0895d82821daf2412332`.
Across 32 task records (four eight-task arms):

- 17 records mutated `solver.py`;
- 22 native solver mutations occurred;
- 27 explicit training-test calls occurred;
- after the final solver mutation in those 17 records, the agent still made 50
  tool calls: 35 shell calls and 15 marker writes.

This does not prove a speedup, because the automatic verifier still consumes
host CPU and failed mutations resume the model. It does show the mechanism
would engage frequently and can remove a substantial number of model/tool
round-trips. The prior compact-SFT candidate improved pooled exact solves from
4/8 to 6/8 and cut output tokens 4.02%, but its c8 wall time increased 42.30%.
The auto-verifier is specifically intended to test whether the added coverage
can be retained while reducing that wall-time penalty.

## Required matched gate

Before launch, freeze a new label-blind task-disjoint eight-task public-training
panel selected by salted task-id hash. Exclude every prior SFT, DPO, OpenCode,
AWBC, LLaDA, NVARC, and model-comparison panel; use no labels, scores, shapes,
runtimes, or previous predictions for selection.

Run two fresh-session crossover replicates of the same model and exact OpenCode
policy, changing only auto-verification off versus on. Keep model, host,
concurrency, context/output limits, reasoning level, stage/rescue limits,
sandbox, scheduler, and task order identical. OpenCode exposes no deterministic
request seed, so do not claim seeded replay. Score labels host-side only after
all four generation arms freeze.

Primary acceptance criteria:

- pooled and per-replicate official task-macro, exact tasks, query hits, and
  protocol integrity must not regress;
- automatic feedback must engage on at least four tasks or six mutations;
- repeated/candidate-initiated test round-trips must fall by at least 50%;
- post-first-mutation model requests must fall by at least 20%; and
- if quality ties, output tokens must fall at least 15%, c8 wall time at least
  10%, and four-worker union points/hour must improve at least 15%.

Even a passing GH200 gate is not direct Kaggle deployment evidence. The final
candidate requires a bounded actual-L4 confirmation with the deployed GGUF
runtime before this flag can enter a submission notebook.
