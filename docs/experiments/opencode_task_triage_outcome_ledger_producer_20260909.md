# Host-only triage outcome-ledger producer (2026-09-09)

`scripts/produce_opencode_task_triage_outcome_ledger_20260909.py` prepares the
`arc2-shadow-screen-outcome-ledger-v1` input consumed by
`evaluate_opencode_task_triage_forecast_20260909.py`. It is an offline host
utility. It does not start a model, execute a solver, alter a run, read a
challenge file, or participate in queue/scheduler decisions.

The producer binds each run to its `PLAN.json`, seed, model/runtime identity,
source hashes, panel manifest SHA-256, and challenge SHA-256. It reads the
host-only solutions file only in the producer process and records its SHA-256;
candidate grids and solution labels are never copied to the ledger.

For every panel task and seed, the producer checks the immutable
`host_admissions/<task_id>.json` marker and publication markers under
`host_checkpoints/`. A checkpoint is eligible only when its canonical
submission and task-record hashes match the publication receipt and
`published_unix <= admitted_unix + solver_budget_seconds`. The producer uses
the latest valid eligible checkpoint. A later checkpoint is retained as
late-evidence metadata and is never backdated into the budget window.

The default `conservative` observation policy leaves a task with no eligible
checkpoint as `unknown` when admission is missing, or
`censored_or_insufficient_evidence` when only late evidence exists. A corrupt
or protocol-dirty checkpoint before the horizon is
`infrastructure_invalid`; it is never converted into a zero score. A valid
eligible checkpoint with no correct top-2 query receives an observed zero and
`not_solved_after_adequate_budget`.

The optional `canonical_terminal` policy requires a separate immutable
`opencode-task-triage-host-observation-v1` receipt for each run. That receipt
must bind the run plan, seed, panel, and challenge and provide per-task
evidence that the task was active through or terminal after `B`. Under this
explicit policy, a task with no eligible durable publication at `B` is an
observed zero. This measures absence of a *canonical completed checkpoint* by
the horizon, not eventual solver impossibility; a later candidate remains
ineligible. Without this receipt, the producer refuses the policy rather than
using file mtimes, a final duration, current wall time, or a mutable poll to
claim observation.

Example invocation (one ledger for two independent seeds):

```bash
python3 scripts/produce_opencode_task_triage_outcome_ledger_20260909.py \
  --run-root /path/to/seed20260909/run \
  --run-root /path/to/seed20260910/run \
  --panel-manifest /path/to/PANEL_MANIFEST.json \
  --solutions /host-only/path/arc-agi-2_training_solutions.json \
  --output /host-only/path/HOST_OUTCOME_LEDGER.json
```

For canonical-completed-checkpoint measurements, add one bound observation
receipt per run and `--observation-policy canonical_terminal`. The current
change prepares the producer and synthetic tests only; it does not assert that
any live CLOCKFIX2 run has a complete observation receipt or produce a real
screen result.


## Root review and remaining scope

Root checked metadata bindings against both actual queued CLOCKFIX2 seed plans
without opening solutions. Nineteen producer/clock-adapter tests passed. The current
canonical-terminal policy is a completed-answer diagnostic; it is not yet the
outcome of the full system's early-candidate pipeline. Integration with the
registered immutable candidate captures is required before interpreting screen
calibration as the chance of banking an answer by B.

`measure_arc_remote_clock_offset.py` collects read-only SSH clock observations.
Four tests cover asymmetric transport delay and host clock jumps. Three live
GH200 observations were saved under the development panel as
`CLOCK_OBSERVATIONS_20260909T1320.json`. Each sample provides a bracket for
remote-minus-host offset at observation, not a promise of clock stability
through a future run. Candidate/admission timestamp conversion must establish
validity for the relevant interval; uncertain cutoff crossings remain unknown.
No real screen scores or inferred routing thresholds have been produced.

## Registered early-capture mode

The optional `--registered-capture` plus `--capture-clock-receipt` inputs add a
separate, label-free observation path. Each option is supplied once per
`--run-root`. The execution file must be the immutable
`opencode-registered-arc-capture-execution-v1` binding. The producer verifies
its config hash, plan/challenge content hashes, run/stage/execution identity,
output-root identity, and the label-safety flags before reading
`predictions/snapshots`.

Only snapshots with `COMPLETE.json`, `manifest.json`, `submission.json`, and
`receipt.json` are durable. Their hashes, full panel denominator, label-free
selection flag, and non-scoring/non-feedback flags are checked. The producer
does not read `HOST_SCORE_CURVE.json`; it orders complete snapshots solely by
the receipt's `submission_durable_unix` and scores the latest snapshot that is
strictly before the remote admission-plus-budget horizon.

The clock receipt schema is
`opencode-task-triage-registered-capture-clock-v1`. It must bind the run,
seed, execution hash, plan/challenge hashes, a source observation hash, and a
finite host validity interval plus
`remote_minus_host_lower_seconds`/`upper_seconds`. It must set
`extrapolation_allowed=false` and all label/feedback/scoring flags false. A
`source_observation_path` and its exact `source_observation_sha256` are also
required; the producer reads only that receipt's metadata and verifies the
hash. This binds the clock claim to a durable measurement artifact but does
not independently prove clock stability beyond the declared validity interval.
A candidate whose converted interval crosses admission or `B`, or whose host
publication falls outside the validity interval, is
`infrastructure_invalid`; the producer never treats remote and host clocks as
equal. A later snapshot cannot backdate an earlier outcome, and host labels
are used only after timestamp selection for offline scoring. The current point-
sample receipt `CLOCK_OBSERVATIONS_20260909T1320.json` has no run-validity
declaration and is therefore not admissible by itself; no actual
early-capture timing result is claimed.

Registered-capture mode is mutually exclusive with the canonical-terminal
observation receipt because the two policies answer different questions; the
capture mode always uses the conservative policy around its own durable
prediction snapshots.
