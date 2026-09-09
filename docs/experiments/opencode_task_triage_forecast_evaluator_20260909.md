# OpenCode task triage forecast evaluator (2026-09-09)

This evaluator is an offline, host-only analysis tool for the two-seed ARC-2
shadow screen. It compares the screen's per-task `solve_probability` forecast
with an explicitly supplied outcome ledger. It does not open ARC challenge
solutions, query outputs, model responses, or routing state, and it has no
connection to the live screen runners.

The frozen panel is the 15-task development panel described by
`opencode_task_triage_protocol_20260909.md`. The screen roots must contain the
completed `arc2-shadow-screen-summary-v1` and per-task
`arc2-shadow-screen-task-receipt-v1` artifacts from
`run_arc_shadow_screen_20260909.py`. The challenge SHA-256 binding is required
on every summary; an optional manifest SHA-256 is checked as an additional
binding. A summary-only result without its immutable task receipt is reported
as `missing`, so a missing receipt cannot silently become a forecast.

## Host-only outcome ledger

The evaluator accepts a JSON file with schema
`arc2-shadow-screen-outcome-ledger-v1`:

```json
{
  "schema": "arc2-shadow-screen-outcome-ledger-v1",
  "panel_sha256": "<challenge artifact SHA-256>",
  "solver_budget_seconds": 1050.2663223743439,
  "seeds": [20260909, 20260910],
  "records": [
    {
      "task_id": "<panel task id>",
      "seed": 20260909,
      "observed_through_budget": true,
      "fractional_top2_credit": 1.0,
      "elapsed_horizon_seconds": 1050.2663223743439,
      "outcome_class": "solved_within_budget"
    }
  ]
}
```

Each `(task_id, seed)` can occur once. `fractional_top2_credit` is in `[0, 1]`.
An observed record must reach the exact configured horizon and must be either
`solved_within_budget` or `not_solved_after_adequate_budget`; the latter has
credit `0`. Thus a slow run observed through the full horizon with no correct
candidate contributes a zero to forecast error. Earlier incomplete work is
represented separately by `censored_or_insufficient_evidence`, `unknown`, or
`infrastructure_invalid` with `observed_through_budget: false` and no credit.
Omitted ledger rows are also counted as missing/unknown evidence, never as
zero outcomes.

`elapsed_horizon_seconds` describes the observation window, not final task
duration. For a naturally completed task, the host must prove that its final
candidate remained available through the horizon. For a running task, use
durable admission and candidate-publication evidence; do not backdate a later
result from its reported duration. The ledger producer must bind the solver
run, model/runtime, and candidate receipts to the paired screen experiment.
The evaluator validates the supplied ledger; it does not independently
re-execute solvers or establish those runtime facts.

## Reported quantities

The output has a full 15-task denominator and a 30 task-seed pair denominator
for two seeds. It reports, per seed and in aggregate:

* observed-through-budget, eligible, available, abstain, missing, unknown or
  censored, infrastructure-invalid, solved, and observed-zero counts;
* fractional top-2 credit summed over the full denominator, explicitly marked
  `lower_bound_incomplete` when outcomes are missing or incomplete;
* forecast MSE only over observed-through-budget pairs with a forecast, plus a
  fixed uniform `0.5` MSE baseline on those same pairs;
* coverage, descriptive rank correlation, and fixed-threshold false negatives
  using `solve_probability < 0.5`. The threshold is never fitted or tuned;
* wall/task timing and token lower bounds, with missing cost fields preserved as
  `null` and marked unavailable rather than reported as free.

The screen summary clock covers screening requests after server readiness.
It excludes server startup and queue waiting. Its token totals are provider
lower bounds, not necessarily exact usage. Before making an end-to-end speed
claim, join the queue/server lifecycle receipts and charge applicable startup
and screening overhead against the same global budget as the control. The
reported screen request wall time alone is not that end-to-end cost.

Run it only after a host-side ledger has been prepared:

```bash
python3 scripts/evaluate_opencode_task_triage_forecast_20260909.py \
  --panel-manifest /path/to/PANEL_MANIFEST.json \
  --forecast-root /path/to/screen_seed20260909_v3 \
  --forecast-root /path/to/screen_seed20260910_v3 \
  --outcome-ledger /path/to/HOST_OUTCOME_LEDGER.json \
  --output /path/to/FORECAST_EVALUATION.json
```

The implementation and tests are deliberately synthetic/offline in this
change. No real outcome ledger was created or evaluated here.
