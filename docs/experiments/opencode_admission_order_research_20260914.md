# Task admission under a fixed OpenCode budget — September 14, 2026

This is a research-to-experiment decision, not an observed score improvement.
The active Swift/vLLM and queued repetition-guard runs are unchanged.

## External evidence and applicability

Damani et al., [*Learning How Hard to Think: Input-Adaptive Allocation of LM
Computation*](https://proceedings.iclr.cc/paper_files/paper/2025/file/ff414825df833edb8b1839e3d5d495e9-Paper-Conference.pdf),
ICLR 2025, fit predictors of the **marginal value** of more inference compute
and allocated samples or expensive decoders across requests. On their math and
code settings, learned allocation sometimes matched uniform quality with up
to roughly half the compute. Their code experiment also shows a negative
result: the online allocator fell below uniform best-of-k at high budgets when
small prediction errors sent compute to effectively unsolvable problems; a
binned offline policy was more stable. The paper says training its reward probe
assumed more than 3,000 queries, and its code evaluation selected any sample
passing full unit tests. Neither sample-selection oracle nor their data scale
is available for ARC query correctness. We cannot import its reported gain as
an ARC or four-L4 forecast.

For this harness the relevant unit is *additional official top-2 correct test
outputs per startup-inclusive second*, including model startup, queueing,
selection, tool/retrieval costs, and unfinished tasks. That differs from
best-of-k pass probability: ARC training-pair verification cannot establish
query correctness, one task may have multiple queries, and a long agent task
can occupy a slot while other tasks wait. A selector must therefore be tested
with the actual 30-task continuous-admission runner, not evaluated only by
ranking retrospective per-task labels.

## Current evidence limits

The eligible [21-task outcome receipt](</media/jcole75/8T/arc2026-runs/opencode_harness_c15_dev21_censored_outcomes_20260914_v1.json>)
excludes the fixed holdout30 IDs and distinguishes finished successes/failures
from unreturned, censored tasks. In the historical c15 run 10/21 finished;
in the repeat 7/21 finished. These are far fewer independent outcomes than
the paper's probe-training regime, and censored tasks must not be labeled
impossible. The prior direct-9B forecast audit showed large seed instability
and selective outcome joins. Consequently, do **not** fit a classifier or
threshold from these 21 rows, and do not route by task ID or historical query
outcome. A future learned predictor needs a larger task-disjoint development
table, calibration, and a prospective score-time comparison after its cost.

The [frozen label-free order receipt](</media/jcole75/8T/arc2026-runs/opencode_harness_selection_public30_admission_orders_seed20260914_v1.json>)
contains challenge order, seeded random (`20260914`), and ascending total
visible grid cells. Its ordering uses training input/output grids plus test
**inputs** only; it was frozen without scores. It covers the same 30 tasks and
43 test outputs. Visible size is cheap and well defined, but there is no
evidence yet that smaller ARC boards are more solvable or provide more correct
outputs per GPU second.

## Next prospective selection test

After the current prompt/guard queue determines a reproducible c15 control,
freeze one single-factor order arm using the runner's `--job-order visible-sjf`
and retain
the same 30 tasks, 43 queries, model, source, prompt, concurrency, seed, and
3,600-second startup-inclusive budget. The controller must continuously admit
the next task when a slot frees, including after the initial 15. Preserve all
43 outputs in the denominator and score only host-side. Confirm that the
inference bundle's challenge hash is unchanged and the runner's computed
`visible-sjf` order exactly matches the frozen receipt. This check passed for
the c15 panel: all 30 positions agree; only six of the first 15 positions
overlap the native first 15. A frozen-plan launcher test confirms that the
treatment command differs only by `--job-order visible-sjf`. Use the seeded random order as a sensitivity
control after the first pair; interleave paired seeds rather than attributing
one favorable task mix to the policy.

Report top-1/top-2 hit curves, full task points, completion/admission counts,
task-level censoring, first/last admission time, all token and helper costs,
and peak capacity. A first-pair +25% target against the 9/43 repeat control is
12/43 by the hour; a 20% time target is 9 hits by 2,879 seconds. Those are
descriptive thresholds, not promotion gates. Replicate and audit task traces
before claiming a real scheduling gain. If visible-size order loses solved
tasks or fails to admit materially more work, keep native challenge order and
avoid spending a model forecast pass until a better outcome table exists.
