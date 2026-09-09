# Task triage protocol — first screening gate

**Status:** shadow-screen controller queued; screen inference not yet started.
The original prepared JSON describes the preparation boundary; current dispatch
evidence is `opencode_task_triage_shadow_queue_20260909_v3/DISPATCH_RECEIPT.json`
and `QUEUE_STATUS.json` under the 8T runs directory.
**Prepared:** 2026-09-09
**Immediate experiment:** the frozen 15-task HARD development panel at
`/media/jcole75/8T/arc2026-runs/opencode_task_triage_development15_20260909/PANEL_MANIFEST.json`,
two paired seeds, screening-as-shadow, no routing.

The first gate asks only whether a cheap forecast contains useful signal. It
does not change task order or stop work. A later equal-budget routing arm is
allowed only after this gate is reviewed and the screen prompt/schema are
frozen. The protocol does not use random15 or confirmation outcomes to fit,
calibrate, threshold, or explain the screen.

## Panel and exposure gate

The 15 HARD development task IDs are frozen in the panel manifest above.
The protected task-ID separation from random15, confirmation15, and holdout30
passes. The known audit is
[`EXPOSURE_AUDIT.json`](</media/jcole75/8T/arc2026-runs/opencode_task_triage_development15_20260909/EXPOSURE_AUDIT.json>).
It reports prior full120 reference exposure for all 15 tasks and six tasks in
known training/collection exposure sets. That reuse is disclosed development
provenance, not an unseen claim and not an automatic reason to discard the
panel. Broader historical collection/content exposure remains a gate for
learned triage fitting; nonlearning shadow measurement is ready under the
frozen panel.

The audit records task IDs, challenge hash, source panel, prior
evaluation/collection exposure, and the reason each task is eligible for
calibration. The calibration host may hold development solutions, but the
model sees training demonstrations and test inputs only; test outputs,
solutions, scores, and host labels never enter the model workspace or screen
response.

Use two fixed paired seeds and one frozen task permutation. Both seeds use the
same model revision, prompt, context/output limits, concurrency, server
procedure, and solver budget. This is a development measurement, not public
evaluation evidence.

## Gate 1: shadow screen, no routing

For each task and seed:

1. Send one screen request using all visible demonstrations and query inputs.
   Return `solve_probability`, `expected_seconds`, `rule_hypothesis`, and
   `uncertainty`. Probability means expected fraction of queries solved exactly
   within the 1050.266-second solver budget, not any-query success. The screen
   allows 4096 output tokens and 120 seconds; truncation or malformed output
   becomes `abstain`, never a negative solvability label. Seeds are 20260909
   and 20260910. These limits apply to the screen, not the running solver.
2. Run the ordinary solver in its original manifest order. The screen result
   is recorded but ignored by admission, order, pause, and stopping logic.
   The screen's wall time and tokens are reported as shadow overhead; no
   quality claim is made without charging that cost.
3. At fixed budget fractions `0.25B`, `0.50B`, `0.75B`, and `1.00B`, record the
   latest durable source/candidate state and host-only full-denominator score.
   Also record online training-fit events: exact-pair count, cell-fit count,
   source state/hash, verifier status, candidate publication, elapsed active
   time, queue wait, and provider usage with missingness preserved.
4. Keep the final candidate and every immutable intermediate checkpoint. The
   screen must not receive later host scores or query correctness.

The first gate does **not** fit a learned calibrator, survival model, or
routing threshold. It evaluates the raw screen output on these two paired
seeds. The raw probabilities and progression
features are the evidence for a follow-up.

The `expected_seconds` field remains a conditional-success estimate supplied by
the screen. Gate 1 validates its shape but does not validate it as a solver
runtime, scheduling cost, or speed predictor; no speed claim may be based on it.
Available-only forecast metrics are accompanied by complete, abstain, and
missing coverage on the full task-seed denominator. Paired-seed agreement and
rank diagnostics use `task_id` as the independence unit, so the two seeded
rows for one task must not be presented as two independent examples.

The screen forecasts per-task effort after admission. This diagnostic horizon
is not a startup-inclusive goal result. A later equal-budget scheduling test
must deduct server startup and screening from its shared wall-clock allowance.

## Gate 1 measurements

Report the following by seed and in the paired aggregate:

* rank correlation and top/bottom ordering of predicted success against
  host-only solve-by-budget labels;
* squared forecast error against fractional official top-2 task credit and
  reliability counts, without recalibration;
* answer/score versus active time and arm wall time, with the full 15-task
  denominator at every checkpoint;
* whether training-fit progression improves or worsens the initial ranking;
* candidate coverage, training-pass coverage, natural completion, and
  screen cost in wall seconds and provider input/output tokens;
* screen false negatives as descriptive counts: a task ranked/deferred as
  time-waste or uncertain while the ordinary solver had a correct candidate
  by the same checkpoint;
* task-level seed agreement and disagreement, with no selection by score.

These are observations, not a threshold search. A simple manifest-order or
uniform-prior baseline is reported beside the screen. No public-evaluation
answer is used to decide whether the signal is useful.

## Outcome eligibility and censoring

The host ledger uses separate outcome classes:

* `solved_within_budget`: a valid host candidate is correct under the fixed
  development solutions;
* `not_solved_after_adequate_budget`: comparable model/runtime identity,
  adequate requested budget, terminal evidence, and no infrastructure fault,
  but no correct candidate;
* `censored_or_insufficient_evidence`: running, paused, unadmitted, timed out,
  unfinished, or otherwise lacking adequate evidence; this is not an
  incorrect label;
* `infrastructure_invalid`: import, model-start, relay, hash, or setup fault;
* `unknown`: missing or contradictory receipts.

These outcome classes describe eventual solvability evidence, not the official
score denominator. Infrastructure-invalid and unknown outcomes are not evidence
of model inability. For example, the current
15/15 bundle import failure is an infrastructure diagnosis, not fifteen
unsolvable tasks. Timeouts and budget truncations remain censored. A failure
after an adequate, otherwise valid terminal run can be analyzed as
`not_solved_after_adequate_budget`, but the terminal and candidate evidence
must remain attached.

For time-to-solve analysis, still-running, paused, or not-yet-admitted tasks
are right-censored at their last valid observation. Infrastructure failures are
competing events. For the separate official score-by-wall-time metric, all 15
tasks remain in the denominator: an unbanked answer contributes zero at that
checkpoint, even if the task later solves. A valid task observed through the
full prediction horizon with no banked correct answer is an observed zero for
solve-by-budget forecast error; it is not proof that the task is unsolvable.
Do not drop slow unfinished tasks from the forecast analysis merely because
they remain running. Missing observations before the horizon remain unknown
and require explicit coverage and sensitivity reporting. Events between
durable observations retain an interval and are never backdated to a poll.
Natural completion and budget cutoff remain distinct.

## Pause and candidate preservation contract

Gate 1 does not route, but its receipts must exercise the future scheduler
contract. Pause only after a completed model response, source escrow/fsync,
training-fit receipt, or candidate publication. A task state records source
hash, workspace/checkpoint hash, model/session identity, remaining budget,
screen/solver tokens, and pause/resume timestamps.

The best candidate is an immutable source-bound record. Resume carries it
forward and may replace it only with a newer candidate that ranks better under
the training-only selector. It never merges query slots from different source
hashes. A failed fsync, interrupted worker, or unknown terminal state cannot
publish a successful checkpoint; a durable candidate survives a later resume
failure.

## Follow-up routing arm, only if Gate 1 shows signal

If the two-seed shadow report shows a reproducible ordering/calibration signal,
freeze the screen prompt, response schema, feature fields, and a deterministic
routing rule. Then run one new 15-task development comparison with:

* no-screen control: every task receives the ordinary solver in frozen order;
* screen-and-schedule treatment: screening cost is charged to the same global
  wall/token envelope, with no make-up time or token top-up;
* identical model/runtime/seed/task budgets and paired task order;
* screen failure fail-open to the ordinary queue;
* reordering and safe-boundary pause/resume allowed, task deletion forbidden;
* full-denominator score-versus-budget, false-negative, censoring, and
  screening-cost reporting.

The routing rule may rank by a frozen calibrated probability divided by
expected remaining active seconds, but its calibration and any margin must be
fit on development data only. The public panels cannot override it. A task
that is still not admitted at global cutoff is right-censored, not a failure.

## Required receipts

Before Gate 1, create and hash:

1. `PLAN.json` binding the frozen `PANEL_MANIFEST.json` and
   `EXPOSURE_AUDIT.json`, with the 15 IDs, two seeds, runtime, budgets,
   screen prompt/schema, and shadow/no-routing assertion.
2. `CALIBRATION_PANEL_MANIFEST.json` and `PANEL_OVERLAP_AUDIT.json`.
3. Per-task screen request/response receipts and progression events, with no
   query outputs or host labels.
4. Immutable per-task source/candidate/checkpoint and pause/resume state.
5. Restricted host-only `HOST_CALIBRATION_LABELS.jsonl` and
   `GATE1_RESULT.json` containing full-denominator curves and censoring.

The model-facing bundle must not contain the host label ledger or public
solutions. A missing screen response is recorded as `abstain`; it must not
silently become a low solve probability.

The optional 32-task/four-fold cross-fitted calibrator and survival analysis
remain later expansions. They are not prerequisites for learning whether this
15-task, two-seed shadow screen has any predictive signal.

At initial preparation, no execution was dispatched. The later shadow-screen
controller is now queued, waiting for the frozen predecessor; no screen model
has started at the latest verified boundary. No public-panel routing or
query-label feedback has been enabled.

## Frozen development panel

Root froze15 tasks/20 queries in
`/media/jcole75/8T/arc2026-runs/opencode_task_triage_development15_20260909/PANEL_MANIFEST.json`.
Selection sampled65 eligible public-evaluation tasks with seed20260909,
excluding the union of current random15, confirmation15 and holdout30.
There is no exact visible training-pair overlap with those protected tasks.
No query solutions or scores were read for selection. This panel has prior
full120 reference exposure and is explicitly development data, not an
untouched confirmation set. Broader exposure review remains pending for learned fitting; no
screening inference, learning or routing has run at this boundary. The screening
controller itself has been dispatched and is waiting for capacity.

## Current trajectory evidence and experiment priority

The September 9 native-control importfix1 audit inspected two completed tasks.
First explicit solver writes occurred at 395.202 and 1614.151 stage seconds;
training-only passes followed 14.575 and 28.161 seconds later. All nine completed
tasks in that snapshot were stopped by the validated-artifact watcher, without
timeouts. This supports testing earlier runnable hypotheses and initial screening;
it does not support spending effort on another stop-after-training-pass policy,
which the current runner already implements. Tool-free intervals do not establish
what the model was reasoning about. Keep the current matched queue unchanged.

Evidence: [trajectory audit](/home/jcole75/arc2026/docs/experiments/opencode_rlm_native_control_importfix1_trajectory_audit_20260909.md).


## September 9 implementation decision

The content audit of `8e5c0c38` confirms real hypothesis progression as well as
repeated file reads and manual geometric recounting. It does not justify using
phrase counts, long reasoning, or a training pass as a correctness oracle.
The already queued early-runnable-hypothesis treatment is the first intervention:
implement a concrete hypothesis, verify against demonstrations, and refine.
Do not silently add a time cap, mandatory feature-table checklist, or forced
six-call handoff to that frozen treatment. A stronger artifact milestone is a
separate future factor only if the simpler matched treatment fails to deliver
code earlier. Do not cancel a public task because its host score is zero.

The two shadow-screen requests per development task are queued; the matching
solver measurements are a separate preparation step. Forecast receipts alone
cannot validate the screening method. Keep those forecasts out of the solver
workspace and preserve per-task admission time so active-time predictions are
not compared against startup-inclusive clocks by accident.

Evidence: [content audit](/home/jcole75/arc2026/docs/experiments/opencode_rlm_native_control_importfix1_content_audit_8e5c0c38_20260909.md).
