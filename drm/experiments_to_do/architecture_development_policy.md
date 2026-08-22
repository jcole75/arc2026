# Architecture Frontier Policy

**Version:** 1.0
**Status:** proposed for immediate use
**Drafted:** 2026-08-16
**Scope:** new DRM backbones, recurrent blocks, support encoders, routing and
halting mechanisms, architecture-level losses, and architecture-dependent
inference controllers
**Primary decision:** no architecture is promoted from a single recipe at a
single scale. We compare tuned performance frontiers across scale, then confirm
the decision at a held-out scale and on disjoint ARC tasks.

## Why this policy exists

The immediate motivation is Lourie et al.,
[Small-Scale Experiments: Are We There Yet?](https://arxiv.org/abs/2608.11859).
The paper shows that scaling laws can be visible at only about four million
effective parameters, but only on the **fully tuned frontier**. In their
seven-hyperparameter model-ladder experiment, 4 or 16 sampled configurations
did not reveal the law, 64 revealed it imprecisely, and 256 produced accurate
held-out extrapolation. Small models were more sensitive to hyperparameters;
as parameter count increased, good configurations occupied more of the search
space and the fitted effective dimension of the hyperparameter loss surface
fell toward one.

That finding changes the interpretation of a cheap architecture screen. A
candidate that loses under one inherited optimizer recipe may be a bad
architecture, or it may simply have a different small-scale optimum. Conversely,
a candidate that wins one short run may be exploiting a scale-specific recipe.
The unit of comparison must therefore be an estimated tuned frontier, not an
individual run.

The paper also gives important limits:

- a scaling curve is most reliable near observed data; far extrapolation is
  dominated by an unstable estimate of irreducible loss;
- fixed pretraining data is what makes pretraining loss a usable proxy for
  capabilities;
- architecture sensitivity is itself evidence: an architecture that requires
  a tiny, fragile optimum carries a real operational cost; and
- the result is for model-centric research. Changing the data, curriculum, or
  supervision invalidates the clean architecture comparison.

Several related results sharpen the policy:

- [Hyperparameter Loss Surfaces Are Simple Near their Optima](https://openreview.net/forum?id=IAoSG4Q2xC)
  provides the noisy-quadratic diagnostic used to assess whether random search
  has reached the asymptotic region and to estimate tuning difficulty.
- [LLMs on the Line](https://proceedings.mlr.press/v267/mayilvahanan25a.html)
  finds that fixed data, more than architecture, determines loss-to-capability
  correspondence. We must not use a smooth-loss proxy after changing ARC data
  unless we revalidate the relationship.
- [Scaling Laws vs. Model Architectures](https://arxiv.org/abs/2207.10551)
  shows architecture rankings can reverse with scale. A single small model is
  not a scale-free verdict.
- [DataDecide](https://arxiv.org/abs/2504.11393) finds that a carefully measured
  single-small-scale ranking can beat more complicated scaling fits for data
  decisions, and that continuous likelihood metrics are more predictable than
  thresholded task accuracy. We will retain the simple ranking as a mandatory
  baseline and use smooth metrics for screening only after ARC-specific proxy
  validation.
- [Mechanistic Design and Scaling of Hybrid Architectures](https://arxiv.org/abs/2403.17844)
  shows that targeted synthetic capability tests can help shortlist primitives
  before full scaling experiments. Mechanistic probes are filters, not final
  quality evidence.
- [Composer](https://arxiv.org/abs/2510.00379) demonstrates structured
  small-scale search for hybrid architectures and the importance of preserving
  architectural topology when scaling a winner.
- [Skaling](https://arxiv.org/abs/2608.07222) shows that standard separable
  parameter/data laws can fail in data-scarce and overtrained regimes. A
  coupled law is a useful challenger model, not an automatic replacement.

### What we do not import from the paper

The central paper is a first-version language-model study on a decoder-only
Llama variant, one FineWeb-Edu data distribution, BPC validation loss, and
roughly 4M-268M effective parameters. Its large random searches primarily hold
training/data/model seeds fixed while changing configurations. It does not
establish that 256 trials is sufficient for DRM, that its noisy-quadratic fit
will hold for ARC exact match, or that BPC-style capability correspondence
survives denoising, TTT, recurrence, or altered training data. We adopt its
experimental logic and diagnostics, not its numerical constants or domain
claims.

## Non-negotiable rules

1. **Classify the experiment before running it.** It is either a model-centric
   architecture comparison, a retrofit/continuation comparison, an
   inference/post-training comparison, or a data-centric experiment. Claims
   from one track do not silently transfer to another.
2. **Hold data fixed for architecture claims.** Source pools, weights,
   augmentation distribution, example order, support construction, validation
   split, and evaluator stay fixed. A change to any of these creates a separate
   data or interaction experiment.
3. **Tune each architecture fairly.** Use paired hyperparameter proposals where
   parameters are shared, but allow architecture-specific parameters and
   optima. One inherited recipe is a smoke test, not an architecture verdict.
4. **Compare real resources.** Record measured training time, examples per
   second, peak memory, executed FLOPs or a documented proxy, and inference
   cost. Recurrent weight sharing, sparse routing, adaptive depth, and AIRV
   make raw parameter count inadequate.
5. **Use at least three well-separated scale points.** Two may fit a trend; the
   third is held out to test it. Prefer at least a 4x change in active parameter
   count or per-example executed compute between adjacent rungs. Nearby
   checkpoints do not substitute for scale separation.
6. **Keep scale-up local.** Promote only to the next validated rung. Do not
   choose an architecture because two fitted curves cross far beyond observed
   compute or because one has a lower fitted asymptote.
7. **Separate training and inference budgets.** Report quality at equal
   training steps, equal training time/compute, and equal inference budget.
   Pass@1, pass@2, and pass@K remain separate outcomes.
8. **Require disjoint confirmation and replication.** The final candidate must
   survive a held-out scale, a disjoint ARC suite, and at least two independent
   confirmation seeds. A one-seed pass-rate change is descriptive.
9. **One mechanism first.** New components enter as isolated arms against their
   matched parent. Combinations require a factorial or explicit interaction
   test after both components show individual value.
10. **Preserve lineage and failures.** Every promoted or rejected result keeps
    its source contract, config, code hash, search distribution, selected runs,
    metrics, and terminal status. Checkpoint retention follows the
    [checkpoint preservation policy](checkpoint_preservation_policy.md).

## Four experiment tracks

### Track A: new backbone or model family

Use when the architecture can be trained comparably from initialization at
several capacities. Train the candidate and baseline on the same fixed data at
matched examples/tokens and measure a quality-vs-training-compute frontier.
Fit a scale law only after the tuned frontier is established at each rung.

For the current DRM family, the default exploratory ladder is width 256, 512,
and 1,024 with cycles and semantics held fixed. Because width approximately
changes matrix compute quadratically, these are meaningfully separated rungs.
Width 1,280 or 2,048 is a confirmation/target rung, not the first search point.
If an idea is intrinsically depth- or recurrence-dependent, preregister a
compound ladder that preserves its intended width/depth/recurrent topology.

### Track B: checkpoint retrofit or continuation

Use for a module added to an existing dense checkpoint through zero-init or
checkpoint conversion. At each scale, candidate and parent must start from the
same source checkpoint and receive the same subsequent examples. Analyze the
paired candidate-minus-parent change at each scale; do not fit absolute losses
across source checkpoints of unequal maturity.

A valid three-rung retrofit study therefore requires a matched source lineage
at each rung. If only one source width exists, the result is a matched local
screen and must be labeled as such; it is not scaling evidence.

### Track C: inference controller, TTT, RL, routing, or adaptive compute

Pretraining parameter laws are not the primary tool when the candidate changes
test-time optimization, number of denoising calls, branch count, route policy,
or sampling. Construct an empirical Pareto frontier over:

- adaptation/training compute;
- mean and tail inference latency;
- executed recurrent updates and candidate count;
- pass@1, pass@2, and the preregistered pass@K; and
- memory and failure rate.

The scale ladder should vary real inference budget, not just nominal maximum
depth. A controller is promoted only if it dominates or extends the parent's
quality-cost frontier. Oracle branch coverage can diagnose opportunity but is
not deployable quality.

### Track D: data, curriculum, augmentation, or supervision change

Treat this as data-centric even if the implementation is inside a model class.
Do not invoke fixed-data loss-to-capability correspondence. Run a separate
matched study with exact ARC metrics, provenance/overlap audit, and transfer to
disjoint tasks. Architecture and data changes should be crossed factorially or
tested sequentially; an all-in arm cannot attribute the gain.

## Stage-gated workflow

### Stage 0 - proposal and preregistration

Before implementation, the experiment note must specify:

- the causal mechanism and a falsifiable prediction;
- the matched parent and negative/ablated control;
- track A, B, C, or D;
- what is held fixed and what is allowed to vary;
- the scale ladder and target rung;
- the search space and sampling distributions on appropriate linear, log, or
  logit scales;
- the primary smooth metric, exact-match metrics, and smallest effect worth
  scaling;
- training- and inference-compute definitions; and
- promotion, stop, and disjoint-confirmation rules.

An idea without a mechanism may enter exploratory search, but it cannot be
described as mechanistically validated.

### Stage 1 - identity, correctness, and systems screen

Require the existing engineering contracts appropriate to the arm:

- disabling the feature reproduces the parent;
- zero-start conversion is logit-bit-exact when claimed;
- evaluation is deterministic and does not consume unrelated RNG streams;
- gradients reach every intended branch and remain finite;
- actual sparse/adaptive execution matches the accounting;
- source, config, optimizer, EMA, RNG, and dataloader lineage are recoverable;
  and
- throughput, peak memory, compile behavior, and OOM boundary are measured.

Failure here rejects the implementation, not necessarily the hypothesis.

### Stage 2 - mechanistic capability probes

Use cheap unit tasks that isolate the proposed advantage: object binding,
row/column relation, symmetry, copying, variable-length recurrence, branch
choice, error correction, or another preregistered ARC primitive. Include a
content-matched negative control. Measure whether the mechanism activates and
whether counterfactual use changes outcomes.

These probes shortlist candidates. They never replace fixed-data validation
loss or evaluator-faithful exact match.

### Stage 3 - small-scale frontier mapping

At each exploratory rung:

1. Run a production-shaped batch/throughput sweep.
2. Sample a broad hyperparameter search. Default to 32 paired configurations,
   then double to 64, 128, and at most 256 while frontier diagnostics still
   justify more search. These counts are starting points, not evidence by
   themselves.
3. Include, as applicable, logical batch size, main and auxiliary learning
   rates, warmup, weight decay, optimizer family or assignment, EMA, and every
   architecture-specific regularizer/controller coefficient. Do not hide a
   candidate-only tuned coefficient while freezing baseline-critical values.
4. Use aggressive early stopping or successive halving for clearly divergent
   runs, but preserve enough full-budget random draws to estimate the tail.
5. Re-evaluate the top configurations with independent seeds and a common
   full-budget protocol.

Search may stop only when all of the following hold:

- the optimum is not pinned to an unexplored search boundary;
- two independent halves or search batches give the same practical winner;
- doubling the search no longer changes the estimated frontier by the
  preregistered smallest effect of interest;
- top-run seed variance is smaller than the claimed architecture gap, or the
  uncertainty is carried forward explicitly; and
- the best-score tail is compatible with a stable asymptotic region. Use the
  noisy-quadratic/OPDA diagnostic when sample size and metric behavior support
  it; otherwise use bootstrap convergence and say that the stronger diagnostic
  was unavailable.

Report two distinct quantities:

- **tuned-frontier quality:** the estimated best attainable result; and
- **tuning tax:** search compute, best-to-median regret, near-optimal search
  volume, divergence rate, and sensitivity to recipe transfer.

Hard-to-tune behavior is not automatically fatal, but the tuned gain must
justify the operational burden.

### Stage 4 - proxy validation and held-out scale

For ARC, smooth training metrics are screening proxies, not assumed endpoints.
Across architectures and scales, test whether evaluator-faithful cell loss or
likelihood preserves the ordering of pass@1/2/K on a suite with enough signal.
Plot the relationship and report rank correlation with uncertainty. If equal
loss does not imply comparable exact-match behavior, stop using loss alone for
that comparison.

Fit both the simplest useful model and challengers:

- single-small-scale ranking;
- a standard separable parameter/data scaling law when applicable; and
- a coupled parameter-data law when data scarcity or overtraining is visible.

Select the model by held-out-rung error, not in-sample fit. The held-out rung
must remain untouched during search-space revision and model selection.

### Stage 5 - compute-matched target confirmation

Advance at most one primary candidate plus a preregistered uncertainty backup.
At the next rung, rerun a narrow local tuning sweep rather than blindly copying
the small-scale optimum; larger models are expected to be less sensitive, but
that expectation is a diagnostic to check.

Promotion requires:

- an advantage or useful Pareto extension at equal training compute/time;
- no hidden loss at the deployment inference budget;
- preserved proxy-to-exact relationship, or direct exact-match evidence;
- the preregistered effect on a disjoint task suite;
- confirmation on at least two seeds; and
- no leakage, source-lineage, or evaluator-protocol failure.

If the candidate wins only at equal steps while losing at equal time, report it
as an algorithmic/optimization result, not an efficient architecture win.

### Stage 6 - deployment and learning record

Only a Stage-5 winner may become a default architecture. The final record must
include the complete search table, not only selected runs, so later work can
re-estimate the frontier and learn from negative results.

Use these claim labels consistently:

1. `engineering-valid`
2. `mechanism-observed`
3. `smooth-metric-promising`
4. `tuned-frontier-winner`
5. `held-out-scale-winner`
6. `disjoint-task-confirmed`
7. `deployment-qualified`

Never collapse the labels into "better architecture."

## Required artifact contract

Every architecture program writes a machine-readable manifest containing:

```yaml
policy_version: architecture-frontier-v1
track: A  # A, B, C, or D
hypothesis: ...
candidate: ...
matched_parent: ...
source_checkpoint_by_scale: {}
code_commit: ...
dirty_diff_hash: ...
data_manifest_hash: ...
evaluation_suite_hash: ...
scale_axis: active_parameters  # or executed_flops, training_time, inference_updates
scale_rungs: []
held_out_rung: ...
search_space: {}
search_seed: ...
training_seeds: []
primary_smooth_metric: ...
exact_metrics: [pass_at_1, pass_at_2, pass_at_k]
smallest_effect_of_interest: ...
training_compute_definition: ...
inference_compute_definition: ...
promotion_rule: ...
stop_rule: ...
status: proposed
```

Each run additionally records the proposed configuration index, realized
architecture shape, actual logical batch, optimizer assignment, steps/examples,
wall time, throughput, peak memory, executed-compute proxy, source and output
hashes, smooth metrics, exact metrics where evaluated, and terminal status.

## Effect on existing DRM evidence

This policy does not erase prior matched screens. The routed-loop and
ClockFiLM programs remain useful evidence about mechanics, local smooth
metrics, exact-match behavior, and compute cost at their tested width and
recipe. Under the new claim taxonomy, however, a single-width, fixed-recipe,
single-seed comparison is not a tuned-frontier or scaling result.

In particular, the ClockFiLM attention-residual/predictive-coding rejection is
still valid for that lineage and budget because the additions lost badly under
both equal steps and equal time. It should not be generalized into a theorem
that those mechanisms cannot work at any scale or recipe. A revival would need
a new preregistered mechanism, a broadened candidate-specific search, and the
three-rung Track-B protocol rather than rerunning the same arm.

Likewise, future RouteLoop, support-encoder, recurrent-depth, or hybrid
architecture proposals should use width 256/512/1,024 frontier mapping before
consuming a width-1,280 or width-2,048 pretraining lineage, unless the proposal
documents why its mechanism cannot exist on that ladder. Exceptions are
allowed, but must be explicit risk decisions rather than silent shortcuts.

## Short operational rule

**Search broadly at tiny scale, compare tuned and compute-matched frontiers,
validate one rung beyond the fit, confirm exact ARC behavior on disjoint tasks,
and scale only the locally verified winner.**
