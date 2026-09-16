# Task-level compute allocation: evidence and a bounded next gate

Status: research design only. No new scheduler has been deployed or scored.
The frozen native-continuation control/treatment pair remains the active GH200
comparison; this note does not change its queue, limits, or payloads.

## Measured bottleneck here

The [three-seed visible-size admission comparison](opencode_visible_sjf_three_seed_decision_20260914.md)
produced 29 versus 28 correct top-2 outputs across three one-hour runs, with
paired deltas +2, 0, and -1. Visible cell count had Spearman correlations
between -0.21 and +0.12 with observed runtime across six returned-task arms.
That is not a demonstrated task selector. In the earlier
[native-continuation execution audit](opencode_native_treatment_execution_efficiency_20260909.md),
one censored task consumed 6.16M of 25.51M observed completed-step tokens
while its solver was still the original stub. This identifies a possible
*no executable delivery* cost, but is one selected tail, not a population
estimate. The current frozen pair already limits unmodified solver steps; a
new rule must be measured against that actual reference, not a cap-free run.

A first [all-stage returned-group audit](opencode_inline_feedback_control_stage_progress_20260914.json)
and [matched treatment audit](opencode_inline_feedback_treatment_stage_progress_20260914.json)
show why the signal definition matters. All 11 control and 13 treatment
returned groups eventually passed a training-only check, but only two
control and zero treatment groups first passed in the initial solver stage;
the first pass occurred in `first_candidate_thinking_repair` for 7/11 and
11/13 respectively. The median estimated first-pass offset was about 99.9%
of reported task duration, because the watch stops a stage on pass. A pass is
therefore useful for promptly finalizing and freeing a slot, but is too late
to be an early difficulty screen. First non-stub source observation occurred
in 9/11 and 13/13 returned groups, at median estimated fractions 0.83 and
0.52 of task duration. These are selected returned-group diagnostics with
approximate stage offsets; they exclude censored work and cannot attribute
the arm difference to feedback or predict a prospective scheduling gain.

## Primary research and transfer limits

- [Snell et al., 2024](https://arxiv.org/abs/2408.03314) find that the value
  of test-time search/revision depends on problem difficulty; their
  difficulty-aware allocation used up to about fourfold less computation
  than a best-of-N baseline in their evaluated setting. This supports testing
  marginal value of compute, not a fourfold ARC speed prediction. Their
  paper uses model/verifier machinery and tasks unlike our code-agent
  continuous-admission setting.
- [Zhai et al., 2026](https://arxiv.org/abs/2604.14853) formulate accuracy
  under a global compute budget and learn a cheap policy to imitate
  outcome-informed optimal per-instance budget labels. The reported MATH and
  GSM8K experiments include 200 questions per benchmark and up to 12.8%
  relative accuracy gain on MATH under matched budgets. Their training-stage
  oracle uses correctness curves; such labels can only be used on designated
  development tasks here. A learned ARC router trained on a few exposed
  tasks would have high variance and needs task-disjoint validation.
- [Bulut, 2026](https://arxiv.org/abs/2609.03436) shows why high pooled
  accuracy for early reasoning-trace outcome probes can mostly measure which
  problem was presented. In a reconstructed public reasoning-model probe,
  pooled AUROC 0.849 at four tokens fell to within-problem AUROC 0.496.
  This is mathematics/reasoning-model evidence, not an ARC-agent null.
  Between-task difficulty can still help our admission order. A claim that
  early *within-task* model thoughts identify a doomed attempt must beat a
  task-only baseline and be tested within task.

## Smallest falsifiable ARC test

First assemble a task-disjoint, censored-aware development table from sealed
OpenCode runs: inference-visible grid and demonstration features, admission
time, first non-stub source time, first training-verified source time, first
eligible query commit, completed-step tokens, actual task-slot occupancy,
and the host-only retrospective top-2 result. Preserve never-admitted and
unfinished groups as censored; do not label them failures or unsolvable.
Existing repeated seeds on the same task IDs are not independent task data.

Compare three frozen baselines offline before another GPU run: challenge
order; the already-tested visible-size order; and a minimal progress-aware
rule that prices incremental slot time after repeated no-write steps. The
rule may use only live source/verification state and a predeclared threshold,
never query answers, prior scored artifacts for the same task, or an
outcome-derived oracle at inference. Report missing-event coverage, false
early-abandon examples, admitted-task turnover, and score-time *bounds* under
counterfactual uncertainty. An offline replay can reject an obviously costly
rule but cannot establish its score gain, because moving one slot changes
concurrency and subsequent trajectories.

Only if a simple policy survives this gate, freeze it for a prospective
public30, c15 continuous-admission paired comparison at the same actual
startup-through-cleanup hour as challenge order. Account for screening,
probes, source checks, cancellation, and cleanup. Require paired seeds and
unexposed confirmation before promotion; measure physical four-L4 behavior
before a competition claim. The outcome to optimize is **new correct top-2
outputs per charged hour**, not throughput of completed task records or a
difficulty classifier's AUROC.
