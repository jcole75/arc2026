# Qwen-27B admission-signal review

## Decision

Retain **ever solved** as a coarse offline target, but do not use the binary label alone. The
deployable objective is expected correct test outputs per charged second. A useful router must
predict both the chance of an exact output and the chance that the task returns before the shared
deadline, then multiply by the visible number of test outputs.

## Evidence

- The host-only solvability snapshot contains 56 fresh, sealed OpenCode runs and all 120 ARC2 public
  evaluation tasks. Thirty-seven tasks were ever solved and 17 were solved within 1,200 seconds
  at least twice.
- Ever-solved labels are strongly exposure-confounded: ever-solved tasks had 38 median historical
  exposures, versus 3 for never-solved tasks. Raw binary classification would partly learn the
  experiment allocation policy.
- On the 26 historically observed tasks in the first self-assessment panel, strict YES fraction
  had exploratory AUC 0.696 for ever solved, but only 0.462 for repeatedly solved within 1,200
  seconds. Structural near-miss features did not establish a reliable fast-solve predictor.
- The first prospective, task-disjoint test did establish allocation value: the eight-vote screen
  plus quick-conclusion treatment produced 2/43 exact outputs and 2.0 official points, versus
  0/43 and 0.0 for the matched multi-test-first control. Charging the complete screen and solver
  clocks gives 4.95 exact outputs/hour.
- The first treatment selected only 20 visible query-output opportunities in its first wave,
  versus 28 for the control. Therefore the final frozen treatment ranks YES fraction times visible
  query count and retains three seeded exploration tasks.

## Valid modeling target

For each historical task/run exposure, retain:

1. whether the task returned before cutoff;
2. whether any test output was exact;
3. whether every test output was exact;
4. exact outputs earned;
5. task latency and shared-clock cutoff;
6. visible test-output count;
7. policy, seed, model and panel identifiers.

Estimate completion and exact-output probabilities from exposure-level rows. Use grouped,
task-disjoint validation. Exposure count may be used only to model label uncertainty, never as a
deployable feature for a new task. The host-only table includes empirical rates and Beta(1,1)
Laplace-smoothed completion, any-hit and exact-solve probabilities.

## Promotion boundary

Do not promote from retrospective AUC or the first favorable panel alone. The exact final public30
control, eight-vote output-utility screen and matched treatment are frozen and running in sequence.
Promote only if the fully charged treatment correct-output rate exceeds the control and official
task-averaged points do not decrease. If that replication passes, the next step is a physical
four-L4 test of the integrated screen-plus-solver notebook. If it fails, keep quick-conclusion and
multi-test-first as the competition baseline and use this label table only for new task-disjoint
router research.

All query outcomes in this review and its source table are host-only analysis labels. They must not
be exposed to generation or used to route the same evaluation tasks prospectively.
