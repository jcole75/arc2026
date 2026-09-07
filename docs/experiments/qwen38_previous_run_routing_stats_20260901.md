# Qwen3.8 OpenCode retrospective routing statistics

## Decision

Use visible-size shortest-job-first (SJF) when the deadline may cut the run off.
Do not prioritize single-query tasks as a class, and do not deploy the current
visible-feature correctness router. A second independent OpenCode rollout has
real complementary coverage, but it belongs after first-pass breadth because
its marginal solves per hour are lower than the first shortest-task pass.

## Task size and runtime

Across three frozen full30 Qwen3.8 runs (90 task observations), within-run
Spearman correlations with task time were:

- prompt characters: `0.4471`;
- prompt tokens: `0.4402`;
- visible grid cells: `0.4348`;
- number of training pairs: `0.3698`;
- number of test queries: only `0.1616`.

The actual shortest120 experiment confirmed the scheduling consequence:

- shortest 30 overall: `13.5/30`, `3,902.81s`, `12.45` points/hour;
- shortest 30 single-query: `8.0/30`, `4,125.41s`, `6.98` points/hour.

The single-query panel was slower because its tasks were larger: mean
task-dependent prompt length was `1,585.6` tokens versus `1,321.7` for the
unrestricted shortest 30. Test-query count matters, but visible task size is
the stronger scheduling signal.

In the frozen c8 schedule simulation over the three full30 runs, visible-cell
SJF averaged `5.72` official points and `5.0` exact tasks by one hour, compared
with `3.56` points and `3.0` exact tasks for the median of 1,000 random orders.
Putting single-query tasks first yielded `5.11` points at one hour and was
inferior to visible-cell SJF.

## Correctness routing

Visible task features did not predict correctness reliably. The nested
leave-one-task-out ridge router had Spearman `-0.2750` and MAE `0.3363`, worse
than the train-mean baseline MAE `0.3257`. Prompt tokens and visible cells had
only weak correlations with exact-solve rate (`-0.0998` and `-0.0902`). Keep
these features for runtime ordering, not for skipping OpenCode or selecting a
solver.

## Independent-rollout repeatability

Nineteen tasks occurred in both shortest120 arms with identical solver
settings. The new matched retrospective found:

- runtime rank repeatability: Spearman `0.5140`;
- median second/first task-time ratio: `1.0131`;
- first run exact: `8/19`; second run exact: `6/19`;
- overlap: only `3` tasks solved by both;
- two-run union: `11/19`, a gain of `3` exact tasks over the better single run;
- exact candidate sets were byte-identical on `10/19` tasks.

A c8 SJF replay of the matched second-run durations takes `2,765.2s`, making
the incremental three union solves about `3.91` new exact solves/hour. This is
useful, but below the first shortest30 pass (`12` exact tasks in `3,902.8s`,
about `11.07` exact solves/hour). Therefore complete more first-pass tasks
before spending the same budget on rerolls.

Training verification is a strong necessary confidence signal in this sample:
neither arm produced an exact solve when the final program failed the training
verifier (`0/8` and `0/7`). Among training-pass tasks, exact rates were `8/11`
and `6/12`. It is not sufficient for correctness, but failed verification can
safely prevent wasting an attempt slot on that program.

## Successive reveal

The prior stateful successive-reveal gate already tested the proposed dynamic
protocol. It reduced the initial visible training payload, but generated
`60,230` output tokens and used `436.05s` of request time versus `5,925` and
`46.28s` for full context, with zero correct next-pair predictions, zero early
stops, and `0/4` for both arms. Do not deploy the current reveal controller.
Continue using ordinary full-context training-only verification and stop as
soon as all demonstrations pass.

## Evidence

- New matched result:
  `eval_out/qwen38_shortest120_repeatability_20260901/result.json`
  (`ecc78f77fe835d3adb98e2cf52ec3f1d4ac35974cecd469cbf972fb2bcdc56f3`).
- New analyzer:
  `scripts/analyze_qwen38_shortest120_repeatability.py`
  (`577862c0c6f8469f77ab28858646a6614cc0281a0c1ccf96f5b95a28cc429472`).
- Historical task statistics:
  `/media/jcole75/8T/arc2026-runs/qwen38_opencode_historical_task_stats_20260901`.
- Ordering simulations:
  `/media/jcole75/8T/arc2026-runs/arc_ordering_stats_20260901`.
- Actual shortest120 timing audit:
  `/media/jcole75/8T/arc2026-runs/qwen38_opencode_shortest120_timing_c8_gh200b_20260901`.
- Stateful-reveal audit:
  `/media/jcole75/8T/arc2026-runs/qwen38_stateful_successive_reveal_dev4_k1_gh200b_20260901_retry1`.

All generation runs were prompt-only with host-side solution scoring. The
retrospective uses solution labels only to measure outcomes, never as a hidden
task routing feature.

## Matched configuration contrasts across 36 prior runs

A second retrospective used the 36 terminal runs on the same 15-task panel.
The closest context-ceiling comparisons were split: the larger setting won
official quality in two comparisons and lost in two. The median change was
only `+0.1667/15` official at `+412.12s` wall, so historical results do not
support a simple monotonic context rule.

The two newer c8 comparisons do favor 32K:

- A, xhigh c8, 28K to 32K: `+0.5/15`, `+1` exact task, `+360.38s`;
- B, bounded/code-only c8, 30K to 32K: `+1.5/15`, `+1` exact task,
  `+463.86s`.

The older c15 24K-to-32K pairs went the other direction on quality and had
low exact-solve overlap (`0.44` and `0.29` Jaccard), which is more evidence of
stochastic/configuration interaction than a clean context effect. Keep 32K as
the current setting, but do not spend another full arm trying to establish a
universal context optimum.

Task stability also shows why easy-control panels mislead. Across the 36
runs, no task was solved more than 80% of the time; six tasks landed in the
useful 20-80% discriminative band, nine were below 20%, and three were never
solved. Future small setting gates should use the discriminative band. These
historical task IDs are valid for public experiment design only, never as a
hidden-test router.

New evidence:

- `eval_out/qwen38_matched_historical_contrasts_20260901/result.json`
  (`33b982b9073b8934e18e995bf0123d94e4a640270bc0c0be5e74da225afc2511`);
- `scripts/analyze_qwen38_matched_historical_contrasts.py`
  (`4eaec9084b689e41197f1ce0250a055f0e47b45e9c515374cb5ce6e33b0aa96b`).

The feature-router result also replicated on the broader 41-task union of the
two actual shortest120 arms. Nested leave-one-task-out Spearman was `-0.0922`
and MAE `0.3809`, again worse than the mean-only baseline MAE `0.3713`.
Prompt tokens (`-0.0844`), visible cells (`-0.0774`), and test-query count
(`+0.0329`) were essentially uncorrelated with exact-solve rate in this
restricted short-task sample. Training-pair count was the largest observed
feature correlation (`+0.2314`), but the out-of-fold multivariate router still
failed its promotion rule. This rules out using the current visible features
to skip tasks; their supported use remains deadline ordering only.

Broader-union result:
`eval_out/qwen38_shortest120_crosspanel_feature_stats_20260901.json`
(`20dd07fc7ca6bfd169efaf69f3725b084c0416c7757a596cb1164b6731c87a7c`).
