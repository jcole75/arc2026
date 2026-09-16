# Visible-size admission: three paired public30 development runs

The [fail-closed terminal receipt](opencode_visible_sjf_three_seed_terminal_20260914.json)
verified six sealed runs against one content-hashed 30-task/43-output panel,
each arm's own 3,600-second startup-inclusive cutoff, frozen plan identity,
local host-only scoring, and matching pre/post stop output hashes. This is
the **exposed public-evaluation diagnostic panel**, not an unexposed
confirmation or a Kaggle result.

| Seed | Challenge order top-1/top-2 | Visible-size top-1/top-2 | Returned tasks, challenge / size | Size minus challenge |
| --- | ---: | ---: | ---: | ---: |
| 20260910 | 9/43 · 9/43 | 11/43 · 11/43 | 12 / 15 | +2 |
| 20260911 | 10/43 · 10/43 | 10/43 · 10/43 | 15 / 12 | 0 |
| 20260912 | 9/43 · 9/43 | 8/43 · 8/43 | 21 / 13 | -1 |

Across three charged run-hours, visible-size order produced 29 versus 28
correct top-2 outputs (9.67 versus 9.33 per hour, +3.6%). It yielded 20
versus 16 fully solved tasks across runs, but official output-weighted score
remains the primary objective. The task-cluster bootstrap conditional on
these three seeds gives a mean +0.33 output per run with a 95% interval
[-4.67, +5.00]; it does not quantify across-seed uncertainty. One seed won,
one tied, and one lost.

The visible-size arms reached their paired control's final score at least
20% faster by conservative checkpoint bounds on the first two seeds. On the
third seed they never reached 9/43, so that speed result did not replicate.
At 40 minutes across all three runs the recorded checkpoints show 23 versus
19 correct outputs for size versus challenge; at 50 minutes 27 versus 23;
and at the full hour 29 versus 28. These are fixed-clock development
descriptives, not interpolated solve times or a new early-stop policy.

The first 15 planned admissions do not support a simple "small means more
solvable" story: size order yielded 7/22, 6/22, and 5 outputs on the three
seeds' first waves, compared with challenge order's 8/24, 7/24, and 5.
The earlier speed effect is consistent with turnover and later admission,
but the third seed had fewer returned tasks under size order. Censored or
unstarted tasks are not labeled unsolvable.

A separate [runtime association receipt](opencode_visible_size_returned_runtime_20260914.json)
compares visible cell count with observed task seconds within each sealed
arm. Spearman correlations span -0.21 to +0.12 across the six arms (12–21
returned tasks each), with no stable positive association. This is only a
returned-task diagnostic: selection and the one-hour cutoff hide durations
for censored tasks, and the six arms reuse the same task IDs. It does not
prove size is uninformative for all tasks or for a different solver.

**Decision:** retain challenge order as the control and do not promote the
visible-size heuristic from this evidence. Continue the already queued
tool-visibility interface pair unchanged. Audit the remaining order-run
traces to locate the third seed's lost coverage and decide whether a
different task-selection/compute-allocation mechanism merits a separate,
predeclared test. Any candidate still needs independent confirmation and
physical four-L4 timing before a competition claim.
