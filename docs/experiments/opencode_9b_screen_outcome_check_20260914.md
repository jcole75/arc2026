# 9B difficulty screen: same-panel outcome check (development only)

This is a retrospective, host-side diagnostic. The direct 9B screen on the
public-evaluation-derived development15 panel returned 13 valid forecasts and
two parser/schema abstentions in 65.11 seconds of warmed runner time. It read
training pairs and query inputs, not query labels, and did not route solver
tasks. Source: the `direct_retry1/SUMMARY.json` in
`/media/jcole75/8T/arc2026-runs/opencode_local9b_judge27_screen_development15_20260909_direct_retry1`.
Its SHA-256 is `ec1007e72dde199b3b11cda7499dbf6d457434ddcc319e28fc9766b9b8578190`.

The two *budgeted15* solver artifacts on the same panel are
`eval_out/opencode_task_triage_budgeted15_seed20260909_20260909` and
`eval_out/opencode_task_triage_budgeted15_seed20260910_20260909`. Their frozen
`live_score/LIVE_SCORE.json` snapshots returned only 5/15 and 4/15 tasks,
respectively, with top-2 scores 3/15 and 2/15. The separate, better-timestamped
`clockfix2` solver measurement bundles stayed queued and have no outcome data.
The two frozen score-file SHA-256 values, in seed order, are
`5a344dc49a740ef0b2d926e0779edf7ca0e6eb6433b00a02ad8dd09534fed25d` and
`240080e65dfcd2d8b227941fa37e576f6cdf5227f2d08aa57c4e10586376d6f3`.

The screen gave four tasks a solve probability at least 0.90: `2ba387bc`
(0.98), `4e34c42c` (0.92), `b10624e5` (0.95), and `bf45cf4b` (0.92).
`2ba387bc` and `bf45cf4b` were correct in both budgeted seeds; the other two
were unreturned in both. One 0.35 forecast (`7ed72f31`) was correct in the
first seed and unreturned in the second. The remaining returned tasks were
`dbff022c` (screen abstention, incorrect both seeds) and `dfadab01` (0.45,
incorrect both seeds). The all-panel zeroes for unreturned tasks are valid
budget-score zeroes, but are **censored observations of task solvability**.

This weakly supports further measurement of the 9B screen's *response
contract*, not its predictive quality or routing value. The observed high
forecast wins are two tasks shared across seeds; there is no independent
same-panel solver run with complete task admission/publication timing. The
screen cost is nontrivial and its 65.11 seconds omit cold startup. Do not use
these forecasts to reorder the current GH200 run or claim a score gain. A
future selector test needs a task-disjoint development panel, full clock,
continuous admission with more tasks than slots, and explicit abstention and
censoring handling before a frozen prospective comparison.
