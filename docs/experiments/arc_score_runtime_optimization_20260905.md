# ARC score/runtime optimization

Objective: obtain an effective, fast single-answer pass, then use measured spare budget for independent encodings or reversible AIRV views. Optimize the score/runtime frontier, not tokens alone. Full experiment sequence and budgets-to-freeze are in arc_score_runtime_optimization_goal_20260905.json.

## Trace audit findings

Reviewed corrected retry3 training artifacts, including f8b3ba0a, 30f42897 and 846bdb03. No evaluation thought chains or query labels were used to design changes.

1. Forced diversity consumes discovery effort. In f8b3ba0a the model identifies a natural frequency rule, then constructs a less direct spatial-envelope alternative to satisfy the two-hypothesis instruction. In 846bdb03 it explicitly searches for a distinct second mechanism despite already identifying the frame/pattern relationship. Test one best hypothesis.
2. Grid calls repeat discovery. The first-grid trace for 846bdb03 re-parses training pairs and repeatedly revises column counts instead of applying the committed rule directly. Compare an integrated reasoning-to-grid call against the two-stage approach; separately test dimension/row annotations and a query-only handoff.
3. Reasoning can remain unresolved at the budget boundary. In 30f42897 the committed program includes demonstration-specific exceptions and vague perimeter placement; the grid stage tries to reconstruct the intended rule. More words do not establish a consistent algorithm. Prompt for a concise shared rule with explicit dimensions and coordinate conventions, retaining reasoning and no correctness-verifier feedback.
4. A solved simple rule still incurs repeated counting and final JSON discussion in f8b3ba0a. This supports a bounded shorter-reasoning comparison, not disabling reasoning.

## Second-answer economics

Corrected training top1/top2: 4/16 to 5/16 and 5/16 to 6/16. Corrected evaluation: 1/15 to 1/15 in each replicate. Calls for the second grid and diversity retry account for 33.4–37.4% of reported training tokens and 32.2–36.9% of evaluation tokens. These are measured call-token fractions, not proven runtime savings. Removing second-hypothesis discovery may save additional work but needs a new run. Candidate 1 is unchanged by deleting later calls, but generating only one hypothesis changes the model policy and must be tested.

## Matched-budget comparisons

First compare one-hypothesis/two-stage and integrated single-answer policies on training tasks. Report top1, valid coverage, per-item and total tokens, startup-inclusive wall time, item latency, and GPU throughput at concurrency16. Freeze the candidate before the exploratory eval15 check. The reused eval15 is not an independent holdout.

Only after one pass is competitive, compare two digit seeds, digit plus a fixed alternate encoding, and fixed reversible rotations/reflections/color permutations with inverse-mapped predictions (AIRV). Use the same overall budget, predeclared seeds/transforms and label-free candidate ranking. Select at most two unique grids per query; report actual top2, not the oracle union over all generated candidates. Encoding experiments are newly authorized for this efficiency objective; do not resume the old cancelled encoding queue.

Existing corrected fast/screening arms are separate baseline evidence. No new optimization results are claimed yet. The app goal creation was rejected because the older blocked encoding goal remains unfinished; the new user-requested goal is recorded in the adjacent JSON without falsely marking that old goal achieved.
