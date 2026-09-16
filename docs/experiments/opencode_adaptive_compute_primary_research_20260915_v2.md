# Adaptive compute for OpenCode ARC: evidence and next gate

## What the literature changes

The useful target is not a scalar prediction of task difficulty. It is the
**marginal probability that another unit of compute changes the answer**, net of
its cost. Adaptive allocation can otherwise waste the budget on both already
solved tasks and tasks that remain unsolved at every budget.

Zhai et al., *Adaptive Test-Time Compute Allocation for Reasoning LLMs via
Constrained Policy Optimization* (<https://arxiv.org/abs/2604.14853>), optimize
`accuracy(task, budget) - lambda * cost(budget)` and report an inverted-U
allocation: extra budget goes mainly to the responsive middle rather than the
hardest tail. Their learned policy requires per-instance response curves at
multiple budgets before it can imitate the oracle allocation.

Zuo and Zhu, *Strategic Scaling of Test-Time Compute: A Bandit Learning
Approach* (<https://arxiv.org/abs/2506.12721>), likewise treats allocation across
queries as an online learning problem and reports gains on math and code by
separating solvable challenging inputs from wasteful ones.

Manvi, Singh, and Ermon, *Adaptive Inference-Time Compute: LLMs Can Predict if
They Can Do Better, Even Mid-Generation* (<https://arxiv.org/abs/2410.02725>),
shows that a cheap mid-generation restart-benefit signal can recover much of a
large repeated-sampling gain. Its direct applicability is limited here because
our current OpenCode policy produces one long stateful tool trajectory, and the
published self-evaluation signal was trained for that purpose.

## Current ARC evidence

The current challenge-order versus seeded-random successor tests whether fixed
admission order affects whole-panel correct outputs per charged hour. It does
not test adaptive compute and should not be interpreted as a selector.

The one-seed repair ablation is consistent with a high-value but expensive
action: full rescue plus thinking repair returned 15 correct top-2 outputs from
16 completed tasks, while rescue without thinking repair returned 5 correct
outputs from 29 completed tasks at essentially the same charged hour. Because
concurrent trajectories and which tasks returned changed, this is not a
task-level counterfactual dataset.

The verifier-receipt audit identifies a clean cost reduction inside the valuable
repair action: 15/15 repeated-test cases were standalone feedback-acquisition
responses, together 8.33% of reported repair tokens. That mechanism can be
tested without deciding which task receives repair.

## Next bounded program

1. Finish the frozen task-order block. Keep challenge order as the reference
   unless both paired random-order rate differences are positive and the pooled
   gain is at least one correct output per charged hour.
2. In those runs, log a **shadow-only** feature row at the first-candidate
   boundary. Candidate features may include elapsed time to first non-stub,
   model-reported tokens, source length, verifier return status, training-pair
   exact count, minimum and mean training-cell accuracy, error class, task train
   pair count, grid dimensions, color count, and query count. Do not change live
   allocation and do not send query labels to the solver.
3. Join retrospective host scores only after the run is sealed. Keep censored
   tasks censored. Measure whether any feature predicts the **incremental value
   of repair**, not merely eventual correctness.
4. Do not train or deploy a selector from the current roughly 19 repair entries.
   First collect randomized action evidence on task-disjoint exposed development
   tasks under at least two seeds. Use the previously accepted 150-200 distinct
   task gate before a learned selector.
5. Once enough action curves exist, compute the offline Lagrangian oracle over
   discrete actions such as stop after candidate, deliver verifier receipt and
   repair, or spend one additional bounded repair tranche. Compare learned GBM,
   static heuristic, challenge order, and uniform repair on task-disjoint data.
   Charge the probe and all unfinished tasks.

The immediate experiment remains the candidate-bound verifier receipt because
it reduces measured redundant work inside the proven valuable repair path and
does not require an underpowered task selector.
