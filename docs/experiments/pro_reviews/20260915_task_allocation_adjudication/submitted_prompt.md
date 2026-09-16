Act as a skeptical experiment designer for our fixed-model OpenCode/RLM ARC-2 solver. This is an offline development review. No query outcome or task ID may become a live solver feature. Separate facts from mechanism hypotheses and do not treat censored or unstarted tasks as failures.

Objective: maximize official top-2 correct test outputs per startup-through-cleanup charged hour. The runner has more tasks than concurrent slots and continuously admits replacements. The current solver policy is independently being replicated; do not recommend changing those frozen runs.

Prospective admission-order evidence on one exposed public30 panel, three paired seeds, one charged hour per arm:
- Challenge order: 28/129 correct top-2 outputs across three runs, 9.33/hour.
- Ascending visible grid-cell count: 29/129, 9.67/hour, +3.6% aggregate.
- Seed deltas size minus challenge: +2, 0, -1 outputs.
- Fully solved tasks: 20 size vs 16 challenge, but output-weighted score is primary.
- Size reached each paired control's terminal output count at least 20% earlier on two seeds, but never reached it on the third.
- Size-order first waves were not more accurate: 7/22, 6/22, 5 outputs vs challenge 8/24, 7/24, 5.
- Returned-task visible-size/runtime Spearman correlations across six arms ranged from -0.21 to +0.12 and are conditioned on selection/censoring.
- Task-cluster bootstrap conditional on these seeds: [-4.67,+5.00] outputs/run; this is not seed uncertainty.
- A task-disjoint selector-eligible table has only 21 tasks. Historical runs returned 10/21 and 7/21, leaving 11 and 14 censored; only 3-4 observed completed failures per run. No selector has been fitted.
- The current strongest rescue policy differs from the older solver used here, so any selection policy must be retested prospectively after the solver baseline is frozen.
- Query labels remain host-only retrospective outcomes. Every 30-task run retains all 43 outputs in the denominator.

A reproducible local evidence packet with the sealed six-run receipt, hashes, label-free feature/order receipts, censored table, and primary-paper applicability note is archived separately. This prompt deliberately gives the decision-relevant aggregate without current partial rescue outcomes.

Return a short ranked decision memo answering:
1. Reject visible-size SJF, retain it only as a weak prior, or spend another paired run? State the decision-changing evidence.
2. What is the single highest-information, low-cost next selection/compute-allocation experiment after rescue replication freezes the solver? Compare challenge order, seeded random sensitivity, a coarse exploration-preserving visible-feature schedule, a cheap early training-progress probe, and per-task timeout policies.
3. Specify the smallest prospective 30-task continuous-admission A/B: frozen features, paired seed/order schedule, score-time endpoint, censoring report, and falsifier. Charge all probe costs.
4. What data volume and task-disjoint validation would justify a learned selector? Propose incremental collection without thousands of full runs or any online query labels.
5. Identify inferential mistakes in the current analysis that would change the next action.

For every proposed mechanism give alternatives, smallest intervention, falsifier, charged-time implication, and leakage/censoring risks. Do not promote from this exposed panel and do not calculate an oracle routing policy from task outcomes.
