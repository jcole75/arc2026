# Eight-vote YES/NO admission ordering on fresh public30

Status: prepared successor concept; use if the active early-rescue diagnostic fails its gate.

## Motivation and frozen screen

The historical 32-vote screen ranked ever-solved tasks above never-solved tasks but cost 429 seconds for 30 tasks. A deterministic prefix analysis found that eight votes per task (four identity and four r90) projected to 107 seconds, produced ever-solved AUC 0.659 and repeatedly-fast AUC 0.557, and placed 14/15 ever-solved plus 4/5 repeatedly-fast tasks in its first 15. This is retrospective development evidence and may be optimistic.

Run exactly four no-thinking `YES`/`NO` samples on each of `identity` and `r90`, temperature 0.8, top-p 0.95, four-token maximum, with the original prompt and seeds. Do not send query outputs, prior scores or historical outcomes.

## Admission policy

On the third 30-task/43-output public-evaluation panel already frozen in `opencode_quickconclusion_unmod2_fresh_pair_preparation_20260919.json`:

1. Rank tasks by YES fraction descending, breaking ties by task ID.
2. Put the top 12 ranked tasks in the first 15 admissions.
3. Add three deterministic random exploration tasks from ranks 16-30 using seed 20260933.
4. Order the remaining tasks by YES fraction, then task ID.
5. Run the promoted quick-conclusion OpenCode policy with `max_unmodified_solver_steps=6`, concurrency 15 and its normal 1200-second startup-to-cutoff clock.

The screen and OpenCode run have separate clocks, but score-per-hour uses their summed startup-through-cleanup occupancy. Report exact correct outputs and official task-averaged points separately.

## Comparison and decision

Compare with the prepared same-panel step-6 multi-test-first control. This panel has zero overlap with both previous quick-conclusion panels and its labels remain unopened during screening, ordering and generation.

Promote the admission policy only if its composite correct outputs/hour exceeds control and official points do not decrease. Preserve at least 20% exploration in any subsequent deployment. One favorable panel still requires replication before competition-notebook replacement.
