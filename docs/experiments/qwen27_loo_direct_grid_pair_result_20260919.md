# Qwen-27B LOO direct-grid routing result

The cheap direct-grid proxy is promising enough for a prospective allocation pair. Public30 pixel accuracy had AUC **0.730** (exact one-sided permutation p=0.019); task-disjoint dev16 had AUC **0.750** (p=0.079).

A second response for the same public30 tasks was embedded in the full120 screen under different per-task seeds. It independently retained AUC **0.680** (p=0.049); averaging both samples gave AUC **0.735** (p=0.018).

After deterministic normalization of single digit JSON strings, the model returned 29/30 and 15/16 parseable grids, with 1/30 and 4/16 exact held-out training predictions. Generation took 58.0s and 32,218 completion tokens; the combined startup-to-cleanup clock was about 191s.

An exploratory pixel-accuracy cutoff of 0.8 selected 7/12 historical public30 solves versus 3/18 below it. On dev16 it selected 8/9 versus 4/7. Because the dev distribution was inspected before the cutoff was durably recorded, this cutoff result is exploratory; the continuous AUC comparison is the clean preregistered replication.

**Decision:** do not discard low-score tasks. Test descending pixel score as a priority feature inside the multi-test-first OpenCode scheduler, charge the screen to the full clock, and reserve at least 20% of admissions for below-cutoff exploration. Promote only if a prospective matched pair improves official top-2 outputs/hour.
