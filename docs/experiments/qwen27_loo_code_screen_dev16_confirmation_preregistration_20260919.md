# Qwen-27B one-shot LOO screen: dev16 confirmation

Status: frozen before generation

The public30 calibration produced no exact training-pair passes. Its only useful
signal was continuous held-out training pixel accuracy: AUC 0.60, exact
one-sided rank-sum p=0.103. The natural frozen promotion band
`heldout_training_pixel_accuracy > 0` selected 2/30 tasks, and both were solved
by at least one of the two historical OpenCode seeds; 8/28 below the cutoff
were solved.

Run the identical one-sample, no-thinking direct-code screen on the task-disjoint
dev16 panel. Keep model, prompt, deterministic held-out-pair rule, seed, 4,096
token ceiling, concurrency 15, normalizer, pinned verifier, and runtime fixed.

Primary target is whether the frozen nonzero-pixel band predicts a task solved
by the winning repair-ON OpenCode policy. Also report repair-OFF and either-arm
labels, AUC, selected/rejected counts, exact one-sided Fisher p, output-weighted
scores, wall time, and tokens.

Advance only to a prospective priority-routing trial if the frozen band selects
at least two tasks, contains at least one repair-ON solve, has higher repair-ON
solve rate than the rejected band, and one-sided Fisher p is at most 0.20. A
passing result authorizes priority only: retain at least 20% random exploration
because public30 had many false negatives. Failure rejects this one-shot proxy
configuration; do not tune another cutoff on dev16.
