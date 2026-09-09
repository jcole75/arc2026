# How much can compaction removal help the matched RLM run?

Compaction is a substantial cost, but its cost is concentrated outside the earliest six solved points. It generated 36.88% of assistant output tokens and occupied 32.98% of summed timed assistant-message durations in the completed text RLM reference. These message durations overlap across tasks and are not GPU service time.

The host-only replay below subtracts a fraction of each task's measured compaction message duration from its first immutable delivery checkpoint. It preserves the same answers and assumes every other duration remains fixed. It reads completed-run host scores, not query solutions, and writes no solver or scheduling input.

| Compaction time removed in the projection | First 6 official points | Points by the 17.50-minute target | Last answer delivered |
|---|---:|---:|---:|
| 0% — observed checkpoints | 35.02 min | 3/15 | 130.62 min |
| 50% | 32.51 min | 3/15 | 109.02 min |
| 100% | 30.00 min | 4/15 | 87.41 min |

Even the zero-cost-compaction scenario needs another 1.71× uniform speed increase to bring its first six points inside the target. Final policy completion would still need to be demonstrated; first-six timing alone does not satisfy the goal.

These are **fixed-trace sensitivity calculations, not predicted results or rigorous speed bounds**. Different summaries can change solver quality and root token use. Reduced compaction can also change batching and queueing, so actual runtime may move differently. The calculation is useful for prioritizing experiments, not for claiming an improvement or choosing live tasks from their scores.

Decision: keep the nonthinking-compaction ablation because it targets measurable waste, but do not make it the sole efficiency strategy. Continue the all-9B root and pseudocode-to-cheaper-coder comparisons. A cheap-helper-only ablation needs its own cost-share justification; reducing a rarely used helper cannot be assumed to remove the root solver's dominant cost. The frozen queue order is unchanged.

Reproduction: `scripts/audit_rlm_compaction_time_projection_20260908.py`. The adjacent JSON binds the completed comparison, native cost audit and all scored checkpoints by SHA-256 and records per-task calculations. Known public-panel exposure limitations carry over from the matched reference.
