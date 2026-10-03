# ARC2 harness-adaptation RL r10 plan

This phase starts only after the active full120 inference replication reaches a
terminal state. The already prepared LOO-priority inference bundle remains
preserved but is no longer the automatic successor.

The prior two-update pilot used the pinned LEGO-RL environment but a custom
sequential ARC controller. It discarded valid groups whenever no sibling
solved the hidden training-task query. That made four valid recent groups with
substantially different training-verifier outcomes provide no update.

The new hypothesis is that the policy can learn the actual OpenCode harness if
query generalization remains the dominant reward while host-only training
verification supplies dense contrast:

- `2.00 * query exact fraction`
- `0.75 * all visible training pairs exact`
- `0.50 * exact training-pair fraction`
- `0.25 * minimum per-pair pixel accuracy`
- `0.25 * mean per-pair pixel accuracy`
- `0.05 * non-stub source written`
- `-0.10 * generated tokens / 32768`

Query and verifier labels stay host-side. The model sees the same task and
training feedback exposed by the current winning harness, never the query
answer. Missing or malformed verifier receipts fail closed. Query exactness
alone outweighs a training-perfect but query-wrong trajectory.

Run one realistic four-sibling, one-update smoke. Only a verified adapter
change with a passing backend importance-correction audit starts the fresh
12-update campaign from the frozen base. Broken siblings are filtered, but an
update requires at least two valid trajectories and at least 0.02 reward
contrast. Preserve every group, token capture, verifier result, update, and
optimizer state.

Do not automatically promote the final checkpoint. Compare checkpoints 4, 8,
and 12 against the frozen base on task-disjoint development tasks using the
same current harness. Promotion requires higher exact top-2 score and higher
correct outputs per startup-to-cleanup hour. A later deployment check must
also establish that the LoRA works with the competition NVFP4 server.

## Retrospective signal check

A read-only replay of the reward calculation on all six groups from the failed
update-2 continuation found usable dense-reward spreads in **6/6** groups,
between 0.0547 and 0.4687. The old query-only gate updated on **0/6**. This
shows that the new reward directly repairs the observed signal-starvation
failure. It does not establish that optimizing the denser reward improves
task-disjoint query accuracy; the smoke and checkpoint comparisons remain
mandatory.
