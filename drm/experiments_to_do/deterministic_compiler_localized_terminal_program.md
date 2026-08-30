# Deterministic-Compiler Localized Terminal Program

**Registration date:** 2026-08-10  
**Authorization:** conditional branch authorized by the user's `go`  
**Eligibility:** deterministic compiler recovery passed 3/3 cores in immutable v2 rerun  
**Status:** registered before terminal cohort construction, scalar training, or validation scoring  

## Question

Does the exact support-program compiler improve a frozen ARC DRM by localizing
the already successful support-grounded color prior, relative to zero output,
the dense prior, and matched position/support-scrambled localized controls?

## Frozen cohorts

Task membership is exactly the whole-family split in
`deterministic_support_program_compiler_20260810_v2/manifest.json`:

- scalar training: 28 tasks from six structural families;
- evaluation: 16 tasks from three disjoint structural families.

All 44 tasks are disjoint from the 204 tasks locked by earlier studies. Cohort
selection used ARC training demonstrations only. Query solutions may be loaded
only after membership is frozen, to materialize training targets and evaluation
metrics. Use augmentation count four and seed 20260810. No prior validation or
sealed cohort may influence this stage.

## Frozen source and localized prior

Use the seed-42 A2 checkpoint at
`active_token_router_local_20260809_v2/pilot/seed42/active_token/step_250`.
Force every active-token opcode to `HALT` in every arm.

The frozen seed-matched role binder produces the same terminal color log prior
as `support_role_terminal_20260810_v2`. The exact compiler derives a binary
component mask solely from support-consensus signatures and the query input.
Multiplying the centered color log prior by this mask localizes the terminal
residual. Only one bounded scalar gain per nonzero arm is trainable:

\[
g = 4\tanh(\alpha), \qquad \alpha_0=0.
\]

The DRM, support encoder, role binder, compiler, factorized core, and all other
parameters remain frozen and are tensor-audited.

## Frozen arms

For seed-matched frozen cores/binders 52, 53, and 54 train these arms
independently from identical zero starts:

1. `zero`: unmodified all-`HALT` source, no trainable scalar;
2. `dense`: color-role prior at every source-known query cell;
3. `position_scrambled`: correct support-consensus component bits, then rotate
   the compiled grid mask by one row and one column within each true grid;
4. `support_scrambled`: cyclically rotate compiled selection bits across query
   components in raster order, preserving the per-example selected-component
   count; and
5. `candidate`: correct support-consensus mask at its compiled positions.

Scrambling is deterministic, performed after support-only compilation, and
must not inspect query outputs. The two scrambles preserve mask density at the
component or cell level as specified and receive their own scalar training.

## Frozen optimization and evaluation

For cores 52/53/54:

- training seeds: 10152, 10153, 10154;
- optimizer steps per nonzero arm: 100;
- global batch size: 8;
- optimizer and learning rate: inherited Adam-atan2 at 0.0003;
- EMA rate: 0.90;
- training data: only the 28 training-family tasks; and
- trainable substring: exactly `support_role_terminal_gain`.

A seed-52 mechanics smoke of at most five steps may verify data loading, exact
zero-start equivalence, finite scalar gradients, deterministic masks/scrambles,
and freeze audits. It cannot change cohorts, arms, seeds, hyperparameters, or
gates.

Evaluate every final EMA scalar on all 16 validation-family tasks with seed
10242. Save aggregate and per-example LM loss, cell accuracy, exact accuracy,
gain, prior RMS, mask density, selected-component density, and seen-transition
coverage. The zero arm must be bit-exact to a direct all-`HALT` evaluation.

## Complete per-seed gate

A seed passes only if all conditions hold:

1. candidate LM loss is no greater than zero, dense, position-scrambled, and
   support-scrambled LM loss;
2. candidate cell accuracy is no lower than zero, dense, position-scrambled,
   and support-scrambled cell accuracy;
3. candidate effective gain has absolute value > `1e-4` and <= 4.0;
4. candidate prior RMS > `1e-8`;
5. candidate mask density is > 0 and strictly less than dense mask density;
6. both scrambled controls have nonzero prior RMS and mask density;
7. zero versus direct-source LM-loss and cell-accuracy differences are each
   <= `1e-5`, with bit-exact per-example outputs;
8. every non-scalar tensor passes the exact freeze audit; and
9. all 16 validation tasks and three registered families are present in every
   arm with identical per-example keys.

The terminal program passes only if at least two of three seeds pass the full
conjunction. Per-task bootstraps and exact solves are descriptive and cannot
rescue a failed gate. Failure stops before causal forced-action tests,
reinforcement learning, full-model fine-tuning, or any sealed-cohort evaluation.
No arm, threshold, mask, split, seed, or hyperparameter may be revised after
validation outcomes are observed.

## Reproducibility

Before optimization, write an immutable manifest containing exact task/family
membership, dataset trees, source checkpoint, recovery manifest/summary, role
binder and synthetic checkpoints, all arm/seeds/hyperparameters, environment,
and hashes of every new/modified model/config/builder/runner/test/protocol file.
Output roots may be reused only when manifests match exactly.
