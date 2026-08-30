# Support-Grounded Terminal Transfer Program

**Registration date:** 2026-08-10  
**Authorization:** conditional branch authorized by the user's `Go`  
**Eligibility:** role-recovery gate passed 3/3 seeds before this registration  
**Status:** completed; terminal-transfer gate passed 3/3 seeds  

## Question

Does the frozen support-grounded binder provide a stable terminal prediction
benefit when its factorized role distribution is added to a frozen ARC DRM,
relative to the identical model with both active writes and the binder disabled?

## Frozen task cohorts

Task membership is exactly the family-wise split recorded in
`results/support_role_binder_20260810_v1/manifest.json`:

- adapter training: the 69 `train` tasks from 14 structural families;
- evaluation: the 37 `validation` tasks from six disjoint structural families.

Both cohorts exclude the 80 task IDs from the previous smallest20,
smallest20b, smallest20c, and easy-disjoint20 studies. Membership was computed
only from ARC training demonstrations. ARC query solutions are loaded only
after membership is frozen, to create training labels and evaluation metrics.
Datasets use augmentation count four and seed 20260810. The original
smallest20 cohort remains sealed throughout this program.

## Terminal role prior

The source model is the seed-42 A2 checkpoint at
`active_token_router_local_20260809_v2/pilot/seed42/active_token/step_250`.
Every active-token opcode is forced to `HALT` in all terminal arms.

For each example, task-local colors are ordered by first raster occurrence in
support inputs, support outputs, and the query input. The frozen binder scores
candidate role transitions from aligned support counts; probabilities pass
through its seed-matched frozen synthetic value decoder and classifier. The
frozen change head interpolates that role distribution with exact input-copy.
The centered log distribution is added to the DRM terminal color logits with
a single bounded scalar

\[
g = 4\tanh(\alpha).
\]

Only `support_role_terminal_gain` (the scalar \(\alpha\)) is trainable. It is
zero initialized, so attaching the entire module is bit-exact at step zero.
The DRM, support encoder, active-token controller, binder, and synthetic core
remain frozen and are tensor-audited.

## Frozen training run

For binder/synthetic seeds 52, 53, and 54:

- terminal-training seeds: 8152, 8153, 8154;
- optimizer steps: 100;
- global batch size: 8;
- optimizer and learning rate: inherited Adam-atan2 at 0.0003;
- EMA rate: 0.90 for the single-scalar short screen;
- training data: only the 69-family-training-task dataset; and
- trainable substring: exactly `support_role_terminal_gain`.

A five-step seed-52 smoke may verify dataset loading, strict checkpoint
upgrade, bit-exact zero start, finite scalar gradients, and frozen-tensor
audits. It cannot change the cohorts, representation, controls, seeds,
hyperparameters, or gates.

## Evaluation arms

Evaluate every final EMA checkpoint on the complete 37-task validation-family
cohort with seed 8242:

1. `candidate`: learned bounded role-prior gain, all active opcodes forced HALT;
2. `zero_binder`: the same checkpoint and module with gain forced to exactly
   zero, all active opcodes forced HALT; and
3. `all_halt_source`: the unmodified source checkpoint with all active opcodes
   forced HALT.

The zero-binder and all-HALT-source arms must agree to numerical evaluation
tolerance; any material discrepancy is a failed equivalence audit. Save
aggregate and per-example LM loss, cell accuracy, puzzle identifiers, learned
gain, role-prior RMS, and seen-transition coverage.

## Complete per-seed gate

A seed transfers successfully only if all conditions hold:

1. candidate LM loss is no greater than `zero_binder`;
2. candidate cell accuracy is no lower than `zero_binder`;
3. candidate LM loss is no greater than `all_halt_source`;
4. candidate cell accuracy is no lower than `all_halt_source`;
5. absolute learned effective gain is greater than `1e-4` and no greater than
   4.0;
6. terminal prior RMS is greater than `1e-8`;
7. zero-binder versus source LM-loss difference is <= `1e-5` and cell-accuracy
   difference is <= `1e-5`; and
8. every non-scalar DRM, binder, and synthetic-core tensor passes the exact
   freeze audit.

The terminal program passes only if at least two of three seeds pass the
complete conjunction. Per-task confidence intervals and exact solves are
descriptive and cannot rescue a failed smooth-metric condition. Failure stops
before reinforcement learning, full-model fine-tuning, original-smallest20
evaluation, or any outcome-dependent retuning.

## Execution record

The valid local-GPU run is
`results/support_role_terminal_20260810_v2`. All three seed-matched binders
were trained for 100 scalar-only steps on the 69 registered training tasks and
evaluated on all 37 tasks (190 augmented views) from the six unseen validation
families.

| Seed | Candidate LM | Zero LM | LM delta | Candidate cell | Zero cell | Cell delta | Effective gain | Prior RMS | Gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 52 | 3.102808 | 3.193220 | -0.090412 | 0.354750 | 0.346619 | +0.008132 | 0.074025 | 0.116941 | PASS |
| 53 | 3.109786 | 3.193220 | -0.083434 | 0.354080 | 0.346619 | +0.007462 | 0.073410 | 0.116357 | PASS |
| 54 | 3.107641 | 3.193220 | -0.085579 | 0.354837 | 0.346619 | +0.008219 | 0.073805 | 0.116546 | PASS |

Every freeze audit passed. The zero-binder and all-HALT-source arms were
bit-exact both in aggregate and per example. Descriptive task bootstraps gave
an across-seed mean LM-loss delta of -0.085434 (95% CI -0.102462 to
-0.068124) and cell-accuracy delta of +0.007822 (95% CI +0.004882 to
+0.010736); 67.6% of validation tasks improved jointly on both metrics.

An earlier `support_role_terminal_20260810_v1` attempt completed training but
encountered a mechanics-only evaluation failure on the final padded minibatch.
The padding path was repaired and regression-tested before any candidate
validation score was produced. The entire program was then rerun under the
new immutable manifest and result root above; v1 is superseded and is not part
of the reported result.

## Reproducibility

Before optimization, the runner wrote an immutable manifest containing
the exact task IDs and family signatures, dataset trees, all arguments, source
checkpoint, three binder checkpoints, three synthetic checkpoints, and hashes
of every new model/config/runner/protocol file. Output roots may be reused only
when the manifest matches exactly.
