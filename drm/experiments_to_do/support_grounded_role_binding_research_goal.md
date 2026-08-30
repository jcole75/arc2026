# Proposed ongoing research goal: support-grounded role binding

**Status:** completed on 2026-08-10; both registered gates passed 3/3 seeds  
**Execution trigger:** satisfied by the user's `Go`  
**Compute envelope:** local RTX 4070 Laptop GPU first; Colab replay second  

## Evidence motivating the goal

The factorized typed workspace passed every compositional synthetic gate in
3/3 frozen seeds, but its adapter-only ARC transfer passed the matched
candidate-versus-HALT gate in only 1/3 seeds. The failed seeds still produced
nonzero selective writes, and tensor audits excluded accidental generator or
synthetic-core updates. The next uncertainty is therefore not whether the
workspace can execute typed operations, but whether ARC demonstrations can
ground task-local colors, objects, positions, and operation roles into its
factorized interfaces.

## Goal

Determine whether explicit supervision derived only from ARC support
demonstrations can stably bind task-local grid roles to the frozen factorized
workspace before terminal denoising training. The experiment must use new
alignment and validation task families and must not tune on the original
smallest20 evaluation cohort.

## Research program

1. Freeze the completed factorized synthetic checkpoints, ARC generator, and
   original alignment/evaluation outcomes as locked baselines.
2. Build deterministic support-only labels for color identity, changed-cell
   masks, source/target correspondences, and equality relations wherever those
   labels are unambiguous from demonstration input/output pairs. Ambiguous
   examples must be excluded by registered rules, not manually adjudicated.
3. Add a task-local role binder that is equivariant to ARC color permutations
   and supervises the factorized value/position interfaces directly. Preserve
   the zero-start output adapter and freeze the generator during the initial
   mechanism screen.
4. Create a new task-family split, disjoint from both
   `arc1_easy_disjoint20_aug4` and `arc1_smallest20_aug4`, with separate
   alignment and validation cohorts. Register all task IDs, label coverage,
   hyperparameters, seeds, and gates before training.
5. Run a label-recovery screen first. Require stable held-out recovery of
   color roles, changed cells, correspondences, and equality across three
   seeds, including explicit color-permutation tests.
6. Only if at least two of three seeds pass label recovery, run a frozen-core
   terminal transfer comparison against matched all-`HALT` and zero-adapter
   controls on the new validation cohort. The original smallest20 cohort may
   be evaluated once only after this gate and may not influence selection.
7. Update the manuscript and publish manifests, checkpoints, task ledgers,
   tensor-freeze audits, and a Colab replay for either outcome.

## Falsification and stop rules

- If support-only labels do not cover enough unambiguous cases to populate all
  registered roles, stop before model training and report a dataset/ontology
  failure.
- If fewer than two of three seeds pass the complete held-out role-recovery
  conjunction, reject this grounding mechanism and stop before terminal ARC
  training.
- If role recovery passes but fewer than two of three terminal-transfer seeds
  improve both LM loss and cell accuracy over matched `HALT`, stop before
  reinforcement learning or full-model fine-tuning.
- No thresholds, task membership, labels, or adapters may be revised after
  validation outcomes are observed under this authorization.

## Completed outcome

The authorized program recovered support-derived roles on unseen structural
families in 3/3 seeds, then improved frozen-DRM terminal LM loss and cell
accuracy against bit-exact zero-binder/all-HALT controls in 3/3 seeds. No
reinforcement learning, full-model fine-tuning, original-smallest20 evaluation,
or outcome-dependent retuning was performed. Any downstream study requires a
new registered goal and a new `Go`.
