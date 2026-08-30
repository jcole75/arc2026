# Applicability-First Support-Compiler Program

**Registration date:** 2026-08-10  
**Authorization:** user replied `Go` to the applicability-first goal  
**Status:** registered before fresh-task eligibility, partition counts, query-mask coverage, gradient audits, target loading, optimization, or validation scoring  

## Question

Can an abstaining support-only component compiler obtain nontrivial coverage on
actual fresh ARC query inputs while preserving exact color/D4 equivariance and
support consistency, and, only if so, can its localized terminal role prior
beat zero, dense, and matched sparse scrambles in frozen DRMs?

## Locked evidence and exclusions

Lock the complete outcomes, source hashes, and all 248 task IDs used by the
prior small-cohort, role, learned-spatial, and deterministic-compiler studies.
In particular, lock the exact 3/3 recovery result and 0/3 terminal result under
`deterministic_support_program_compiler_20260810_v2` and
`deterministic_compiler_terminal_20260810_v1`. The observed 44-task compiler
cohort may not select signatures, thresholds, families, or hyperparameters.

Use only the remaining never-before-used ARC-AGI-1 training tasks. Before any
eligibility computation, assign each structural family to exactly one of four
partitions with SHA-256 salt `applicability-compiler-v1-1`, modulo four:

0. compiler development;
1. support-only coverage confirmation;
2. scalar training; and
3. terminal validation.

Families use the previously frozen change-density, component-count,
shape-diversity, and size-variation signature. Admit tasks with at least three
training demonstrations, rectangular equal-shape demonstration pairs, at
least two non-background components overall, and at least one test query input.
Task inclusion and partitioning may use demonstrations and query inputs but no
test/query solution.

Every nonempty partition must contain at least two families and six tasks. The
scalar-training and terminal-validation partitions must be task- and family-
disjoint from development and coverage confirmation. Failure stops the study.

## Frozen signature lattice

For every query component, compute support component attributes in a
color-permutation- and D4-invariant frame:

- task-local color role by first occurrence;
- shape orbit: `point`, `line` (horizontal or vertical), `rectangle`, `other`;
- within-grid size rank: `only`, `minimum`, `maximum`, `tie`.

Evaluate the following finite keys from least to most specific, using this
exact deterministic tie order:

1. global;
2. color role;
3. shape orbit;
4. size rank;
5. color role + shape orbit;
6. color role + size rank;
7. shape orbit + size rank; and
8. color role + shape orbit + size rank.

A key is admissible only when matching support components occur in at least
two distinct support demonstrations and unanimously agree on whether any cell
in the component changes. Select the first admissible key. If none is
admissible, abstain. Positive rules select the full query component; negative
rules explicitly supply an unselected stratum. The compiler has no learned
selector, position regressor, target-dependent threshold, or raw color-ID
feature.

The compiler-development partition may score leave-one-demonstration-out
predictions because those outputs are part of the supplied demonstrations.
It may not alter the registered lattice. Test-query outputs remain unopened.

## Complete support-only applicability gate

Before loading the ARC training-solutions file or starting any optimization,
the following complete conjunction must pass:

1. all 248 locked task IDs are excluded and all four partitions meet their
   registered task/family minima with zero task/family overlap;
2. development leave-one-demonstration-out predictions have component balanced
   accuracy >= 0.80, selected-component F1 >= 0.75, and size-weighted cell-mask
   IoU >= 0.65, with both classes present;
3. coverage-confirmation leave-one-demonstration-out predictions meet the same
   three floors overall and component balanced accuracy >= 0.65 in every
   family containing both classes;
4. actual query-input positive coverage is present in at least 20% of canonical
   tasks and at least two families in both coverage-confirmation and
   scalar-training partitions;
5. in each of those two partitions, selected query components >= 20,
   explicitly unselected query components >= 20, and selected-cell density is
   >= 0.5% and <= 60% of non-padding query color cells;
6. color permutations fixing background zero and all eight D4 transforms
   preserve component decisions and transform cell masks exactly on every
   coverage-confirmation and scalar-training query;
7. a second clean compilation produces byte-identical task keys, rule levels,
   decisions, and masks;
8. the materialized scalar-training demonstration rows have positive masks in
   at least 10% of rows, at least 20 selected components, and at least two
   families; and
9. for cores 52, 53, and 54, the absolute analytic zero-gain cross-entropy
   derivative of the frozen role prior on selected scalar-training
   demonstration cells is > `1e-8`, finite, and nonzero in the same registered
   direction within each core's deterministic replay.

The derivative audit uses demonstration outputs already present in the ARC
challenge file and the frozen support-role prior. It may not use test/query
solutions or take an optimizer step. Failure of any condition stops before
target materialization or terminal training.

## Conditional terminal program

Only after the complete applicability gate passes may the query solutions for
the scalar-training and untouched terminal-validation tasks be loaded. Before
optimization, write a second immutable terminal manifest and reuse the prior
frozen source, cores, binder checkpoints, forced-`HALT` execution, and arm
definitions:

1. `zero`: direct all-`HALT` source and forced-zero candidate;
2. `dense`: role prior at every source-known query cell;
3. `position_scrambled`: compiled mask rolled one row and column;
4. `support_scrambled`: compiled component decisions cyclically rotated; and
5. `candidate`: correct applicability-first compiled mask.

For cores 52/53/54 use training seeds 11152/11153/11154, evaluation seed
11242, four augmentations with seed 20260810, batch size 8, Adam-atan2 learning
rate 0.0003, EMA 0.90, and 100 steps per nonzero arm. Train exactly the one
zero-initialized bounded `support_role_terminal_gain`; freeze and tensor-audit
everything else.

A seed passes only if candidate LM loss is no greater and cell accuracy no
lower than all four controls; candidate gain magnitude is > `1e-4` and <= 4;
candidate and both sparse scrambles have nonzero prior RMS and masks; candidate
mask density is below dense; zero is bit-exact to the direct source; every
tensor audit passes; and all registered validation tasks/families and
per-example keys are present. At least two of three seeds must pass.

Failure stops before causal actions, reinforcement learning, full-model
fine-tuning, sealed ARC evaluation, or any revision on the observed cohort.

## Reproducibility

Before each gate, write an immutable manifest containing exclusions, exact
tasks/families, raw-data hash, signature lattice, thresholds, transformations,
seeds, environment, checkpoints, dataset trees, and hashes of all new or
modified source/config/test/protocol files. Preserve support-only ledgers even
if the first gate fails. Publish all outcomes, exact source snapshots, tests,
paper updates, and a portable Colab replay.
