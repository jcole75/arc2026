# Deterministic Support-Program Compiler Recovery Program

**Registration date:** 2026-08-10  
**Authorization:** received through the user's new `go`  
**Status:** registered before compiler validation evaluation  
**Primary device:** local RTX 4070 Laptop GPU  

## Question

Can exact support-consensus selection, analytic spatial roles, and unambiguous
color correspondences be compiled without learned parameters into the frozen
factorized value/position interfaces on completely unused ARC task families?

## Locked exclusions and fresh cohort

Use only `data/arc-agi-1_training_challenges.json`. Exclude the union of all
80 prior small-cohort tasks, all 106 role-study tasks, and all 18 learned
spatial-study tasks. The exclusion count must be exactly 204, leaving 196
unused ARC training tasks.

Reuse the registered output-blind component ontology: color 0 background,
four-connected same-color components, task-local first-occurrence color roles,
and context signatures consisting of color role, coarse shape, and within-grid
size rank. Include a query component only when at least one matching context
component exists and all matches agree on whether any component cell changes.
The held-out output never determines inclusion. Require at least four included
components per task; unlike the learned study, do not require both classes
within each task. This yields 44 tasks and 3,073 component records.

Use the same structural family fields as the learned spatial study. A whole
family is validation only when

`int(SHA256(signature_text + "|support-compiler-v1-4"), 16) mod 4 == 1`.

The frozen split is:

- training side: 28 tasks, 2,629 components (35 selected, 2,594 unselected),
  six families: `0a938d79`, `0ca9ddb6`, `178fcbfb`, `22233c11`, `2281f1f4`,
  `228f6490`, `253bf280`, `29ec7d0e`, `484b58aa`, `56ff96f3`, `5c0a986e`,
  `63613498`, `73251a56`, `794b24be`, `913fb3ed`, `952a094c`, `95990924`,
  `97999447`, `9edfc990`, `a2fd1cf0`, `b27ca6d3`, `d22278a0`, `d4a91cb9`,
  `d89b689b`, `dc1df850`, `e9614598`, `f35d900a`, `fcc82909`;
- validation side: 16 tasks, 444 components (209 selected, 235 unselected),
  three disjoint families: `11852cab`, `1f876c06`, `22eb0ac0`, `40853293`,
  `72322fa7`, `91714a58`, `928ad970`, `9d9215db`, `a699fb00`, `af902bf9`,
  `d364b489`, `d43fd935`, `d9f24cd1`, `ded97339`, `e21d9049`, `f15e1fac`.

Preflight must reproduce all membership, counts, and zero task/family overlap
exactly before evaluation.

## Exact compiled operators

The compiler contains no learned selector, regressor, adapter, or scalar.

1. **Selection:** emit the unanimous support-consensus bit already present in
   the registered component feature.
2. **Position:** emit the analytic 4-by-4 normalized centroid role directly as
   a 16-way one-hot position program.
3. **Position bottleneck:** decode that one-hot role through the frozen
   64-dimensional position codec, then score it through both the frozen source
   and target pointer projections.
4. **Color correspondence:** for a support-selected component, emit a target
   role only when all aligned context cells of its source color have exactly
   one target color and both colors lie among the first eight task-local roles.
   Include every query-component cell without reading its output. Decode the
   predicted one-hot role through the frozen 64-dimensional value codec and
   frozen value classifier.

The fresh validation cohort provides 164 compiled color cells. The training
side provides 16; recovery evaluation is deterministic and does not fit them.

## Complete per-core gate

Evaluate frozen synthetic cores 52, 53, and 54. A core passes only if:

1. raw selection accuracy, balanced accuracy, F1, and size-weighted mask IoU
   are all exactly 1.0 on validation;
2. direct position, frozen source-position, and frozen target-position accuracy
   are all exactly 1.0;
3. direct and frozen-bottleneck color-correspondence accuracy are exactly 1.0
   over all 164 registered validation cells;
4. every nonempty validation family has exact selection, position, and
   applicable color accuracy;
5. a global ARC color permutation preserves record keys, features, labels,
   compiled selection, positions, and task-local color roles exactly;
6. the registered within-bounds synthetic translation changes only normalized
   centroid fields and the expected position role, with error <= `1e-7`;
7. the compiler exposes zero trainable parameters; and
8. every frozen synthetic-core tensor is bit-exact.

The recovery program passes only if at least two of three cores pass the full
conjunction. Failure stops before terminal dataset construction or scoring.

## Conditional localized-terminal branch

If recovery passes, write a separate immutable protocol before terminal dataset
construction, scalar training, or validation scoring. It must use only the 28
training-family tasks for scalar optimization and all 16 validation-family tasks
for selection, with the DRM, role binder, compiler, and synthetic cores frozen.
For each core compare:

1. zero output/all active opcodes `HALT`;
2. the dense support-grounded color-role prior;
3. the same localized prior with deterministic position scrambling;
4. the same localized prior with support-consensus bits scrambled; and
5. the correctly compiled localized candidate.

Every nonzero arm may train only one zero-start bounded scalar under identical
steps, batches, seeds, and data. A seed must improve both LM loss and cell
accuracy over all four controls, retain nonzero localized residuals, and pass
exact freeze/equivalence audits. At least two of three seeds must pass. Failure
stops before causal action testing. RL, full-model fine-tuning, and sealed
cohorts remain unauthorized.

## Reproducibility

Before recovery evaluation, write an immutable manifest containing all 204
exclusions, 44 task assignments, nine families, coverage, raw ARC and locked
manifest hashes, three synthetic checkpoints, environment, arguments, and exact
hashes of compiler/data/runner/tests/this protocol. Output roots may be reused
only when manifests match exactly.
