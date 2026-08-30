# Support-Grounded Spatial-Recovery Program

**Registration date:** 2026-08-10  
**Authorization:** received through the user's new `Go`  
**Status:** completed; spatial-recovery gate failed 0/3 seeds  
**Primary device:** RTX 4070 Laptop GPU  

## Question

Can support demonstrations identify task-local changed components and bind
their write locations through the frozen factorized position interface, with
color-permutation equivariance and generalization to unseen structural task
families?

This first stage tests support-derived spatial recovery, not complete ARC
solving. Every scored target is one held-out ARC training demonstration. Its
output is used only to assign the scored label after record inclusion has been
decided from the other demonstrations.

## Locked exclusions and task source

The sole task source is `data/arc-agi-1_training_challenges.json`. Before
eligibility is computed, exclude the union of:

- the 80 task IDs locked by the prior smallest20, smallest20b, smallest20c,
  and easy-disjoint20 cohorts; and
- all 106 tasks admitted to `support_role_binder_20260810_v1`.

This locks 186 distinct task IDs and leaves 214 unused ARC training tasks.
Eligible tasks must have at least two training demonstrations and equal input
and output dimensions in every demonstration.

## Support-only component ontology

Treat color 0 as background and extract four-connected, same-color components.
For each task, hold out one training demonstration as the query. Assign
task-local color roles by first raster occurrence through context inputs,
context outputs, and then the query input; this order is unchanged by a global
ARC color permutation.

Each context component has a signature consisting of:

1. task-local color role;
2. shape class (`point`, horizontal line, vertical line, filled rectangle, or
   other); and
3. size rank within that grid (`only`, strict minimum, strict maximum, or
   tie).

A context component is selected when any of its input cells changes in the
context output. Include a query component if and only if at least one context
component has the same signature and all matching context components agree on
selected versus unselected. This inclusion rule never reads the held-out
output. After inclusion, score whether any query-component cell changes in the
held-out output. Partially changed query components remain in the score; they
are not removed after the output is inspected.

Map each included component centroid to one of 16 normalized 4-by-4 spatial
roles. The source and terminal write-site roles are identical in this aligned,
equal-shape ontology. These labels bind *where* a color operation applies; a
later transfer stage must still establish whether the localized color update
is useful.

An eligible task must contribute at least six included components, at least
one selected component, and at least one unselected component. This yields 18
tasks and 1,645 component records.

## Frozen whole-family split

Each eligible task receives a signature with four fields:

- selected-component density: `rare` (<=0.25), `mixed` (<=0.75), or `broad`;
- mean component count: `fewcomp` (<=4) or `manycomp`;
- observed shape diversity: `lowshape` (<=2 classes) or `highshape`; and
- component sizes: `uniform` or `varied`.

Let `signature_text` join the fields with `|`. A complete family is validation
only when

`int(SHA256(signature_text + "|support-spatial-v1-2"), 16) mod 3 == 1`.

All other families are training only. The frozen membership is:

- training (12 tasks, 1,466 records, 239 selected): `0e206a2e`, `31aa019c`,
  `3631a71a`, `363442ee`, `54d9e175`, `6c434453`, `ae3edfdc`, `b8825c91`,
  `d687bc17`, `dc433765`, `e26a3af2`, `ecdecbb3`;
- validation (six tasks, 179 records, 126 selected): `1caeab9d`, `1f642eb9`,
  `5168d44c`, `6d0160f0`, `a1570a43`, `a48eeaf7`.

Training contains six families and validation contains three disjoint
families. Preflight must reproduce these IDs, counts, and zero task/family
overlap exactly or stop before optimization.

## Binder and frozen position interface

The binder receives 21 color-ID-free component features: support selection
rate/count; task-local color-role index; normalized size, bounding box, fill,
centroid, border, component count, and relative size; five shape indicators;
and four size-rank indicators. A shared selector predicts whether the component
is selected. A second head predicts its 16-way normalized position role.

Position probabilities are decoded with the frozen synthetic checkpoint's
64-dimensional position codec and reclassified through its frozen source and
target pointer projections. Losses after both frozen projections require the
binder to use the existing factorized position interface. Only selector and
position-head parameters are trainable. Every synthetic-core tensor is audited
bit-exact after training.

## Frozen run

- synthetic checkpoints: seeds 52, 53, and 54 from
  `factorized_typed_workspace_20260810_v1`;
- spatial/training seeds: 9162, 9163, and 9164;
- optimizer: AdamW, learning rate 0.001, weight decay 0.0001;
- optimizer steps: 1,000;
- component batch size: 512;
- selector BCE weight: 1.0 with training-split positive weighting;
- direct-position CE weight: 0.5;
- frozen source-position CE weight: 1.0;
- frozen target-position CE weight: 1.0; and
- gradient clipping: 1.0.

A seed-52 smoke of at most 20 steps may verify shapes, finite gradients,
manifest creation, exact freezing, raw-example color permutation, and the
synthetic within-bounds translation audit. It cannot change data, features,
seeds, hyperparameters, or gates.

## Complete per-seed gate

A seed passes only if every validation condition holds:

1. component selection balanced accuracy >= 0.90;
2. component selection F1 >= 0.90;
3. component-size-weighted cell-mask intersection-over-union >= 0.85;
4. direct 16-way source-position accuracy >= 0.97;
5. source-position accuracy after the frozen bottleneck >= 0.95;
6. target-position accuracy after the frozen bottleneck >= 0.95;
7. exact color-permutation feature error <= `1e-7`, with identical labels,
   record keys, direct predictions, and bottleneck predictions;
8. the registered synthetic translation audit error <= `1e-7`;
9. every nonempty validation family has selection balanced accuracy >= 0.80,
   cell-mask IoU >= 0.75, and source/target bottleneck accuracy >= 0.90; and
10. every frozen synthetic-core tensor is bit-exact after training.

The spatial-recovery program passes only if at least two of three seeds pass
the complete conjunction. Support-consensus predictions are descriptive and
cannot rescue a failed learned-model gate.

## Conditional selective-operation branch

If fewer than two seeds pass, stop before ARC transfer. If at least two pass,
write a separate immutable registration before constructing terminal datasets,
training any scalar/adapter, or reading terminal validation outcomes. That
registration must use the 12 training-family tasks for optimization and the six
validation-family tasks for selection, retain a frozen DRM and synthetic cores,
and compare:

1. zero spatial output with all active opcodes `HALT`;
2. the dense terminal color-role prior without spatial selection;
3. the spatial prior with component positions deterministically scrambled; and
4. the candidate support-grounded selective terminal write.

Each arm receives only its registered zero-start scalar parameters. A seed must
improve both LM loss and cell accuracy over every matched control, retain a
nonzero selective-operation rate and localized residual, and pass exact freeze
audits. At least two of three seeds must pass. Failure stops before causal
forced-action tests. Reinforcement learning, full-model fine-tuning, and any
sealed-cohort evaluation remain outside this authorization.

## Reproducibility

Before optimization, the runner must write an immutable manifest containing
the exact 186 exclusions, all 18 eligible task records and family assignments,
coverage, arguments, environment, three synthetic checkpoints, locked role
manifest, and hashes of the raw ARC file, runner, model, data code, tests, and
this protocol. An existing output root may be reused only when the manifest
matches exactly.

## Execution record

The immutable local-GPU run is
`results/support_spatial_binder_20260810_v1`. Preflight reproduced all 186
exclusions, 18 eligible tasks, exact task/family membership, and registered
coverage before optimization.

| Seed | Selection balanced | Selection F1 | Cell IoU | Direct position | Source bottleneck | Target bottleneck | Gate |
|---:|---:|---:|---:|---:|---:|---:|---|
| 52 | 0.886792 | 0.954545 | 0.589242 | 0.877095 | 0.832402 | 0.821229 | fail |
| 53 | 0.877358 | 0.950943 | 0.587805 | 0.888268 | 0.871508 | 0.871508 | fail |
| 54 | 0.867925 | 0.947368 | 0.586375 | 0.865922 | 0.849162 | 0.837989 | fail |

Color-permutation, translation, and exact frozen-core audits passed in every
seed. The learned selector produced no false-negative components, but 12--14
false positives contributed 168--170 wrongly selected cells. One 109-record
broad-component task dominated the weighted IoU failure. The support-consensus
rule itself was a perfect descriptive validation baseline; the trained shared
selector did not preserve it across the family shift. Position errors were
also distributed across all six held-out tasks rather than confined to that
selector failure.

Because no seed passed the complete conjunction, the registered program
stopped before terminal-dataset construction, selective-operation training,
forced-action testing, reinforcement learning, full-model fine-tuning, or any
sealed-cohort evaluation. No threshold, feature, split, or hyperparameter was
changed after validation.
