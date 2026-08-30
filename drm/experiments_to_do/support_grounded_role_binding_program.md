# Support-Grounded Role-Binding Program

**Registration date:** 2026-08-10  
**Authorization:** received through the user's `Go`  
**Status:** completed; role-recovery gate passed 3/3 seeds  
**Primary device:** RTX 4070 Laptop GPU  

## Question

Can statistics derived only from the other demonstrations of an ARC task bind
task-local colors and changed-cell roles into the frozen factorized value
bottleneck, with exact color-permutation equivariance and generalization to
unseen structural task families?

This stage tests role recovery, not complete ARC solving. Every target is a
held-out training demonstration, and its output is used only as a label. No
ARC test output or original smallest20 evaluation outcome enters selection,
training, or gating.

## Locked exclusions and source

The sole task source is `data/arc-agi-1_training_challenges.json`. All task IDs
appearing in the following prior cohorts are excluded before eligibility is
computed:

- `arc1_smallest20_aug4`;
- `arc1_smallest20b_aug4`;
- `arc1_smallest20c_aug4`; and
- `arc1_easy_disjoint20_aug4`.

The four cohorts contain 80 distinct task IDs. A remaining task is eligible
only when it has at least two training demonstrations, every demonstration has
equal input/output dimensions, no more than eight colors occur across its
training demonstrations, and the leave-one-demonstration-out labels below
provide at least 64 observed cells, 32 unambiguous change labels, and 16
unambiguous target-correspondence labels.

## Support-only ontology

For each task, hold out one training demonstration as the query and treat all
other training demonstrations as context. Aligned context cells form counts

\[
C_{s,t}=\#\{\text{context cells with input color }s
                         \text{ and output color }t\}.
\]

A query cell with source color (s) receives:

1. a changed-cell label only if all observed context transitions from (s)
   agree on changed versus unchanged; and
2. a target-correspondence label only if exactly one target color has nonzero
   (C_{s,t}).

Neither inclusion rule inspects the held-out output. The held-out output is
used afterward to score the registered prediction. Equality labels compare
pairs of scored target roles. Task-local colors are assigned to at most eight
factorized value codes in order of first raster occurrence through context
inputs, context outputs, and the query input. Because a color permutation does
not change occurrence positions, this code assignment and all relational
features are permutation equivariant.

## Frozen family split

Each task receives a structural family signature computed from all of its
training demonstrations:

- changed-cell density: `sparse` (<=0.10), `medium` (<=0.50), or `dense`;
- mean number of four-connected changed components: `onecomp` (<=1),
  `fewcomp` (<=4), or `manycomp`; and
- active-color count: `fewcolor` (<=3), `midcolor` (<=5), or `manycolor`.

Let `signature_text` join those three names with `|`. A family is validation
only when

`int(SHA256(signature_text + "|support-role-v1"), 16) mod 4 == 1`.

All other eligible families are training only. Thus an exact family signature
cannot occur in both partitions. The preflight must stop before training unless
there are at least 50 training tasks, 20 validation tasks, 10 total families,
four validation families, 10,000/3,000 train/validation change labels, and
10,000/3,000 train/validation correspondence labels.

## Binder and frozen workspace interface

The binder is color-slot shared: one scorer with tied weights evaluates every
candidate target role from transition count/probability, identity, input/output
frequency, source frequency/change rate, deterministic-transition status, and
active-role status. A second shared head predicts the changed-cell label from
context change rate plus color-independent query geometry. No raw ARC color ID
is an input feature.

Target-role probabilities pass through the frozen synthetic workspace's
64-dimensional `value_decoder` and back through its frozen
`cell_value_classifier`. Cross-entropy is applied after this round trip so a
successful model must ground labels in the existing categorical interface.
Only binder parameters are trainable; the synthetic core is tensor-audited
against its input checkpoint after training.

## Frozen run

- synthetic checkpoints: seeds 52, 53, and 54 from
  `factorized_typed_workspace_20260810_v1`;
- binder/training seeds: 7152, 7153, and 7154;
- optimizer: AdamW, learning rate 0.001, weight decay 0.0001;
- optimizer steps: 2,000;
- batch size: 2,048 cell records;
- direct-role CE weight: 0.5;
- frozen-bottleneck CE weight: 1.0;
- changed-cell BCE weight: 1.0; and
- gradient clipping: 1.0.

A seed-52 mechanics smoke of at most 20 steps may verify shapes, finite
gradients, exact core freezing, manifest creation, and exact raw-example color
permutation equivariance. It cannot change the split, features, gates, seeds,
or full-run hyperparameters.

## Complete per-seed gate

A seed passes only if all validation conditions hold:

1. changed-cell balanced accuracy >= 0.90;
2. changed-cell F1 >= 0.80;
3. direct target-role accuracy >= 0.95;
4. target-role accuracy after the frozen value bottleneck >= 0.95;
5. equality accuracy over registered target-role pairs >= 0.98;
6. exact color-permutation feature error <= `1e-7`;
7. permuted direct and bottleneck accuracies equal their unpermuted values;
8. every nonempty validation family has changed balanced accuracy >= 0.80 and
   bottleneck target-role accuracy >= 0.85; and
9. every frozen synthetic-core tensor is bit-exact after training.

The role-recovery program passes only if at least two of three seeds pass the
complete conjunction. Confusion matrices, unrestricted output-cell accuracy,
and deterministic count baselines are descriptive and cannot override a gate.
Balanced accuracy is the mean recall over change classes present in the scored
set. Equality uses, within each task/query group, every scored cell paired with
its cyclic successor and every noninitial cell paired with the first cell;
duplicate pairs are removed.

## Conditional terminal-transfer branch

If fewer than two seeds pass, stop before terminal training. If at least two
pass, write a separate immutable terminal-transfer registration before using
terminal outcomes. That stage must use the new training families for adapter
training and the new validation families for selection, compare each candidate
with matched all-`HALT` and zero-binder controls, retain a fully frozen DRM and
synthetic core initially, and require at least two seeds to improve both LM
loss and cell accuracy. The original smallest20 cohort remains sealed until
the new-family gate passes and may not affect selection or retuning.

Failure stops before reinforcement learning or full-model fine-tuning.

## Execution record

The frozen local-GPU run is
`results/support_role_binder_20260810_v1`. The deterministic preflight selected
69 training tasks from 14 families and 37 validation tasks from six disjoint
families, with zero overlap with the 80 prior task IDs. All registered coverage
thresholds passed.

| Seed | Change balanced | Change F1 | Direct role | Bottleneck role | Equality | Permutation error | Gate |
|---:|---:|---:|---:|---:|---:|---:|---|
| 52 | 0.998053 | 0.992593 | 0.990901 | 0.990901 | 0.997964 | 0 | PASS |
| 53 | 0.996335 | 0.990868 | 0.990617 | 0.992892 | 0.997528 | 0 | PASS |
| 54 | 0.996918 | 0.995413 | 0.993603 | 0.993603 | 0.998182 | 0 | PASS |

Every validation-family stratum passed, color-permutation features and
predictions were exact, and all frozen synthetic-core tensors were bit-exact.
The 3/3 result activated the separately registered terminal-transfer branch.

## Reproducibility

The authorized runner created an immutable manifest before optimization.
It records the exact task IDs/families, label counts, arguments, environment,
and SHA-256 hashes of the raw ARC source, all four exclusion manifests, three
synthetic checkpoints, runner, model, and this protocol. An existing output
root may be reused only when its manifest matches exactly.
