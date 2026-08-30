# Factorized Typed-Workspace Program

**Registration date:** 2026-08-10  
**Authorization:** received by the user's `Go` before execution  
**Status:** completed; synthetic gate passed 3/3 seeds and activated the conditional ARC stage  
**Primary device:** RTX 4070 Laptop GPU  

## Hypothesis

The coupled active-token workspace learned held-out opcodes, pointers, and
writes but failed value identity and equality. The proposed mechanism is
representational interference: position, control, and value were superposed in
one unrestricted latent delta. A workspace with disjoint control, position,
and value channels plus a shared categorical value bottleneck should preserve
value identity across unseen position/value relation families.

## Factorized architecture

The total width remains 256 with four tokens and pointer rank 32. Cell and task
representations are partitioned into 128 control, 64 position, and 64 value
channels. The value classifier can observe only the value slice. Token value
memory is an eight-way categorical bottleneck shared by `READ`, `COMPARE`, and
`WRITE`:

- `READ` replaces token value memory with the pointed cell's value logits;
- `COMPARE` computes equality from the dot product of the two categorical
  distributions, not from an unrestricted comparison MLP;
- `WRITE` decodes stored categorical memory only into the value slice of the
  pointed cell; and
- `HALT` emits exactly zero residual.

Opcode control and position pointer projections cannot observe the cell value
slice. Position and value supervision are therefore structurally separated,
not merely encouraged by an auxiliary loss. Known opcodes are teacher-forced
during training while their logits receive cross-entropy gradients. Evaluation
uses the learned opcode program end to end.

## Fresh family-wise split

Examples use 4x4 grids and eight values. The split is deterministic and does
not reuse the modular holdout observed in the previous experiment. Let source
and target positions have row/column coordinates modulo four.

An example belongs to the held-out split when any operation-specific family
condition holds:

1. `READ`: the source is a corner (`0`, `3`, `12`, or `15`);
2. `COMPARE` or `WRITE`: the modulo-four target-minus-source displacement is
   `(1,1)`, `(2,3)`, or `(3,2)`, or the source and target values are unequal
   with the same parity; or
3. `HALT`: `(source + target) mod 4 == 0` (a nuisance-family check for exact
   halting).

Training uses the exact complement. All primitive positions, values, opcodes,
equality labels, and displacement components remain present in training, but
the listed relation families are absent as complete families. Held-out
evaluation reports both pooled metrics and separate read-corner,
displacement-family, same-parity-unequal, and halt-nuisance strata.

## Frozen run

- seeds: 52, 53, 54;
- optimizer: AdamW, learning rate 0.001, weight decay 0.0001;
- optimizer steps: 1,500 per seed;
- batch size: 256;
- gradient clipping: 1.0;
- in-family diagnostic examples: 4,096 per seed;
- held-out examples: 8,192 per seed;
- grid/value cardinality: 16/8; and
- model width/control/position/value/rank/tokens: 256/128/64/64/32/4.

A short seed-52 smoke may verify shapes, finite gradients, decreasing loss,
checkpoint/report creation, and learned-policy evaluation. Smoke results cannot
change the split, gates, seeds, optimizer, or full-run hyperparameters.

## Per-seed gate

A seed passes only if every pooled held-out condition holds:

1. two-step token-0 opcode-program accuracy >= 0.98;
2. active-site pointer accuracy >= 0.95;
3. cell value-bottleneck accuracy >= 0.98;
4. decoded read-value accuracy >= 0.98;
5. comparison accuracy >= 0.98;
6. written target-value accuracy >= 0.95;
7. non-target collateral RMS <= 0.02;
8. halt residual RMS <= 0.0001;
9. write residual RMS is nonzero; and
10. every nonempty named held-out stratum has read, compare, or write accuracy
    at least 0.90 for the metric applicable to that stratum.

The program advances only if at least two of three seeds pass the complete
conjunction. Confusion matrices and bottleneck class counts are descriptive and
cannot override a failed gate.

## Conditional ARC alignment and transfer

If fewer than two seeds pass, stop before ARC work. If at least two pass, first
write a separate immutable alignment manifest before using ARC outcomes. The
alignment set must come only from ARC-AGI-1 training tasks outside the original
20-task active-token diagnostic cohort; the original cohort remains evaluation
only. The initial alignment experiment must freeze the synthetically trained
workspace and train only explicit adapters between DRM cell latents and the
factorized control/position/value interfaces.

The conditional comparison must include the original A2 checkpoint, all-HALT,
and the aligned factorized candidate. Promotion requires at least two passing
synthetic seeds to avoid regression in both LM loss and cell accuracy relative
to all-HALT on a disjoint ARC evaluation cohort while producing nonzero
selective writes. Failure stops before reinforcement learning or adapter tuning
on the evaluation cohort.

## Execution record

The frozen local-GPU run was completed at
`results/factorized_typed_workspace_20260810_v1`. Every seed passed every
pooled gate and every named held-out stratum:

| Seed | Opcode | Pointer | Cell value | Read | Compare | Write | Collateral RMS | Halt RMS | Gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 52 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000092 | 0 | PASS |
| 53 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000093 | 0 | PASS |
| 54 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000093 | 0 | PASS |

The write residual RMS values were 0.031096, 0.030912, and 0.031202,
respectively, excluding a trivial no-write solution. The 3/3 result exceeded
the preregistered 2/3 threshold, so the disjoint ARC alignment protocol was
registered and executed without changing this split or its thresholds.

## Reproducibility

The runner required `--authorized`, saved per-seed checkpoints and reports, and
created a manifest containing all arguments plus SHA-256 hashes of the runner,
factorized workspace, locked coupled-latent summary, and this protocol. An
existing output root is reused only when the manifest matches exactly.
