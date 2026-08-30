# Synthetic Typed-Operation Curriculum for Active Tokens

**Registration date:** 2026-08-10  
**Authorization:** received in the conversation before execution  
**Status:** completed; promotion gate failed (0/3 seeds), ARC transfer not run  
**Primary device:** RTX 4070 Laptop GPU  

## Motivation

The ARC experiments established that the active-token write path is live, but
neither the four-way policy nor a conservative site-local write gate produced a
robust advantage. The next distinct hypothesis is that the interface lacks
grounded operation semantics. This program supplies exact intermediate labels
on synthetic ARC-like grids before any further ARC policy optimization.

## Curriculum

Each example is a 4x4 grid with eight discrete values and one two-step program.
The active workspace has four tokens, width 256, rank 32, and the same parameter
shapes as the ARC DRM workspace. A deterministic, nontrainable codec represents
positions, values, operations, and comparison outcomes in latent space.

Programs are:

- `READ`: token 0 reads the source cell, then halts;
- `COMPARE`: token 0 reads the source, then compares with the target cell;
- `WRITE`: token 0 reads the source, then writes its value to the target; and
- `HALT`: both microsteps halt without a residual.

All other tokens halt. During training, known opcode indices are teacher-forced
through the straight-through action path, while opcode logits still receive
cross-entropy gradients. Pointers receive supervised negative log likelihood.
Fixed latent targets supervise read content, comparison outcome, the final
written grid, and the absence of non-write residuals. Evaluation disables
teacher forcing and executes the learned program end to end.

## Compositional split

The held-out partition is determined before training by

\[
(11o + 3s + 5t + 7v_s + 13v_t) \bmod 5 = 0,
\]

where \(o\) is operation, \(s\) source position, \(t\) target position, and
\(v_s,v_t\) are their values after balanced comparison construction. Training
uses the complement. The test therefore contains unseen combinations rather
than merely new random batches from the same composition set.

## Registered run

- seeds: 42, 43, 44;
- optimizer: AdamW, learning rate 0.001, weight decay 0.0001;
- optimizer steps: 1,500 per seed;
- batch size: 256;
- gradient clipping: 1.0;
- held-out evaluation examples: 4,096 per seed;
- model width/rank/tokens: 256/32/4; and
- grid/value cardinality: 16/8.

The ten-step seed-42 smoke was used only to verify execution, decreasing loss,
finite gradients, saved outputs, and a failing untrained gate. Its metrics do
not select a hyperparameter or enter the primary result.

## Per-seed promotion gate

A seed passes only if every condition holds on the held-out split:

1. two-step token-0 opcode-program accuracy >= 0.95;
2. active-site pointer accuracy >= 0.90;
3. decoded read-value accuracy >= 0.90;
4. comparison-outcome accuracy >= 0.90;
5. written target-value accuracy >= 0.85;
6. non-target collateral RMS <= 0.05;
7. halt-program residual RMS <= 0.01; and
8. write residual RMS is nonzero.

The program advances only if at least two of three seeds pass the complete
per-seed conjunction. Metrics cannot be pooled across different seeds to make a
failing seed pass.

## Conditional DRM transfer

If the synthetic gate passes, the only initially authorized transfer is direct
parameter transplantation into the identically shaped active-token workspace
of the seed-42 ARC checkpoint. No representation adapter or ARC fine-tuning may
be introduced before measuring direct transfer. Compare:

- the original A2 checkpoint;
- an all-`HALT` no-write intervention; and
- each synthetically pretrained workspace from a passing seed.

Use the existing 20-task cohort only as a transfer diagnostic, with per-task LM
loss and cell accuracy. Direct transfer is promising only if at least two
synthetic seeds avoid LM and cell-accuracy regression relative to no-write and
produce nonzero selective writes. Any learned adapter, synthetic-to-DRM
alignment phase, or disjoint ARC confirmation requires a new registration
because it introduces additional design choices.

If fewer than two synthetic seeds pass, stop before DRM transfer. If direct
transfer fails, do not tune on the same ARC cohort; the result falsifies naive
latent-basis transfer even if the standalone curriculum succeeds.

## Execution record

The frozen experiment ran locally on 2026-08-10. All three seeds completed
1,500 optimizer steps on the RTX 4070 Laptop GPU in 79.16 aggregate training
seconds. Held-out results were:

| Seed | Opcode | Pointer | Read | Compare | Write | Collateral RMS | Halt RMS | Write RMS | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | 1.0000 | 0.9992 | 0.3827 | 0.3174 | 0.9971 | 0.000216 | 0.000000 | 0.020498 | fail |
| 43 | 1.0000 | 0.9964 | 0.4998 | 0.2240 | 0.9856 | 0.000629 | 0.000000 | 0.019755 | fail |
| 44 | 1.0000 | 0.9959 | 0.4354 | 0.2797 | 0.9830 | 0.000925 | 0.000000 | 0.020502 | fail |

The learned policies generalized the opcode program, pointer, and selective
write almost perfectly, with negligible collateral changes and exact halting.
They did not generalize read-value content or comparison outcomes across the
held-out compositions. Because every seed failed both content gates, the
program-level requirement of two passing seeds failed and the preregistered
decision is **stop before DRM transfer**. No ARC checkpoint was modified and no
post-result hyperparameter search was performed.

## Reproducibility

The runner records a manifest containing all run arguments and SHA-256 hashes
of the trainer, workspace implementation, and this protocol. Existing reports
are reused only when the manifest matches. Every seed checkpoint contains the
workspace state, fixed codec bases, configuration, seed, and step count.
The immutable run is stored under
`results/active_token_synthetic_20260810_v1`; `manifest.json` records the
registered arguments and source hashes, while `summary.json` and `summary.md`
record the complete decision.
