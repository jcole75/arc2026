# Refinement Memory Atoms for DRM

Status: implemented and locally screened on 2026-08-08. The mechanism is
technically sound and checkpoint compatible, but the current recurrent update
does **not** pass the causal refinement gate. Do not promote it to a large ARC
run without first grounding the updater and training the compact code to replace
repeated support-prefix access.

## What was built

RMA-DRM adds three distinct timescales to the existing recurrent model:

1. A slow learned dictionary of 32 rank-8 residual atoms.
2. A 32-value task code initialized from the support encoder.
3. The existing decoded-output and scratchpad working states.

The top four atoms selected by the task code are decoded into a low-rank
residual only on grid-token THINK calls. The memory never writes directly to
the output path. M0 keeps the support-compiled code static. M1 applies one
bounded, gated consolidation update after each of the three macrocycles using
changes in scratchpad/output state, the prefix summary, clocks, and current
code.

The read gate is exactly zero at initialization, so adding RMA tensors to an
existing dense checkpoint preserves logits bit-for-bit. New optional modules
are initialized under an isolated RNG fork so enabling RMA does not shift the
dense model's initialization stream.

The code is stored in `RecurrentState`, detached at the same boundary as the
existing recurrent states, and retained across outer denoising steps. The last
no-grad warm-up update is deferred into the gradient window so the shared
updater can learn without changing DRM's truncated-gradient contract.

Implementation map:

- `models/refinement_memory_atoms.py`: atom dictionary, sparse read, code
  initializer, gated updater, and diagnostics.
- `models/recursive_reasoning/rm.py`: state persistence, THINK-only reads,
  macrocycle consolidation, update-freeze and c0-only causal ablations.
- `models/losses.py`: batch-weighted code, gate, residual, update, entropy, and
  per-atom load diagnostics.
- `pretrain.py`: strict legacy-checkpoint upgrade for a wholly absent RMA
  family.
- `finetune_checkpoint.py`: repeatable selective-parameter stages and complete
  EMA snapshots containing immutable frozen parameters.
- `scripts/build_rma_composition_dataset.py`: deterministic ID, held-out-pair,
  and seen-pair/longer-triple cohorts with shortcut-equivalent rules removed.
- `scripts/run_rma_composition_screen.py`: resumable training/evaluation,
  timings, causal ablations, paired task bootstrap, and promotion reporting.

## Experiment contract

The four primary arms start from the same trained w256-C4 support checkpoint
and see the same episode order.

| Arm | Mechanism | Role |
| --- | --- | --- |
| B0 | Existing C4 support-conditioned DRM | Anchor |
| B1 | C5 without memory | Conservative recurrence/overcompute control |
| M0 | Static atom code | Functional compilation control |
| M1 | Macrocycle-refined atom code | Proposed memory mechanism |

M0 and M1 receive 100 selective optimizer steps over the RMA parameters and
the final support projection, followed by the same fresh 500-step full-weight
budget used for all arms. This is a bounded single-seed mechanics screen, not
the proposal's 3-seed, 20k-episode promotion run.

Three dataset variants were intentionally retained:

1. The first sparse generator produced deceptively high cell accuracy from
   all-background predictions. It was rejected as invalid for mechanism
   selection.
2. A balanced nine-color stress variant enforced 30%+ output foreground. B0
   still failed to learn foreground execution after 500 and 2,000 steps; it is
   useful as a later capacity stress test, not as the first mechanism screen.
3. The selected binary calibration uses structured 35-65% foreground masks
   and a separate color-cycle primitive. B0 achieves nontrivial foreground
   transfer, making paired mechanism comparisons interpretable.

The binary dataset contains 2,048 train episodes and 256 tasks in each of ID,
held-out-pair, and held-out-triple cohorts. Both orders of an unordered pair
remain in the same split. Any pair equivalent to identity or a single primitive
on representative grids is excluded; triples equivalent to a shorter admitted
rule are also excluded.

## Local GPU results

Hardware: NVIDIA GeForce RTX 4070 Laptop GPU (8 GiB). Peak allocated memory was
below 0.34 GiB for every training arm.

### Primary binary screen

All exact accuracies were zero at this small budget, so exact promotion gates
remain failed. The continuous metrics below are diagnostic and were paired by
task.

| Arm | Joint CUDA median | Parameters | Eval cell acc. | Target-grid acc. | Foreground color acc. | Predicted foreground | Shape acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 60.72 ms | 2,023,010 | 0.7091 | 0.6307 | 0.5034 | 0.3807 | 1.0000 |
| B1 | 60.29 ms | 2,023,010 | 0.6749 | 0.5860 | 0.6715 | 0.5747 | 0.9870 |
| M0 | 88.76 ms | 2,306,371 | 0.7026 | 0.6223 | 0.5719 | 0.4474 | 1.0000 |
| M1 | 122.30 ms | 2,306,371 | 0.7132 | 0.6360 | 0.6099 | 0.4683 | 1.0000 |

M1 versus M0 shows a repeatable checkpoint-level benefit:

| Cohort | Target-grid delta | P(delta > 0) | Foreground delta | P(delta > 0) |
| --- | ---: | ---: | ---: | ---: |
| All 768 tasks | +0.0137 | 1.0000 | +0.0380 | 1.0000 |
| ID | +0.0057 | 0.9244 | +0.0271 | 0.9999 |
| Held-out pair | +0.0258 | 1.0000 | +0.0567 | 1.0000 |
| Held-out triple | +0.0095 | 0.9901 | +0.0302 | 1.0000 |

Relative to B0, M1 gains +0.1065 foreground accuracy overall and +0.1159 on
held-out pairs, but only +0.0053 target-grid accuracy overall. B1 predicts much
more foreground and therefore beats M1 on foreground recall/color accuracy,
while M1 beats B1 by +0.0501 target-grid accuracy because its background versus
foreground balance is better. No exact task separates them yet.

### Causal ablations

The same M1 checkpoint was evaluated without retraining.

| Evaluation | Target-grid acc. | Foreground color acc. | Interpretation |
| --- | ---: | ---: | --- |
| M1 | 0.6360 | 0.6099 | Full checkpoint |
| Freeze code updates | 0.6357 | 0.6094 | Nearly identical |
| Suppress support prefix after c0 | 0.4547 | 0.1617 | Catastrophic loss |

Freezing recurrent code updates changes target-grid accuracy by only +0.00037
for full M1 (95% paired bootstrap interval -0.00036 to +0.00110) and foreground
accuracy by +0.00047 (-0.00054 to +0.00148). Thus the M1-over-M0 checkpoint
gain cannot currently be attributed to causal online refinement. The updater
may alter optimization or compile a better c0 during training, but its inference
updates are functionally negligible.

Suppressing the recurrent support prefix and updater task-vector reread after
constructing c0 loses 0.1814 target-grid accuracy and 0.4482 foreground
accuracy. The compact code therefore does not replace the support carrier.

M1's final sampled diagnostics were healthy enough to rule out a dead module:
read gate 0.00879, residual RMS 0.00443, code-delta RMS 0.02142, update gate
0.2007, effective active atoms 3.61 of top-4, and top weight 0.420. The failure
is causal utility, not zero activation. RMA adds 283,361 total model parameters;
the selective stage trains 316,385 parameters when the last support projection
is included.

## Decision

Do not promote the current M1 updater. The screen supports the weaker claim
that support-conditioned functional atoms can improve a checkpoint, especially
on held-out compositions. It does not support the stronger claim that repeated
macrocycle consolidation is acting as useful memory.

The strict proposal gates all remain failed because exact accuracy is zero:

- M1 does not beat M0 by two exact points on OOD composition.
- Paired exact P(delta > 0) is not at least 0.95.
- M1 does not establish an exact advantage over B1.
- c0-only execution does not preserve 80% of the gain over B0.

## Next experiments, in order

1. **Train the carrier bottleneck explicitly.** During the selective stage,
   randomly suppress recurrent support-prefix access after c0 with a schedule
   increasing from 0% to 80%. Add an auxiliary support-denoising objective that
   must be solved through the atom code. The required gate is c0-only retaining
   at least 80% of M1's gain over B0.
2. **Ground consolidation.** Implement M2 as one differentiable support-loss
   step in code space per macrocycle, or train M1 to predict the M2 delta. The
   required causal gate is full M1/M2 beating its own frozen-update ablation by
   at least one foreground point with P(delta > 0) >= 0.95 before any large run.
3. **Reduce read overhead.** The current gathered `einsum` implementation makes
   M1 roughly 2x B0 at this small width. Benchmark a fused batched low-rank read
   or a dense weighted factorization, preserving identical top-k semantics.
4. **Only after gates 1-3 pass**, run 20,000 binary/multicolor train episodes,
   2,000 evaluation tasks per cohort, three fixed seeds, 2,000 selective steps,
   and 20,000-30,000 joint steps. Report exact accuracy as the promotion metric.
5. Keep the nine-color balanced variant as the capacity stress test. Do not
   tune the mechanism against the rejected sparse variant.

A code-swap/rule-transfer test should follow only after c0-only execution is
viable. Before that point it will merely restate the already observed carrier
failure.

## Reproduction

From `drm/DenoisingRecursionModels`:

```powershell
$env:PYTHONPATH='.'
..\..\.venv\Scripts\python.exe scripts\run_rma_composition_screen.py
..\..\.venv\Scripts\python.exe -m pytest -q `
  tests\test_refinement_memory_atoms.py `
  tests\test_rma_composition_dataset.py `
  tests\test_finetune_checkpoint.py
```

Primary artifacts:

- `results/rma_composition_binary_pilot_seed42/summary.json`
- `results/rma_composition_balanced_pilot_seed42/summary.json`
- `results/rma_composition_balanced_screen2k_seed42/summary.json`
- `results/rma_composition_pilot_seed42/summary.json` (rejected sparse sanity
  check)
- `checkpoints/rma_composition_binary_pilot_seed42/`

## Carrier forcing and grounded memory repair (2026-08-08)

This continuation directly tested the failure identified above. The original
prefix-suppression evaluation was not a strict c0-only ablation because it did
not also freeze the updater. All results in this section use the corrected
control: construct c0, freeze code updates, and hide the recurrent support
prefix. These results supersede that earlier ablation for causal claims.

### Added mechanisms and controls

The carrier-trained arms use a deterministic support-prefix dropout curriculum
after c0 compilation, reaching probability 0.8, plus a code-only decoder that
reconstructs a normalized vector of support inputs, support labels, and query
input. Query labels have no path to this auxiliary target. Evaluation includes
cross-example code rolls, strict c0-only execution, and exact-resume markers so
changed interventions cannot silently reuse stale artifacts.

Two grounded updates were screened:

- **M2 support probe:** descend a learned support-label reconstruction energy
  with respect to the code. This is inference-safe and uses no query labels.
- **Carrier energy:** descend the already trained code-to-task reconstruction
  energy. Each normalized proposal is accepted only if its energy decreases.
  This update can be applied to the static M0 checkpoint without retraining.

The carrier screen used the same 2,048 training episodes and 256 tasks per
evaluation cohort, seed 42, 500 selective memory steps, and 2,000 joint steps.

| Arm | CUDA median | Eval cell | Target-grid | Foreground | Exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 51.01 ms | 0.7131 | 0.6360 | 0.6001 | 0.0000 |
| M0 carrier | 75.97 ms | 0.7144 | 0.6377 | 0.6218 | 0.0000 |
| M1 learned updater | 80.61 ms | 0.7072 | 0.6285 | 0.5598 | 0.0000 |
| M2 support-gradient | 111.23 ms | 0.7138 | 0.6369 | 0.5941 | 0.0000 |

M0's strict c0-only execution has target-grid accuracy 0.6238 and foreground
accuracy 0.6262. It retains 100.3% of M0's mean OOD foreground gain over B0.
Rolling c0 across tasks lowers these metrics to 0.5137 and 0.3951. The correct
code beats the rolled code by 0.1100 target-grid and 0.2311 foreground points
overall, with paired bootstrap probability 1.0 in every cohort. Carrier
forcing therefore produced a compact, causally used state.

The amortized updates still fail. M1 differs from its frozen-update control by
-0.00028 target-grid and -0.00015 foreground accuracy. M2 lowers its support
energy on 78.3% of sampled proposals, but changes target-grid and foreground
accuracy by only +0.00011 and +0.00016 versus frozen updates. After a code
roll, M2 recovers only 0.5% of the available foreground gap. A locally valid
support-probe energy is not aligned with query behavior.

### Error-correction result

Carrier-energy descent was evaluated with the M0 checkpoint. A step scale of
0.2 was the first scale that crossed the sparse atom-routing boundaries and
changed the model's behavior; 0.05 and 0.10 lowered reconstruction energy but
were functionally neutral. With eight matched inference steps:

| Memory condition | Carrier loss | Target-grid | Foreground |
| --- | ---: | ---: | ---: |
| Correct frozen c0 | 0.00079 | 0.61528 | 0.62038 |
| Rolled frozen c0 | 0.86515 | 0.50841 | 0.39306 |
| Rolled c0 + grounded repair | 0.02948 | 0.61655 | 0.61308 |

Repair improves the rolled control by 0.10814 target-grid and 0.22002
foreground points overall. The foreground improvements are 0.18626 on held-out
pairs and 0.28055 on held-out triples; all paired bootstrap probabilities are
1.0. It recovers 98.0% of the available mean OOD foreground gap. Correct c0 is
unchanged by the same energy update because no proposal is accepted. This is
the first positive evidence that the system performs error correction on a
functional memory state, rather than merely reconstructing its representation.

An incomplete-evidence control compiled c0 from only one of three supports,
then exposed all supports only to carrier-energy refinement. Reconstruction
loss improved from 0.03713 to 0.00917, but the one-support predictions were
already indistinguishable from the full-support control. Refinement changed
target-grid accuracy by +0.00032 and foreground accuracy by +0.00078 overall,
with a negative held-out-pair delta. The current generated rules make a single
support too informative, so this is representation repair but not a valid
functional memory-completion result.

### Counterfactual rule transfer

The strongest causal test rolls task A's code into task B, hides B's support
prefix, and changes the target to the exact result of applying rule A to B's
query input. Evaluation batches are sequential and size 16, matching the
within-batch code roll. Of 768 tasks, 758 have a counterfactual target distinct
from their original target.

| Code scored against rule-A-on-B target | Target-grid | Foreground |
| --- | ---: | ---: |
| Correct B code | 0.50579 | 0.39078 |
| Rolled A code | 0.61960 | 0.62591 |
| Rolled A code after repair toward B | 0.51311 | 0.39240 |

Relative to the correct B code, the rolled A code gains 0.11381 target-grid
and 0.23513 foreground accuracy on the counterfactual target. On the 248
discriminative held-out-pair tasks the gains are 0.10309 and 0.20878; on the
254 discriminative held-out-triple tasks they are 0.13104 and 0.28467. Every
paired bootstrap probability is 1.0.

The direction reverses after grounded repair: on the original B targets,
repair gains 0.10814 target-grid and 0.22002 foreground accuracy over the
rolled code, while on the rule-A counterfactual targets it loses 0.10649 and
0.23350. Thus the compact code does not merely correlate with a task or act as
a generic gain control. It causally selects which learned transformation the
model applies, and the grounded update can switch that functional state back
to the support-consistent rule.

### Updated decision

The static carrier code and carrier-energy update pass the bounded mechanism
screen. The learned M1 updater and support-probe M2 do not. This supports two
narrow claims:

1. A 32-scalar support-compiled code can act as functional procedural memory
   after the original support carrier is removed.
2. An inference-time energy update can repair a severely corrupted code and
   restore its procedure, including on held-out rule compositions.

It does **not** yet show higher exact task accuracy, useful memory updates on
ordinary uncorrupted tasks, or multi-seed robustness. Every exact accuracy is
still zero, so this is mechanism evidence rather than an ARC promotion result.

### Recommended next experiment

Train the update trajectory for recovery rather than hoping a representation
loss transfers automatically:

1. Corrupt c0 during training with code rolls, Gaussian perturbations, atom
   swaps, and ambiguous partial-support initialization.
2. Run one to eight carrier-energy teacher steps, then optimize held-out query
   loss after the update. Distill the accepted teacher delta into the cheap M1
   updater only after the teacher improves post-update query loss.
3. Replace the current redundant rule episodes with complementary-evidence
   tasks in which each individual support is consistent with several rules but
   the full set identifies one rule. This makes memory completion measurable.
4. Preserve correct-c0 identity as a hard safety gate and report transition
   behavior at sparse top-k routing boundaries.
5. Repeat the counterfactual transfer and repair screen at three seeds before
   increasing model width or claiming a general memory result.

Continuation artifacts:

- `results/rma_composition_binary_carrier2k_seed42/summary.json`
- `checkpoints/rma_composition_binary_carrier2k_seed42/`
- `configs/arch/drm_support_w256_c4_rma_static_carrier.yaml`
- `configs/arch/drm_support_w256_c4_rma_recurrent_carrier.yaml`
- `configs/arch/drm_support_w256_c4_rma_grounded_carrier.yaml`

## ARC-AGI-1 shortest-20 exact-match continuation (2026-08-08)

The next screen used the established query-solution-blind 20 shortest ARC-1
training tasks rather than the synthetic composition set. Adaptation used the
four generated views plus the original (100 examples); exact evaluation used
the historical 32 generated views plus original (660 examples, 33 candidates
per task), seed 4242, batch 64, and 16 diffusion steps.

### Protocol correction

The first attempted ARC run is invalid as a checkpoint comparison. The
archived width-256 source was trained with eight attention heads, while the
generic `drm_support_w256_c4` config specifies four. QKV tensor shapes are
identical, so loading succeeded while silently changing head partitioning and
attention scaling. The mis-instantiated source fell from historical cell
accuracy 0.534930 and 3/20 pass@32 to 0.469634 and 0/20.

The runner now treats eight heads as a checked invariant and blocks adaptation
until the source reproduces both its cell accuracy and exact candidate ranks.
The corrected preflight reproduced bit-for-bit:

- cell accuracy 0.5349298119544983;
- task `9565186b` at rank 2;
- task `c8f0f002` at rank 3;
- task `e9afcf9a` at rank 14.

The invalid four-head artifacts remain under
`results/rma_arc1_smallest20_seed42/` only as an audit trail and must not be
used for mechanism claims.

### Corrected matched continuation

B0 received 1,000 full-weight optimizer steps. M0-joint received 200
memory/support-projection-only steps followed by 800 full-weight steps, so
both arms received 1,000 updates. M0-joint used 50% support-prefix dropout
after a 100-step ramp rather than the failed 80%-dropout selective-only
curriculum.

| Evaluation | Cell | LM loss | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source | 0.53493 | 2.50418 | 0.00 | 0.05 | 0.10 | 0.10 | 0.15 | 0.15 |
| B0, 1,000 joint steps | 0.53618 | 2.54321 | 0.05 | 0.05 | 0.10 | 0.10 | 0.10 | 0.15 |
| M0-joint, full execution | 0.52137 | 2.51992 | 0.00 | 0.10 | 0.15 | 0.15 | 0.15 | 0.15 |
| M0-joint, strict c0-only | 0.49228 | 2.67949 | 0.05 | 0.05 | 0.05 | 0.10 | 0.10 | 0.15 |

B0 solves `c8f0f002` (rank 3), `e9afcf9a` (rank 1), and
`6e02f1e3` (rank 18). Full M0-joint solves the source set:
`9565186b` (rank 2), `c8f0f002` (rank 3), and `e9afcf9a` (rank 2).
Thus M0 improves pass@2 and pass@4 by one task over B0, but pass@32 ties and
each arm has one unique solve. With only one discordant low-K win, paired
bootstrap probability is about 0.64, far below the promotion threshold.

Strict c0-only execution initially looked stronger: it retained the same
three-task pass@32 set at ranks 6, 1, and 31 after freezing updates and hiding
the recurrent support prefix. Its carrier reconstruction is healthy (c0
cosine 0.99945, loss 0.00110), and the atom read is active (gate 0.0574,
residual RMS 0.0461). Effective top-4 utilization is 2.00 atoms with mean top
weight 0.792. This establishes compression and exact retention, but not by
itself causal task-memory use.

Training cost was close but not equal in wall time: B0 used 249.1 seconds at a
245.0 ms median CUDA step; M0-joint used 288.0 seconds total, with 270.8 ms
selective and 282.5 ms joint medians. M0 has 2,343,619 parameters versus
2,023,010 for B0 (+320,609), peaks at 2.16 GiB, and remains practical on the
8 GiB RTX 4070.

### Task-level code and zero-read interventions

The ordinary AIRV32 layout stores 33 views of each task contiguously. A
one-row in-batch code roll therefore substitutes another view of the same
task almost everywhere and is not a valid cross-task control. The new
interleaved builder preserves all examples and identifiers but orders rows
view-major. It verifies that every batch-local roll at batch 64 crosses task
boundaries. Correct, shuffled, and zero-read conditions then share the same
examples, order, masks, and checkpoint.

| Interleaved strict-c0 condition | Cell | LM loss | pass@8 | pass@16 | pass@32 | Exact tasks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Correct c0 | 0.49163 | 2.67592 | 0.10 | 0.10 | 0.10 | `9565186b`, `c8f0f002` |
| Cross-task shuffled c0 | 0.48973 | 2.68061 | 0.10 | 0.10 | 0.10 | same two tasks |
| Atom read disabled | 0.48789 | 2.70003 | 0.05 | 0.05 | 0.05 | `c8f0f002` only |

Shuffling raises the code-to-task carrier loss from 0.00110 to 0.53860, so the
intervention genuinely supplies a wrong task code. It also changes model
behavior substantially: correct and shuffled runs have mean candidate-set
Jaccard 0.324, share only 14.75 candidate hashes per task on average, preserve
the top-ranked hash on 75% of tasks, and have no identical task candidate set.
However, their exact task sets and all pass@K values are identical. Correct
task-specific addressing is therefore causal to the candidate distribution
but is not aligned with better ARC exact outcomes in this screen.

Disabling the entire read removes `9565186b` and costs 0.05 pass@32. Correct
c0 versus no-read has paired bootstrap P(delta > 0)=0.635 because this is one
discordant task out of 20. The atom path has useful causal effect for one
exact solution, but the shuffled-code result says that effect currently comes
from a generic learned residual rather than the correct task memory. This is
best described as **task-sensitive but not task-aligned functional memory**.

### Updated decision and next gate

Do not promote M0, run M1, or increase width from this ARC result. The positive
result is exact retention and one exact dependency on the atom read. The
negative, more decisive result is that a wrong cross-task code is just as good
as the correct code at every exact cutoff.

The next bounded experiment should train the read interface against the
failure actually observed:

1. Pair each query/noise realization with its correct c0 and a cross-task c0.
2. Optimize correct-code query loss plus a bounded hinge
   `max(0, margin + L_correct - L_wrong)`, while excluding the wrong-code copy
   from the ordinary positive LM objective. Use a duplicated-stream control
   with identical compute but no margin.
3. Keep the carrier reconstruction term only on correct codes; otherwise it
   directly fights the intervention.
4. Freeze the backbone for the first screen and train only the initializer,
   atom bank, read gate, and final support projection for 300-500 steps.
5. Promote only if correct c0 beats shuffled c0 on paired query loss and adds
   at least one pass@32 task without losing another. The interleaved shuffle
   and zero-read controls remain mandatory. A parameter-matched constant-code
   residual is the B1 control for generic adapter compute.

This objective can manufacture code dependence on the 20 training tasks, so
any positive result remains a mechanism screen. It must subsequently transfer
to withheld ARC-1 training tasks or held-out synthetic compositions before it
supports a general memory claim.

### ARC continuation artifacts

- `results/rma_arc1_smallest20_heads8_seed42/summary.json`
- `checkpoints/rma_arc1_smallest20_heads8_seed42/`
- `results/rma_arc1_smallest20_heads8_interleaved_code_seed42/summary.json`
- `data/arc1_smallest20_aug32_interleaved/interleave_manifest.json`
- `scripts/run_rma_arc1_short_screen.py`
- `scripts/build_arc1_interleaved_eval.py`
- `configs/arch/drm_support_w256_c4_rma_static_carrier_gentle.yaml`

Reproduction from `drm/DenoisingRecursionModels`:

```powershell
$env:PYTHONPATH='.'
..\..\.venv\Scripts\python.exe scripts\run_rma_arc1_short_screen.py
..\..\.venv\Scripts\python.exe scripts\build_arc1_interleaved_eval.py
..\..\.venv\Scripts\python.exe scripts\run_rma_arc1_short_screen.py `
  --only m0_joint `
  --eval-data data\arc1_smallest20_aug32_interleaved `
  --adapt-root checkpoints\rma_arc1_smallest20_heads8_seed42 `
  --result-root results\rma_arc1_smallest20_heads8_interleaved_code_seed42 `
  --allow-source-drift
```

## ARC-1 paired code-alignment screen (2026-08-09)

The next experiment directly trained against the correct-versus-shuffled-code
failure above. Both arms started from the same corrected eight-head M0-joint
checkpoint, used the same interleaved ARC-1 shortest-20 data and seed, and ran
400 optimizer steps. The backbone was frozen; only the atom memory and final
support projection were trainable (353,633 parameters). Each arm executed a
correct-code stream and a cross-task wrong-code stream with matched noise and
dropout. The compute control assigned zero weight to the paired hinge, while
the aligned arm optimized
`max(0, 0.05 + L_correct - L_wrong)` with weight 1.0. Ordinary LM and carrier
losses were applied only to the correct stream.

The duplicate-stream implementation snapshots and restores CPU and CUDA RNG
state, so the wrong-code pass sees the same stochastic realization and leaves
the following optimizer step at the same RNG endpoint. A one-step GPU smoke
test confirmed identical correct-stream LM loss between arms. Peak allocation
was 3.316 GiB in both full runs.

### Training result

| Arm | Seconds | Median CUDA step | Final wrong-minus-correct LM | Active hinge | Effective atoms | Top weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compute control | 218.1 | 527.6 ms | 0.02093 | 0.750 | 2.285 | 0.520 |
| Paired alignment | 216.6 | 532.8 ms | 0.02988 | 0.875 | 1.240 | 0.939 |

The objective increased the paired gap on the final training batch, but did so
while making the sparse router substantially more concentrated.

### Strict c0 interleaved evaluation

| Arm and intervention | Cell | LM loss | pass@32 | Exact tasks |
| --- | ---: | ---: | ---: | --- |
| Control, correct c0 | 0.49390 | 2.65515 | 0.10 | `9565186b`, `c8f0f002` |
| Control, shuffled c0 | 0.48829 | 2.68682 | 0.10 | same two tasks |
| Control, no atom read | 0.48789 | 2.70003 | 0.05 | `c8f0f002` |
| Control, constant zero code | 0.49161 | 2.68420 | 0.05 | `c8f0f002` |
| Aligned, correct c0 | 0.49685 | 2.65162 | 0.10 | `9565186b`, `c8f0f002` |
| Aligned, shuffled c0 | 0.49048 | 2.67417 | 0.10 | same two tasks |
| Aligned, no atom read | 0.48789 | 2.70003 | 0.05 | `c8f0f002` |
| Aligned, constant zero code | 0.48900 | 2.69773 | 0.05 | `c8f0f002` |

Correct code has lower mean LM loss than shuffled code in both arms, but the
held evaluation gap is smaller after alignment: 0.02256 versus 0.03167 in the
control. More importantly, correct and shuffled code solve exactly the same
tasks at every pass@K. The aligned arm adds no exact task over its
compute-matched control. Its correct-versus-shuffled candidate-set Jaccard is
0.259, essentially identical to the control's 0.260, so the training objective
did not even increase the already substantial behavioral sensitivity.

No-read evaluation is bit-identical between the two arms. This is a useful
control result: it verifies that the frozen backbone was preserved and that
all differences require the trained memory path. Correct variable code adds
`9565186b` over both no-read and constant-code controls, but shuffled variable
code adds the same task. The useful contribution is therefore still a generic
code-conditioned residual, not correctly addressed task memory.

### Code geometry and decision

The first interleaved view of all 20 tasks was encoded separately at the M0
source, control, and aligned checkpoints. All three use only three top-1 atoms.
The control and aligned checkpoints choose the same top-1 atom for every task:
atom 23 for 12 tasks, atom 27 for four, and atom 7 for four. Their corresponding
codes have mean cosine 0.957. Alignment reduces mean selection effective atoms
from 1.803 to 1.287 and raises mean top weight from 0.798 to 0.921. Centered code
effective rank remains approximately one (1.214 control, 1.170 aligned).

The promotion gate fails. Do not increase the margin, train longer on these 20
tasks, or proceed to the transfer claim with this objective. It can enlarge a
within-batch contrastive statistic by sharpening a nearly one-dimensional,
three-route code without learning more useful addressing.

The next bounded mechanism experiment should instead make generalization and
non-collapse part of the gate:

1. Freeze the atom value/read bank initially and train a normalized support
   router, preventing the objective from turning one generic residual up.
2. Add an entropy floor and batch load-balancing term, with a compute-matched
   control. Report route utilization and centered code rank throughout.
3. Form positives from different augmentations of the same support-defined
   transformation and negatives from other transformations. Do not use query
   targets to define task identity.
4. Split transformations before training. Tune on a meta-train subset and
   require a correct-versus-shuffled loss advantage on held-out ARC-1 tasks or,
   preferably first, held-out synthetic rule compositions where the functional
   counterfactual target is known.
5. Only unfreeze atom values after the held-out router gate passes. ARC
   promotion still requires at least one net new pass@32 task under correct
   code and no gain under shuffled or constant code.

This changes the research question from whether a 20-task hinge can memorize a
code distinction to whether support evidence selects reusable operations that
remain useful on unseen transformations.

Alignment-screen artifacts:

- `results/rma_arc1_alignment_seed42/summary.json`
- `results/rma_arc1_alignment_seed42/code_geometry.json`
- `checkpoints/rma_arc1_alignment_seed42/`
- `scripts/run_rma_arc1_alignment_screen.py`
- `scripts/analyze_rma_arc1_code_geometry.py`
- `configs/arch/drm_support_w256_c4_rma_static_carrier_alignment.yaml`

Reproduction from `drm/DenoisingRecursionModels`:

```powershell
$env:PYTHONPATH='.'
..\..\.venv\Scripts\python.exe scripts\run_rma_arc1_alignment_screen.py
..\..\.venv\Scripts\python.exe scripts\analyze_rma_arc1_code_geometry.py
```

## Held-out ARC-1 anti-collapse router screen (2026-08-09)

The next gate replaced the unsuccessful same-task query-loss hinge with a
support-only, cross-view router objective. The shortest-20 ARC-1 tasks were
split before continuation using SHA-256 task-id rank stratified by the existing
query-solution-blind rule-class metadata. Twelve tasks formed meta-train and
eight formed router holdout:
`d631b094`, `a85d4709`, `9565186b`, `74dd1130`, `0d3d703e`, `3c9b0459`,
`8be77c9e`, and `c8f0f002`.

"Held out" is deliberately narrow here. These eight tasks were excluded from
the new router continuation, but the M0 source checkpoint had already been
adapted on all 20 tasks. The experiment therefore tests whether a shared
router update learned on 12 tasks transfers without task-specific continuation;
it does not test a model that has never encountered the eight tasks.

For every training row the existing loader generated two independently
translated, independently subsampled support views while preserving the task's
D4/color frame. Both were passed through the support encoder and 32-logit
memory-code initializer. The auxiliary combined:

- VICReg view invariance, batch variance, and covariance terms on normalized
  code geometry;
- a `log(3)` entropy floor on the actual sparse top-4 read weights;
- dense-softmax batch load balancing, which gives unused atoms a gradient even
  before they enter top-4.

Both arms computed the complete auxiliary path. Its outer weight was zero in
the compute control and 0.02 after a 25-step warmup in the regularized arm.
Only `support_encoder.project.2` and
`refinement_memory_atoms.code_initializer` were trainable: 41,248 parameters.
The runner audited every state tensor after training. All atom down/up values,
carrier decoders, updater, read gate, backbone, and earlier support-encoder
layers remained bit-identical to the source in both arms.

### Matched training result

| Arm | Seconds | Median CUDA step | Peak GiB | Effective top-4 atoms | Top weight | Dense load effective atoms | Carrier cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compute control | 112.9 | 273.5 ms | 1.668 | 2.015 | 0.781 | 7.65 | 0.9988 |
| Regularized router | 113.1 | 274.1 ms | 1.668 | 3.526 | 0.447 | 22.15 | 0.9572 |

The objective solves the immediate selection-collapse problem on meta-train,
but partially trades away the source carrier geometry. The final carrier loss
rises from about 0.0022 in the control to 0.0854 in the regularized arm. The
fixed atom bank therefore receives a much broader but less source-like code.

### Eight-task strict-c0 evaluation

All arms used 264 view-major AIRV32 rows. Every batch-local code roll was
verified to cross tasks. The cohort-only batching changes the deterministic
noise assignment relative to the earlier 20-task run, so exact ranks should be
compared only within this screen.

| Branch and intervention | Cell | LM loss | pass@1 | pass@8 | pass@32 | Exact tasks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Source, correct | 0.45808 | 2.92074 | 0.125 | 0.250 | 0.250 | `9565186b` r5, `c8f0f002` r1 |
| Source, shuffled | 0.45904 | 2.93663 | 0.125 | 0.250 | 0.250 | same, ranks 6 and 1 |
| Control, correct | 0.45814 | 2.93100 | 0.125 | 0.250 | 0.250 | same, ranks 5 and 1 |
| Control, shuffled | 0.45636 | 2.93342 | 0.125 | 0.250 | 0.250 | same, ranks 6 and 1 |
| Router, correct | 0.45374 | 2.91161 | 0.125 | 0.250 | 0.250 | same, ranks 7 and 1 |
| Router, shuffled | 0.45761 | 2.94530 | 0.125 | 0.250 | 0.250 | same, ranks 6 and 1 |
| Any branch, no read | 0.45536 | 2.94197 | 0.125 | 0.250 | 0.250 | same, ranks 6 and 1 |
| Any branch, constant code | 0.45985 | 2.92988 | 0.125 | 0.250 | 0.250 | same, ranks 7 and 1 |

No-read and constant-code results are exactly identical across source, control,
and regularized checkpoints. This is a strong intervention audit: all changed
behavior comes from the two trained router layers acting through the frozen
memory read.

The compute control nearly erases source alignment: shuffled-minus-correct LM
gap falls from 0.01589 to 0.00243. The regularized router raises it to 0.03369.
Correct router code beats the shared no-read condition by 0.03036 LM, while
shuffled router code is worse than no-read by 0.00333. Thus the transferred
code is useful when correctly addressed and slightly harmful when assigned to
another task. This is qualitatively different from the earlier generic
residual result.

Exact and cell metrics do not confirm the improvement. Correct and shuffled
codes solve the same two tasks at every pass@K, and correct-code cell accuracy
is lower than shuffled. The positive result is specifically calibrated query
loss, not an ARC exact win.

### Per-task paired loss and geometry

A second replay saved the 264 per-view losses and identifiers for source,
control, and router correct/shuffled pairs. Padding rows were excluded, and
uncertainty was bootstrapped over the eight tasks rather than treating 33
correlated views per task as independent.

| Branch | Correct LM | Shuffled LM | Gap | Tasks with positive gap | Task-bootstrap P(gap > 0) | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Source | 2.92074 | 2.93663 | 0.01589 | 5/8 | 0.860 | [-0.0088, 0.0476] |
| Compute control | 2.93100 | 2.93342 | 0.00243 | 2/8 | 0.575 | [-0.0122, 0.0222] |
| Regularized router | 2.91161 | 2.94530 | 0.03369 | 6/8 | 0.987 | [0.0034, 0.0643] |

The router improves the correct-versus-shuffled task gap over control on 7/8
tasks. The exception is `9565186b`, whose gap changes by -0.1021. The largest
positive lifts are `74dd1130` (+0.1219) and `3c9b0459` (+0.0960). This is broad
enough to reject a single-task averaging explanation, but still only one
split, checkpoint source, and training seed.

Held-out code geometry shows that the objective changes mixture softness more
than discrete routing:

| Checkpoint | Centered effective rank | Mean code cosine | Effective top-4 atoms | Top weight | Unique top-1 atoms | Top-1 loads |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Source | 1.039 | 0.706 | 1.648 | 0.879 | 2 | atom 23: 7, atom 27: 1 |
| Compute control | 1.037 | 0.710 | 1.600 | 0.888 | 2 | same |
| Regularized router | 1.046 | 0.671 | 3.446 | 0.500 | 2 | same |

The top-1 atom and top-4 signature counts do not expand, and centered code rank
remains near one. The loss improvement is therefore mediated by more balanced
weights inside essentially the same low-dimensional atom mixtures, not by
discovering a richer set of discrete reusable operations. Correct-versus-
shuffled candidate-set Jaccard is 0.345, versus 0.388 in the control, so the
router changes candidates somewhat more without changing the exact set.

### Decision and next experiment

This is a **partial held-out mechanism pass**:

- pass: frozen-value cross-view regularization transfers a correct-over-wrong
  LM advantage to router-held-out ARC-1 tasks;
- pass: selection entropy and batch load no longer collapse;
- fail: no exact, pass@K, or cell improvement;
- fail: centered code rank and unique top-1 routes remain collapsed;
- caution: carrier fidelity degrades and `9565186b` moves in the wrong
  direction.

Do not unfreeze atom values yet. The next bounded work should be:

1. Repeat the same frozen-value control/router comparison with a second
   query-blind split and training seed. The held-out task-bootstrap interval
   must remain positive.
2. Add a VICReg-only ablation and an entropy/load-only ablation to identify
   whether cross-view invariance or mixture balancing produces the transfer.
3. Add an explicit source-code or carrier anchor so diversity cannot lower
   carrier cosine below a preset floor, then test whether the held-out gap is
   retained.
4. Promote to a small value-unfreeze stage only if two splits preserve the
   paired loss result and at least one produces a net correct-code pass@32 gain
   not shared by shuffled, no-read, or constant code.

Router-screen artifacts:

- `results/rma_arc1_router_seed42/summary.json`
- `results/rma_arc1_router_seed42/code_geometry.json`
- `results/rma_arc1_router_seed42/paired_loss_analysis.json`
- `checkpoints/rma_arc1_router_seed42/`
- `data/arc1_router_train12_aug4/router_split_manifest.json`
- `data/arc1_router_holdout8_aug32_interleaved/router_split_manifest.json`
- `scripts/build_arc1_router_split.py`
- `scripts/run_rma_arc1_router_screen.py`
- `scripts/analyze_rma_arc1_paired_losses.py`
- `configs/cfg_rma_arc1_router_screen.yaml`

Reproduction from `drm/DenoisingRecursionModels`:

```powershell
$env:PYTHONPATH='.'
..\..\.venv\Scripts\python.exe scripts\build_arc1_router_split.py
..\..\.venv\Scripts\python.exe scripts\run_rma_arc1_router_screen.py
..\..\.venv\Scripts\python.exe scripts\analyze_rma_arc1_paired_losses.py
```

## Second-split replication and carrier-anchor ablation (2026-08-09)

The split-1 addressing result was replicated without inspecting outcomes when
choosing the cohort. `build_arc1_router_split.py` now accepts an audited hash
salt; `replicate-1` and seed 43 produced 12 meta-train and 8 held-out tasks,
stratified 2/4/2 across the three query-blind rule classes. Four held-out tasks
overlap split 1 (`3c9b0459`, `9565186b`, `a85d4709`, `d631b094`) and four are
new (`5582e5ca`, `6d0aefbc`, `e9afcf9a`, `ed36ccf7`). Evaluation seed remained
4242 so candidate noise was not another changed factor.

### Replication result

Both arms again ran 400 steps with 41,248 trainable parameters and bit-frozen
atom values, carrier decoder, read gate, updater, and backbone. Compute was
matched: median CUDA steps were 281.2 and 282.5 ms, peak allocation was 1.668
GiB, and training took 121.1 and 120.5 seconds.

| Branch | Correct LM | Shuffled LM | Gap | Positive tasks | P(gap > 0) | 95% task-bootstrap interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Source | 2.78555 | 2.78571 | +0.00016 | 5/8 | 0.518 | [-0.0192, 0.0178] |
| Compute control | 2.78869 | 2.77838 | -0.01032 | 2/8 | 0.185 | [-0.0331, 0.0114] |
| Regularized router | 2.79835 | 2.77329 | -0.02506 | 3/8 | 0.046 | [-0.0593, 0.0035] |

The router-minus-control mean task gap lift is -0.01475, despite being positive
on 5/8 tasks. The large negative `5582e5ca` lift (-0.1237) matters, but the
failure is not only a new-task effect: three of four overlap-task router gaps
also change sign or shrink substantially across the two training cohorts and
seeds. This is genuine split/seed sensitivity.

All source, control, and router correct/shuffled/no-read/constant branches
solve the same two tasks at pass@32 (`9565186b`, `e9afcf9a`). The regularizer
again changes geometry without discovering discrete routes:

| Checkpoint | Centered rank | Effective top-4 atoms | Top weight | Unique top-1 atoms | Top-4 signatures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source | 1.100 | 2.038 | 0.793 | 2 | 5 |
| Compute control | 1.096 | 1.986 | 0.799 | 2 | 4 |
| Regularized router | 1.119 | 3.638 | 0.431 | 2 | 3 |

Thus mixture anti-collapse replicates, but useful addressing does not. The
promotion gate remains closed.

### Carrier-anchor result

Because the unanchored router lowered training carrier cosine from 0.999 to
0.954, a third predeclared arm kept the same router loss and raised only
`refinement_memory_carrier_aux_weight` from 0.05 to 0.20. It used the same
seed, data order, 400 steps, trainable tensors, and frozen-state audit.

The anchor restored training carrier cosine to 0.983 while retaining useful
soft diversity: 3.04 effective atoms, 0.584 top weight, and 18.63 effective
dense-load atoms. Held-out geometry has 3.13 effective atoms and 0.563 top
weight, but centered rank is still 1.107 and only two top-1 atoms are used.

| Split-2 router | Correct LM | Shuffled LM | Gap | Positive tasks | P(gap > 0) | 95% interval | pass@32 correct/shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Unanchored | 2.79835 | 2.77329 | -0.02506 | 3/8 | 0.047 | [-0.0611, 0.0035] | 2/8, 2/8 |
| Carrier anchored | 2.78497 | 2.78749 | +0.00252 | 5/8 | 0.599 | [-0.0199, 0.0227] | 2/8, 1/8 |

The anchor improves gap over the unanchored router by +0.02758 on average and
does so on 6/8 tasks. It therefore repairs a real destructive interaction
between diversity pressure and carrier preservation. It does not establish a
robust absolute addressing benefit: uncertainty spans zero, correct pass@32
does not exceed the source or control, and the one-task correct-versus-shuffled
separation could be candidate-rank noise.

Decision: **do not unfreeze values and do not scale this router yet.** The next
experiment should keep the 0.20 carrier anchor and factorially separate
VICReg-only from entropy/load-only on both frozen splits. Promotion requires
an absolute positive gap on both splits and a correct-only exact solve not
shared by source, compute control, no-read, or constant code.

Replication artifacts:

- `results/rma_arc1_router_split2_seed43/summary.json`
- `results/rma_arc1_router_split2_seed43/paired_loss_analysis.json`
- `results/rma_arc1_router_split2_seed43/code_geometry.json`
- `results/rma_arc1_router_split2_seed43_anchor/summary.json`
- `results/rma_arc1_router_split2_seed43_anchor/paired_loss_analysis.json`
- `checkpoints/rma_arc1_router_split2_seed43/`
- `data/arc1_router_split2_train12_aug4/router_split_manifest.json`
- `data/arc1_router_split2_holdout8_aug32_interleaved/router_split_manifest.json`

## Carrier-anchored objective factorial (2026-08-09)

The requested decomposition is complete on both fixed query-blind splits. A
new `support_aux_invariance_weight` makes all three VICReg components
independently removable while leaving the router entropy/load term active.
The factorial arms are:

- full anchored: VICReg + entropy/load, carrier weight 0.20;
- anchored VICReg-only: invariance/variance/covariance active, router
  entropy/load weights zero;
- anchored balance-only: all VICReg component weights zero, entropy 0.5 and
  dense load balance 0.1.

Every arm independently starts from M0, runs 400 steps, and changes only the
final support projection and code initializer. Frozen-state audits pass.

### Training mechanism

| Split | Arm | Carrier cosine | Effective atoms | Top weight | Dense-load effective atoms |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 / seed 42 | Full | 0.9877 | 3.084 | 0.565 | 18.12 |
| 1 / seed 42 | VICReg-only | 0.9979 | 2.115 | 0.764 | 8.72 |
| 1 / seed 42 | Balance-only | 0.9884 | 3.074 | 0.567 | 18.04 |
| 2 / seed 43 | Full | 0.9829 | 3.036 | 0.584 | 18.63 |
| 2 / seed 43 | VICReg-only | 0.9974 | 1.865 | 0.826 | 8.46 |
| 2 / seed 43 | Balance-only | 0.9854 | 2.946 | 0.600 | 18.25 |

Entropy/load pressure is sufficient for soft mixture diversity. VICReg is not:
it largely preserves the source-like collapsed mixture and carrier. This
training decomposition replicates cleanly across splits.

### Held-out causal result

| Split | Arm | Correct LM | Shuffled LM | Gap | pass@32 correct/shuffled | Held-out effective atoms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Full | 2.93368 | 2.92511 | -0.00857 | 2/8, 2/8 | 2.895 |
| 1 | VICReg-only | 2.92812 | 2.93950 | +0.01137 | 2/8, 2/8 | 1.816 |
| 1 | Balance-only | 2.93231 | 2.93824 | +0.00593 | 2/8, 2/8 | 2.828 |
| 2 | Full | 2.78497 | 2.78749 | +0.00252 | 2/8, 1/8 | 3.128 |
| 2 | VICReg-only | 2.78590 | 2.79192 | +0.00602 | 2/8, 2/8 | 2.234 |
| 2 | Balance-only | 2.79840 | 2.78134 | -0.01706 | 2/8, 1/8 | 3.122 |

Only VICReg-only has the intended sign on both splits. Balance-only and the
full objective are split-sensitive, demonstrating that broader mixture use is
neither necessary nor sufficient for correct task addressing.

Per-task paired replays weaken the apparent replication:

| Split | VICReg gap | Positive tasks | P(gap > 0) | 95% task-bootstrap interval | Lift over full anchor |
| --- | ---: | ---: | ---: | --- | ---: |
| 1 | +0.01137 | 4/8 | 0.928 | [-0.00275, 0.02821] | +0.01995, positive 5/8 |
| 2 | +0.00602 | 4/8 | 0.610 | [-0.03193, 0.04648] | +0.00349, positive 3/8 |

The correct conclusion is not that addressing is solved. VICReg is merely the
only component whose aggregate sign survives both cohorts. It produces no
new exact solve, no unique correct-code pass@32 advantage, no meaningful rank
increase, and no expansion beyond two top-1 atoms. The entropy/load terms
solve a cosmetic/optimization collapse metric but do not provide reliable
task utility.

Decision: **keep values frozen and retire stronger load balancing as the next
axis.** If this line continues, optimize task-discriminative code directions
or candidate ranking while preserving the carrier; require positive
task-bootstrap intervals on both splits and a correct-only exact solve before
any value-unfreeze stage.

Factorial artifacts:

- `results/rma_arc1_router_seed42_factorial/summary.json`
- `results/rma_arc1_router_seed42_factorial/paired_loss_analysis.json`
- `results/rma_arc1_router_split2_seed43_factorial/summary.json`
- `results/rma_arc1_router_split2_seed43_factorial/paired_loss_analysis.json`
- `checkpoints/rma_arc1_router_seed42/{carrier_anchored_router,carrier_vicreg_only,carrier_balance_only}/`
- `checkpoints/rma_arc1_router_split2_seed43/{carrier_vicreg_only,carrier_balance_only}/`

## Carrier-anchored contrastive task-code screen (2026-08-09)

The next rank-targeting screen replaced VICReg with supervised contrastive
support-code separation. It used the existing InfoNCE implementation at
weight 0.005 and temperature 0.1, carrier weight 0.20, zero entropy/load
weights, the same 400-step budget, and the same two trainable router layers.
Both split arms passed the frozen-state audit.

The training objective succeeds numerically:

| Split | Positive cosine | Negative-task cosine | Carrier cosine | Effective atoms |
| --- | ---: | ---: | ---: | ---: |
| 1 / seed 42 | 0.906 | 0.404 | 0.9991 | 2.039 |
| 2 / seed 43 | 0.997 | 0.348 | 0.9990 | 1.808 |

Yet strict held-out behavior does not replicate:

| Split | Correct LM | Shuffled LM | Gap | no-read LM | pass@32 correct/shuffled |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.92573 | 2.93206 | +0.00633 | 2.94197 | 2/8, 2/8 |
| 2 | 2.77369 | 2.77322 | -0.00047 | 2.77492 | 2/8, 2/8 |

The geometry audit rules out a simple “train separation transfers poorly”
story because even deterministic full-support train codes remain nearly rank
one:

| Split | Source train rank | InfoNCE train rank | InfoNCE held-out rank | Held-out top-1 atoms |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.083 | 1.094 | 1.046 | 2 |
| 2 | 1.068 | 1.075 | 1.112 | 2 |

InfoNCE strongly separates the randomly sampled auxiliary views while leaving
the actual inference-time full-support code manifold almost unchanged. This
is an objective–representation loophole, not evidence of reusable task
directions. The split-2 aggregate sign also fails, so an additional paired
bootstrap replay is not justified.

Decision: retire generic task-identity contrastive separation in this form.
Future rank/candidate objectives must operate on the same deterministic
full-support compilation used at evaluation or directly optimize candidate
ordering, and must still preserve the carrier anchor and frozen-value gate.

Contrastive artifacts:

- `results/rma_arc1_router_seed42_infonce/summary.json`
- `results/rma_arc1_router_seed42_infonce/train_code_geometry.json`
- `results/rma_arc1_router_split2_seed43_infonce/summary.json`
- `results/rma_arc1_router_split2_seed43_infonce/train_code_geometry.json`
- `checkpoints/rma_arc1_router_seed42/carrier_infonce_only/`
- `checkpoints/rma_arc1_router_split2_seed43/carrier_infonce_only/`

## Deterministic full-support rank screen (2026-08-09)

### Objective and implementation

The sampled-view failure motivated an objective on the exact deterministic
full-support code consumed by strict c0 evaluation. Let `X` be a batch of
centered memory codes. The new loss is the reciprocal participation rank:

`L_spectral = ||X X^T||_F^2 / ||X||_F^4 = 1 / r_eff(X)`.

It is scale invariant, uses the small sample Gram matrix rather than a
256-by-256 covariance eigendecomposition, and directly penalizes a rank-one
code manifold. `mean_representations_by_identifier` optionally collapses all
rows belonging to the same ARC task before computing the loss. This option is
important because the ordinary batch-16 stream contains only about 4.7-5.0
unique tasks at a time.

Implementation additions:

- `models/support_auxiliary.py`: exact spectral effective-rank loss and
  task-identifier mean aggregation;
- `pretrain.py`: full-code and full-router spectral weights plus diagnostics;
- `scripts/run_rma_arc1_router_screen.py`: raw-row, unique-task, dose,
  routing-distribution, value-adaptation, atom-up, and alignment arms;
- `scripts/average_selective_checkpoints.py`: audited selective checkpoint
  soups that restore every frozen tensor from M0;
- `scripts/summarize_rma_router_robustness.py`: reproducible seed-by-split
  aggregation.

### Primary frozen-value screen

All arms start from M0, use carrier weight 0.20, train only the final support
projection and 32-logit code initializer, and keep atom values/backbone
bit-identical. Each primary cell runs 400 steps at batch 16.

| Split | Objective | Correct LM | Shuffled LM | Gap | no-read minus correct | Exact C/S/N | Held-out rank |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| 1 / seed 42 | raw-row spectral | 2.92194 | 2.93884 | +0.01690 | +0.02003 | 2/2/2 | 1.083 |
| 2 / seed 43 | raw-row spectral | 2.77373 | 2.77556 | +0.00184 | +0.00119 | 2/2/2 | 1.103 |
| 1 / seed 42 | unique-task spectral | 2.91688 | 2.94472 | +0.02784 | +0.02509 | 2/2/2 | 1.072 |
| 2 / seed 43 | unique-task spectral | 2.76776 | 2.78592 | +0.01816 | +0.00717 | 2/2/2 | 1.101 |

Raw-row spectral is the first deterministic rank objective with the intended
shuffled sign on both fixed splits. Averaging repeated rows by task materially
improves both gaps even though the held-out participation-rank scalar changes
little. The gain is functional addressing rather than cosmetic held-out rank.

Paired per-view replays support the primary result:

| Split | Gap | Positive tasks | Positive rows | P(gap > 0) | 95% task-bootstrap interval |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 / seed 42 | +0.02784 | 6/8 | 0.580 | 0.984 | [0.00270, 0.05530] |
| 2 / seed 43 | +0.01816 | 7/8 | 0.542 | 0.965 | [-0.00125, 0.03869] |

Split 1 clears the positive-interval gate. Split 2 is broadly consistent by
task but narrowly misses it.

### Optimization-seed robustness

The same fixed task cohorts were repeated with seeds 142 and 143.

| Cohort | Seed | Shuffled gap | no-read gap | Exact C/S/N | Paired positive tasks | Paired P(gap > 0) |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| split 1 | 42 | +0.02784 | +0.02509 | 2/2/2 | 6/8 | 0.984 |
| split 1 | 142 | +0.02062 | +0.01837 | 2/2/2 | 6/8 | 0.997 |
| split 2 | 43 | +0.01816 | +0.00717 | 2/2/2 | 7/8 | 0.965 |
| split 2 | 143 | -0.00437 | -0.02181 | 2/1/2 | 3/8 | 0.285 |

The four-cell aggregate shuffled gap is +0.01556 with sample SD 0.01391;
shuffled and no-read signs are each positive in 3/4 cells. Correct exact is
non-inferior to shuffled in all four cells and strictly better once. In the
nominally failed split-2/seed-143 cell, correct support solves `e9afcf9a` at
rank 3 while no-read places it at rank 29 and shuffled does not solve it in 32
candidates. The loss failure therefore coexists with a genuine candidate-rank
gain, but it is too sparse to call robust.

Per-task gap stability differs sharply by cohort. Split-1 seed-42 versus
seed-142 task gaps have Pearson correlation 0.773; large positive tasks remain
positive and most sign flips are near zero. Split-2 seed-43 versus seed-143
correlation is only 0.242, with `5582e5ca` flipping from +0.0748 to -0.0141
and several other tasks reversing. The failure is therefore consistent with
task-specific gradient interference on split 2, not a uniform loss of rank or
carrier fidelity.

### Variance and estimator ablations

| Intervention | Split 1 shuffled/no-read gap | Split 2 shuffled/no-read gap | Decision |
| --- | --- | --- | --- |
| 2.5x spectral | +0.01481 / +0.00842 | not run | weaker; stop |
| batch 32, 200 steps | +0.01655 / +0.01451 | -0.01836 / -0.01973 | more task diversity does not transfer |
| spectral + query-loss alignment | +0.01350 / +0.00551 | +0.01871 / -0.01108 | relative alignment increases absolute read harm |
| atom-up-only adaptation | +0.00276 / +0.00965 | +0.00637 / -0.00360 | stable only by shrinking effect |
| split-2 seed-143, 0.5x spectral | not run | +0.00123 / -0.00723 | rescues shuffle sign only; close dose axis |

Batch 32 raises unique tasks per spectral calculation from 4.69 to 7.75 on
split 1 and 5.0 to 9.0 on split 2. Split-1 train effective rank rises from
1.46 to 1.76, but split-2 causal utility reverses. Better estimation of the
rank objective is not the missing ingredient.

A 50/50 soup of the two split-2 router updates has shuffled/no-read gaps
+0.00668/-0.00459 and exact 2/2/2. The selective update vectors have cosine
0.963, so optimization seeds learn nearly the same parameter direction; small
orthogonal components still control held-out loss and candidate ranking. The
soup removes both the negative shuffled gap and the seed-143 rank-3 exact
gain. Treat it as a variance diagnostic, not a candidate.

### Atom value adaptation

Selective unfreezing of both `atom_down` and `atom_up` changes exactly six
tensors and leaves all other state bit-equal. It increases primary utility:

| Cohort | Seed | Shuffled gap | no-read gap | Exact C/S/N |
| --- | ---: | ---: | ---: | --- |
| split 1 | 42 | +0.03229 | +0.02723 | 2/2/2 |
| split 1 | 142 | +0.01666 | +0.02661 | 2/2/2 |
| split 2 | 43 | +0.01007 | +0.01276 | 2/1/2 |
| split 2 | 143 | -0.00429 | +0.00109 | 1/2/2 |

The primary split-2 cell yields a correct-only exact solve, but the alternate
seed reverses both the shuffled gap and exact ordering. An 800-step split-1
extension does not improve the 400-step result. Value learning is therefore
potent but overfit-sensitive and remains outside the promoted baseline.

### Decision

Promote **unique-task deterministic full-support spectral regularization with
frozen atom values** as the best research baseline, not as a solved memory
mechanism. It has the strongest replicated primary loss evidence, a positive
mean over four seed-by-split cells, exact non-inferiority in all four, and one
correct-only exact advantage. It still fails one optimization-seed/no-read
cell, does not raise total exact accuracy reliably, and retains held-out code
rank near one.

Do not spend the next run on stronger spectral weight, larger batches,
alignment composition, checkpoint soups, or partial/full atom-value updates.
The next qualitatively new gate should target stable candidate ranking across
optimizer seeds while retaining the deterministic full-support representation,
carrier anchor, two fixed query-blind splits, and strict shuffled/no-read
controls.

### Cross-batch base-task prototype bank follow-up

Implementing the proposed prototype memory exposed a subtle identifier issue.
`puzzle_identifiers` include `|||`-suffixed augmented/query variants. The
within-batch mean objective was still effectively task-grouped because the
sampler selects one puzzle variant from each base task group and repeats its
rows, but a persistent bank keyed by those integers grows to 60 entries rather
than the intended 12. `PuzzleDataset` now also emits `base_task_identifiers`,
derived by stripping the suffix, and the corrected bank is verified to hold
exactly 12 EMA prototypes.

At every step, current task means remain differentiable; absent tasks enter
the rank loss as detached EMA anchors with decay 0.9. Only the original 41,248
router parameters train and all values/backbone tensors remain bit-frozen.

| Cell | Shuffled gap | no-read gap | Exact C/S/N | Held-out signatures |
| --- | ---: | ---: | --- | ---: |
| split 1 / seed 42 | -0.00198 | +0.00048 | 2/2/2 | 6 |
| split 1 / seed 142 | +0.02491 | +0.01654 | 2/2/2 | 6 |
| split 2 / seed 43 | +0.01211 | -0.00526 | 2/2/2 | 5 |
| split 2 / seed 143 (prior failure) | +0.00881 | +0.00223 | 2/1/2 | 5 |

The bank successfully rescues the known split-2/seed-143 failure on both loss
controls and retains its correct-only exact advantage. It simultaneously
breaks the shuffled sign on primary split 1 and loses to no-read on primary
split 2. A paired replay of the rescued cell favors correct support on 6/8
tasks, but P(gap > 0)=0.765 and the interval [-0.01814, 0.03067] crosses zero.
Primary split 1 favors correct on only 3/8 tasks (P=0.385), while primary
split 2 favors correct on 6/8 (P=0.956) with an interval that narrowly crosses
zero. Alternate-seed split 1 favors correct on 6/8 with P=0.9996 and a positive
interval [0.01001, 0.04063]. These paired results mirror rather than repair the
cohort dependence.
Stable global prototype context therefore redistributes optimization
variance rather than eliminating it. Retire this fixed-decay bank as a
promotion candidate, but preserve the base-task identifier mapping: future
cross-batch objectives must not key state by augmented puzzle variant.

Across the complete 2x2 matrix, the bank has the intended shuffled and no-read
sign in 3/4 cells, exactly like the simpler within-batch objective. It reduces
shuffled-gap sample SD from 0.01391 to 0.01108 and no-read SD from 0.02071 to
0.00927, but also reduces their means from +0.01556/+0.00720 to
+0.01096/+0.00350. This is real variance reduction by effect shrinkage and
failure relocation, not a better bias-variance tradeoff.

Task-level seed agreement is worse. On split 2, the correlation between
seed-43 and seed-143 per-task gaps changes from +0.242 without the bank to
-0.941 with it; mean absolute seed disagreement rises from 0.0281 to 0.0424.
The bank stabilizes an aggregate partly by making the two optimizer seeds favor
opposite tasks. This rules out interpreting the lower aggregate SD as stable
memory learning.

The next gate should be candidate-rank calibrated or explicitly seed-robust,
not another geometry-only loss. A credible design would optimize task-level
gradient agreement across two minibatch orderings or select updates by a
query-blind support reconstruction criterion, then test whether the same
update improves shuffled and no-read gaps in all four seed-by-split cells.

Pre-register the next bounded experiment as **two-stream gradient agreement**:

1. First run a 50-step measurement-only replay on split-2/seed-143. Log cosine,
   norm ratio, and negative-cosine frequency between independently ordered
   task-group gradients. Separately log those statistics between the primary
   query/carrier gradient and the spectral auxiliary gradient. Continue only
   if either conflict is frequent (predeclare at least 20% negative cosine) or
   strongly concentrated in the unstable support-projection layer. This checks
   the mechanism before applying gradient surgery and distinguishes task-task
   interference from primary-auxiliary interference.
2. Keep M0, carrier weight 0.20, frozen atom values/backbone, batch 16, 400
   optimizer steps, and the deterministic full-support spectral loss.
3. At each step draw two independently ordered group batches from the same 12
   meta-train tasks. Compute gradients for the 41,248 trainable router
   parameters separately.
4. Use a conservative PCGrad-style projection only when the two flattened
   auxiliary gradients have negative cosine, then average them with the carrier
   and main LM gradients. Log raw/projected cosine, projection frequency, and
   per-layer update norms. A duplicated two-stream arm with projection disabled
   is the compute control.
5. First screen the known split-2/seed-143 failure cell. Continue only if both
   shuffled-minus-correct and no-read-minus-correct are positive and correct
   exact is non-inferior. Then run the other three predeclared cells.
6. Promotion requires 4/4 positive loss signs, 4/4 exact non-inferiority,
   cross-seed per-task gap correlation above 0.5 on both splits, and no carrier
   cosine below 0.99. Do not tune the projection rule on held-out queries.

This directly targets the observed failure mode—order-dependent task-gradient
conflict—without increasing memory capacity or using query solutions to choose
an update. The projection follows the shared-parameter construction in
[PCGrad](https://arxiv.org/abs/2001.06782). If measurement shows broad
multi-task conflict but PCGrad merely relocates failures, a separately
predeclared follow-up can test
[CAGrad](https://arxiv.org/abs/2110.14048), whose update stays centered on the
average objective while improving the worst local task direction. Do not run
both adaptively on the same held-out evidence.

Because this program combines a primary query loss with a spectral auxiliary
loss, the measurement must also test the more directly matched bilevel view in
[Bloop](https://arxiv.org/abs/2402.02998). Bloop projects an auxiliary gradient
relative to an EMA of minibatch primary gradients; its analysis warns that a
single noisy primary minibatch does not preserve the desired orthogonality. If
primary-auxiliary conflict dominates while task-task conflict does not pass the
20% gate, pre-register Bloop—not PCGrad—as the next intervention, with EMA
decay fixed before held-out evaluation and a simple summed-gradient compute
control.

Longer-term architectural memory work should treat support memorization as an
explicit associative regression problem, following the design axes identified
by [test-time regression](https://arxiv.org/abs/2501.12352): association
weights, regressor class, and update algorithm. [Titans](https://arxiv.org/abs/2501.00663)
is relevant evidence for learned persistent neural memory, but its long-context
setting and architectural changes make it a poor immediate explanation for a
12-task, 400-step frozen-value ARC screen. First establish stable causal support
utility; then compare a tiny key-value regression memory against the current
atom router under matched parameters and compute.

Implementation note from the final training-loop audit: measure
primary-auxiliary conflict immediately before `loss = loss +
auxiliary_loss_sum` in `train_batch`. On the predeclared 50 diagnostic steps,
call `torch.autograd.grad` separately for the normalized primary loss and the
normalized `auxiliary_loss_sum`, restricted to the same 41,248 optimizer-owned
router parameters, with `retain_graph=True` and `allow_unused=True`. Replace
missing gradients with zeros only for flattening/logging; retain per-parameter
presence masks so an apparent zero cosine cannot be caused by disjoint graphs.
Log dot product, cosine, both norms, shared-gradient parameter count, and
per-layer values. Then execute the existing combined `.backward()` unchanged.
Run this measurement only at world size 1 and assert parameter gradients are
still `None` before the ordinary backward, preventing the diagnostic from
mutating training. Task-task measurement requires two forwards and should be a
separate compute-matched arm rather than silently doubling only one condition.

The predeclared primary-auxiliary measurement was completed on split 2 / seed
143 for 50 steps. Every measured cosine was negative (negative frequency
1.000), and the window mean cosine was -0.262. Both losses reached all four
trainable tensors and all 41,248 trainable elements, ruling out graph
disjointness. Mean primary and already-weighted auxiliary gradient norms were
0.03157 and 0.000425, respectively, so the applied spectral update is only
1.35% of the primary norm while consistently opposing it. The run took 25.95
seconds, peaked at 1.67 GiB, and its frozen-tensor audit is bit-equal.

This passes the >=20% conflict gate by a wide margin and prioritizes a
primary-preserving Bloop measurement/intervention over stronger spectral
weight or task-task PCGrad. Pre-register the first intervention with the same
50-step failure cell, Bloop's published default EMA accumulation `rho=0.01`
fixed without held-out query inspection, and
three arms: ordinary summed gradient, orthogonal auxiliary projection against
the instantaneous primary gradient, and projection against the EMA primary
gradient. Only the Bloop arm may proceed to 400 steps if it preserves primary
loss/carrier behavior and reduces negative projected dot products by at least
90%; the resulting causal correct/shuffled/no-read evaluation remains the
actual promotion test.

Magnitude tempers the frequency result. At the mean cosine, the conflicting
auxiliary component is 0.000112, only 0.353% of the primary-gradient norm; the
orthogonal auxiliary retains 96.5% of its original norm. Bloop therefore makes
a small but consistently directed change to the applied update. Treat the
intervention as a discriminating mechanism test, not as a high-confidence cure
for seed instability, and retire it quickly if the 50-step projected metrics
do not meet the gate.

The bounded Bloop follow-up was then run and rejected. At 50 steps, `rho=0.01`
changed the trajectory from mean raw cosine -0.262 / 100% negative to +0.083 /
0% negative, while the carrier cosine remained 0.9982. This justified only the
predeclared split-2/seed-143 causal run. At 400 steps, however, correct-support
loss was 2.78899 versus 2.77723 shuffled and 2.77492 no-read:
shuffled-minus-correct = -0.01176 and no-read-minus-correct = -0.01407. Exact
accuracy tied 2/8 in all three conditions, and the frozen-tensor audit remained
bit-equal. The last logging window had again become conflicting (raw cosine
-0.0269, projected-versus-current cosine -0.1309, both 100% negative).

Retire Bloop at this fixed setting and do not run the other three matrix cells.
The experiment shows that early gradient alignment is not a sufficient
surrogate for causal memory utility. The primary/auxiliary hierarchy was real,
but removing its local interference steered the router toward a representation
where correct support was worse than both controls. Future work should optimize
or select on query-blind reconstruction/candidate evidence closer to the causal
read path, not on gradient agreement alone.

An exploratory audit across 45 completed arm/result cells reinforces that
decision. Within split 1, held-out effective rank correlates only +0.283 with
the shuffled gap and -0.011 with the no-read gap; within split 2 the same
correlations are -0.276 and -0.163. Effective atom use is nearly unrelated to
utility on split 1 (+0.005 shuffled) and negatively correlated on split 2
(-0.555 shuffled). These selected, correlated experiments are not a causal
meta-analysis, but the sign disagreement is enough to reject rank/diversity
scalars as promotion surrogates. Causal correct/shuffled/no-read behavior must
remain the selection criterion.

The task-level seed audit makes the prototype-bank rejection stronger than an
aggregate variance comparison. On split 2 its seed-to-seed shuffled-gap
Pearson/Spearman correlations are -0.941/-0.833, and all eight leave-one-task-
out Pearson correlations remain negative (range -0.980 to -0.773). The result
is therefore not explained by leverage from the large `5582e5ca` sign flip;
the persistent bank systematically relocates which tasks benefit across
optimizer seeds. The plain task-spectral arm is also unstable on split 2
(Pearson +0.242, Spearman -0.095), but does not show the bank's structural
anti-ranking. Require cross-seed task-level agreement in future promotion
gates, not just a smaller standard deviation of cohort means.

Key artifacts:

- `results/rma_arc1_task_spectral_robustness.json`
- `results/rma_arc1_router_seed42_task_spectral/summary.json`
- `results/rma_arc1_router_seed42_task_spectral/paired_loss_analysis.json`
- `results/rma_arc1_router_seed142_task_spectral/summary.json`
- `results/rma_arc1_router_split2_seed43_task_spectral/summary.json`
- `results/rma_arc1_router_split2_seed43_task_spectral/paired_loss_analysis.json`
- `results/rma_arc1_router_split2_seed143_task_spectral/summary.json`
- `results/rma_arc1_router_split2_seed143_task_spectral/paired_loss_analysis.json`
- `results/rma_arc1_router_split2_task_spectral_soup/summary.json`
- `results/rma_arc1_router_split2_task_spectral_soup/update_alignment.json`
- `results/rma_arc1_router_seed42_task_spectral_values/summary.json`
- `results/rma_arc1_router_split2_seed43_task_spectral_values/summary.json`
- `results/rma_arc1_router_seed42_base_task_spectral_bank/summary.json`
- `results/rma_arc1_router_split2_seed43_base_task_spectral_bank/summary.json`
- `results/rma_arc1_router_split2_seed143_base_task_spectral_bank/summary.json`
- `results/rma_arc1_router_split2_seed143_base_task_spectral_bank/paired_loss_analysis.json`
- `results/rma_arc1_base_task_spectral_bank_robustness.json`
- `results/rma_arc1_geometry_utility_correlation.json`
- `results/rma_arc1_task_spectral_seed_stability.json`
- `results/rma_arc1_router_split2_seed143_gradient_audit_frequency/summary.json`
- `results/rma_arc1_router_split2_seed143_bloop_audit/summary.json`
- `results/rma_arc1_router_split2_seed143_bloop_final/summary.json`

## Fixed query-blind reconstruction calibration (2026-08-09 continuation)

Training already uses ARC demonstrations as leave-one-support-out pseudoqueries,
so the next audit tested ordinary support-only reconstruction as a prospective
checkpoint-selection signal. A train-split evaluation bug was fixed first:
`test_set_mode=True` on `split=train` previously entered the deterministic test
iterator without initializing `_support_data`. Train evaluation now builds
full-pool leave-one-out supports directly, excluding the current row even when
a puzzle crosses a batch boundary.

All 41 matched 400-step checkpoints were then evaluated on their own fixed
12-task training subset with batch 64, eval seed 4242, no augmentation, frozen
memory updates, suppressed support prefix, and no candidate evaluator. This is
query-solution-blind with respect to the held-out eight tasks. The panel took
36.2 minutes and completed 41/41 cells.

The fixed score is not robust enough for checkpoint promotion. Across split 1
and split 2, reconstruction-loss Spearman correlations with shuffled utility
are only -0.123 and -0.118; with no-read utility they are -0.218 and -0.184.
Split-2 shuffled leave-one-out influence crosses zero. More decisively,
within-seed pairwise selection concordance is 0.522/0.522 (shuffled/no-read) at
split1-seed42, 0.619/0.657 at split2-seed43, and 0.467/0.400 at
split2-seed143. The metric selects the strong value-adaptation arm on seed42,
but selects atom-up-only on seed43 despite its negative no-read gap, and value
adaptation on seed143 despite its negative shuffled gap. It also ranks the
failed Bloop checkpoint ahead of the positive seed143 prototype bank.

Retire fixed leave-one-out reconstruction loss as a standalone selector. It is
a useful training/control metric and has weak descriptive association with
utility, but it rewards fitting the 12 meta-train transformations and does not
reliably identify support use that generalizes to held-out ARC tasks. The next
selector must measure a transformation property that transfers across tasks
(for example, support-conditioned edit/operator consistency), not merely
reconstruction accuracy on familiar transformations.

Artifacts:

- `results/rma_arc1_reconstruction_utility_correlation.json`
- `results/rma_arc1_reconstruction_calibration_fixed/calibration_index.json`
- `results/rma_arc1_reconstruction_calibration_selection_audit.json`

## Support-only selector and mechanism continuation (2026-08-09)

Three increasingly causal query-blind selectors were evaluated on the
predeclared seed142/143 contrast panel. A frozen edit signature averaged EOS
boundary fidelity, edit-palette agreement, and output color-histogram
agreement. On split2-seed143 it selected task-spectral-bank, which ranks 3/6
for shuffled utility and 6/6 for no-read utility with a negative no-read gap.
Exploratory changed-mask and transition components were also inconsistent
across cohorts and controls. Retire the edit-signature family without expanding
it to all 41 checkpoints.

Next, the same nine checkpoints were reevaluated on leave-one-support-out train
pseudoqueries under correct, shuffled-code, and no-read conditions. The frozen
primary score was the minimum of shuffled-minus-correct and no-read-minus-
correct support reconstruction loss. It selects split2-seed143 spectral-0.5:
support gaps +0.00606/+0.01438, but held-out query gaps +0.00123/-0.00723.
Pairwise concordance is only 0.467/0.667. Failed Bloop has larger support gaps
than the successful base-task bank (+0.00367/+0.01359 versus
+0.00246/+0.01158), decisively separating causal activation from transfer.

A four-arm per-example follow-up tested whether failed arms were driven by a
small support tail. Losses were paired at fixed eval seed and grouped first by
60 augmented identifiers, then by the 12 base ARC families. The primary
minimum-control 25th-percentile identifier score again selects spectral-0.5,
whose held-out no-read gap is negative. All arms have negative lower quartiles
and near-zero medians. At base-family resolution, the top three families
account for 71-84% of shuffled positive mass and 81-93% of no-read positive
mass. Bank and Bloop no-read family effects are strongly shared (Pearson 0.924,
Spearman 0.867, top-three overlap 2/3).

The shared effect is structurally interpretable. `8be77c9e` vertically mirrors
and concatenates a 3x3 grid to 6x3; `c9e6f938` performs the horizontal analog.
Across the four arms, base-family no-read sensitivity has Pearson correlation
+0.599 to +0.679 with output/input area ratio and +0.554 to +0.687 with mean
output area. Shuffled sensitivity has no comparable consistent area signal.
Thus no-read is substantially confounded by a query-independent output-shape/
positional service supplied by the memory read path. Shuffling is more specific
to code identity, but its familiar-family sensitivity still fails to predict
held-out utility.

The next bounded experiment should use family-level cross-validation, not
another statistic over the same 12 adapted families. The query-blind rule
classes require holding out at least one family from each stratum, giving a
fixed 9/3 split rather than 10/2. Adapt candidate arms only on nine, select
using correct/shuffled/no-read behavior on the three untouched families, then
perform a single outcome-blind promotion to the existing held-out eight.
Repeat with at least one complementary 9/3 fold before claiming a selector.
This directly tests transfer across transformations while retaining ARC-1's
short tasks and GPU-feasible 400-step runs.

Artifacts:

- `results/rma_arc1_edit_signature_selection_audit.json`
- `results/rma_arc1_support_causal_selection_audit.json`
- `results/rma_arc1_support_causal_consistency_audit.json`
- `results/rma_arc1_support_effect_concentration.json`

### Two-fold family validation result

The family protocol was executed immediately with two independently salted,
rule-class-balanced 9/3 folds. Both use the same M0, seed 143, batch 16, 400
steps, eval seed 4242, frozen updates at evaluation, suppressed support prefix,
and view-major validation ordering that verifies every shuffled code comes
from another base task.

Fold A held out `74dd1130`, `25d8a9c8`, and `fafffa47`. Validation
shuffled/no-read gaps were:

- plain task-spectral: +0.04484 / -0.02739;
- base-task prototype bank: -0.04544 / -0.10258;
- task-spectral-0.5: -0.03583 / -0.05630;
- value adaptation: -0.05190 / -0.06508.

Fold B held out `6150a2bd`, `a9f96cdd`, and the horizontal expansion task
`c9e6f938`. Gaps were:

- plain task-spectral: +0.06832 / +0.03156;
- base-task prototype bank: +0.06205 / -0.01591;
- task-spectral-0.5: -0.02050 / -0.07776;
- value adaptation: +0.06086 / -0.00394.

Plain spectral is the only single-fold pass, but it fails the complementary
fold. No arm passes the predeclared requirement that shuffled and no-read gaps
both be positive, with exact non-inferiority, in both folds. Robust minimum
gaps are -0.02739 plain, -0.10258 bank, -0.07776 spectral-0.5, and -0.06508
value-adapt. Consequently no held-out-eight evaluation was run. Retain the
family folds as the first-stage gate for future memory architectures; do not
fall back to familiar-family reconstruction selectors.

Additional artifacts:

- `data/rma_arc1_family_cv_a_train9_aug4/router_split_manifest.json`
- `data/rma_arc1_family_cv_b_train9_aug4/router_split_manifest.json`
- `results/rma_arc1_family_cv_a_seed143/summary.json`
- `results/rma_arc1_family_cv_b_seed143/summary.json`
- `results/rma_arc1_family_cv_two_fold_audit.json`
