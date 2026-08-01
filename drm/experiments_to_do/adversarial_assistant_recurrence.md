# Adversarial–Assistant Recurrence

Status: accepted as a bounded falsification experiment; an unconstrained
adversarial Transformer layer is rejected.

## Decision

The literal version—one full Transformer tries to make the answer worse and
another full Transformer tries to repair it—is not a good next architecture.
It reallocates the matched 30-layer-call budget away from reasoning, creates an
unstable simultaneous min–max problem, and gives the adversarial layer no
principled role at inference.

A narrower version is technically sound and directly tests the hypothesis that
training and inference should use different recurrence:

- a small, bounded adversarial module perturbs the recurrent scratchpad during
  training only;
- a small assistant module learns to repair the perturbed state and remains
  active at inference; and
- the dense shared Transformer and the observed-only edit prior remain intact.

Call this **Adversarial–Assistant Recurrence (AAR)**. It is lower priority than
the already staged literal-reversal and PTRM-style trajectory experiments, but
it is a legitimate follow-up rather than a role-labeling gimmick.

## Why the scope is narrow

Existing ARC evidence argues against a generic proposer/critic stack:

- role-separated fusion lost to its summed dense control;
- routed critics did not reliably transfer to disjoint tasks;
- the earlier free-form predictive corrector learned a large correction while
  prediction error and downstream quality worsened; and
- the observed-only edit prior is the repeatable positive mechanism.

The design must therefore preserve the dense path, constrain the challenge,
start as an exact no-op, and expose whether robustness comes from the
adversary, the assistant's extra capacity, or their interaction.

## AAR mechanism

Keep the width-1,024 shared two-layer recurrent block, `C=4`, `H=3`, and the
observed-only edit prior unchanged. The physical Transformer budget remains:

`3 * (4 THINK * 2 layers + 1 WRITE * 2 layers) = 30 calls/core`.

For each gradient-window THINK update:

1. Let `h` be the current scratchpad state.
2. On grid tokens only, form a bounded perturbation:

   `raw = Up_adv(GELU(Down_adv(RMSNorm(stopgrad(h_grid)))))`

   `delta = epsilon * stopgrad(RMS(h_grid)) * raw / RMS(raw)`.

3. With attack probability `p=0.5`, run the ordinary shared block on
   `h + GRL(delta, lambda)`; otherwise run it on clean `h`.
4. Apply a zero-initialized assistant residual after the block:

   `h_next = h_block + Up_ast(GELU(Down_ast(RMSNorm(h_block))))`.

`GRL` is identity in the forward pass and reverses only the gradient entering
the adversary. The adversary input is detached, so it cannot update the dense
path through its input. A single task loss then trains the base and assistant
to minimize loss while the adversary learns a bounded direction that increases
it. No target or query label is an input to either module.

The adversary is active only when all of the following hold:

- training mode;
- gradients enabled;
- a THINK update in the final gradient window; and
- the matched Bernoulli attack draw is active.

It is disabled during warm-up recurrence, WRITE/decode, and all evaluation.
The assistant remains active at evaluation. Thus the intended deployment path
is explicitly different from the training path.

Initial settings:

- adversary rank 64;
- assistant rank 64;
- both output projections zero initialized;
- `epsilon` ramp from 0 to `0.05` latent RMS during the first 250 steps;
- gradient-reversal weight ramp from 0 to `0.25` over the same interval; and
- attack probability `0.5`.

Do not begin with unbounded deltas, separate adversaries per layer, multiple
inner PGD steps, a scalar self-critic, or inference-time gradient ascent.

## Companion innovation-assistant variant

A more support-grounded, less adversarial companion is worth retaining because
it is probably more likely to work:

1. predict the embedding or token distribution of observed input cells from
   the current recurrent state;
2. compute a continuous masked innovation between the prediction and the
   observed value; and
3. inject that innovation through the same zero-initialized assistant
   residual.

Never subtract discrete color IDs. Mask the innovation strictly to observed
input cells. A reconstruction-only control distinguishes useful feedback from
auxiliary regularization. This is the constrained version of predictive
correction that the earlier free-form mechanism did not test.

## Compute-matched screen

Use the pinned width-1,024 step-20,000 source, Muon hidden LR `.002`,
auxiliary Adam LR `1e-4`, seed 0, detached halt gradients, and live+EMA
AIRV-32.

| Arm | Adversary | Assistant | Purpose |
| --- | --- | --- | --- |
| shared+edit | none | none | existing best dense-prior control |
| assistant-only | none | rank 128 | equal-adapter-capacity control |
| attack-only | rank 128 | none | train-only robustness control |
| AAR | rank 64 | rank 64 | adversary/assistant interaction |
| innovation-assistant | none | rank 64 plus observed predictor | support-grounded error feedback |
| reconstruction-only | none | observed predictor, no feedback | auxiliary-loss control |

First prove bitwise step-zero equality for every zero-gated arm. Speed-sweep a
common safe batch with at least 10% VRAM headroom. Every arm retains 30
physical Transformer calls/core; if measured wall time differs by more than
3%, extend the control to the matched wall time.

Screen on `arc1_easy24_aug32` through exact-resume steps 250 and 1,000.
Promote at most AAR and one innovation arm to disjoint
`arc1_easy_next24_aug32` steps 1,000 and 4,000.

An arm promotes only if, at step 1,000:

- neither live/EMA pass@1 nor pass@2 regresses against shared+edit;
- at least two of the following improve:
  - pass@1 + pass@2 + pass@32 by at least two solved-task equivalents,
  - valid-cell accuracy by at least `0.005`, or
  - LM loss by at least `0.05`;
- its candidate pool contains at least one correct pass@32 task absent from
  the shared+edit pool; and
- measured step time is within 3%, or a wall-clock control has been completed.

Report perturbation RMS, assistant correction RMS, attack fraction,
wrong-to-right versus right-to-wrong cell changes, correct-answer overlap,
vote/Q/oracle pass@1/pass@2/pass@32, and the selector-to-oracle gap.

For an optional per-cell error-localizer, require useful localization before
using it as a controller: report AUROC, average precision, and calibration.
A scalar confidence head is not sufficient evidence.

## Scheduling

Status: the six-arm easy24 screen completed in the valid immutable repair root
`/lambda/nfs/east-3/arc2026-drm/runs/adversarial_assistant_recurrence_w1024_20260730_repair2`.
It produced a negative promotion decision. Attack-only's favorable step-1,000
smooth metrics did not persist as a robust exact-answer advantage through
step 4,000; full AAR, assistant-only, innovation feedback, and
reconstruction-only also did not clear the preregistered gate. Do not rerun
this screen without a new hypothesis.

The first root remains a preserved preflight failure caused by the GH200 image
lacking `rg`; repair1 remains a preserved later orchestration failure. A
2026-07-31 audit caught and canceled a proposed duplicate while it was still a
GPU-idle waiter. It launched zero training steps.

One planned stage had never run: the independent ARC 1.5 hard10 replication
of shared+edit versus attack-only. It is now isolated under
`/lambda/nfs/east-3/arc2026-drm/repo_aar_arc15_replication_20260731`, writes
`/lambda/nfs/east-3/arc2026-drm/runs/aar_attack_arc15_hard10_replication_w1024_20260731`,
and is queued as `aar_arc15_replication_after_elastic`. It evaluates live+EMA
AIRV-300 at exact-resume steps 1,000 and 4,000 and evaluates an explicit
wall-clock-matched extension when the two arms differ by more than 3%.

Current order:

`training_perturbation_factorial -> itemwise_ttt_after_perturbation -> elastic_dense_anytime_after_itemwise -> aar_arc15_replication_after_elastic -> w1280_resume_after_elastic_anytime`.

The protected width-1,280 continuation remains at the validated
optimizer-bearing step 575,000 with its original source, architecture, data,
batch 128, optimizer lineage, and 1,600,000-step target.

## Relevant primary precedents

- PredNet: <https://arxiv.org/abs/1605.08104>
- Error-Guided Correction Model: <https://arxiv.org/abs/2301.06323>
- Error localization versus correction:
  <https://arxiv.org/abs/2311.08516>
- SMART adversarial representation regularization:
  <https://arxiv.org/abs/1911.03437>
- Probabilistic Tiny Recursive Model:
  <https://arxiv.org/abs/2605.19943>
