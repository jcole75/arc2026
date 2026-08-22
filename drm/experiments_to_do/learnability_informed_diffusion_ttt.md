# Learnability-informed diffusion TTT for DRM

## Status (2026-08-09)

Implemented and queued behind the existing GH200 UDM+DiPOD quadrature arm. The
first experiment is a three-arm, compute-matched ARC-AGI-2 holdout-30 screen at
TTT checkpoints 500, 1,000, and 2,000 with AIRV-32. It uses the 1.6M-step
width-2048 checkpoint, Adam-Atan2 at constant `1e-4` after 400 warmup updates,
TTT batch 12, and complete online dihedral/color/translation augmentation.

The launcher is
`DenoisingRecursionModels/scripts/run_gh200_w2048_lift_inspired_ttt.sh`; its
terminal marker is `LIFT_INSPIRED_TTT_COMPLETE`. The queue monitor is
`DenoisingRecursionModels/scripts/monitor_w2048_lift_inspired_ttt_queue.sh`.
The isolated GH200 checkout is
`/lambda/nfs/east-3/arc2026-drm/repo_w2048_lift_inspired_ttt_20260809`.
Persistent sessions `drm_w2048_lift_inspired_ttt_20260809` and
`monitor_drm_w2048_lift_inspired_ttt_20260809` are live; the launcher is
currently waiting on `UDM_DIPOD_QUADRATURE_RL_COMPLETE`. Local validation is
`69 passed` plus clean `bash -n` and ShellCheck. The isolated remote checkout
passes all five direct learnability tests and Hydra composition. Local and
remote hashes match for `pretrain.py`, `models/losses.py`,
`models/recursive_reasoning/rm.py`, and the launcher.

## Motivation and source

[Learnability-Informed Fine-Tuning of Diffusion Language Models
(LIFT)](https://arxiv.org/abs/2605.22939) reports that token difficulty should
be matched to available context: easy/high-confidence tokens are useful at
high noise, while hard/low-confidence tokens should be trained at low noise,
where the model has enough context to learn them. The authors' released code is
at [divelab/LIFT](https://github.com/divelab/LIFT).

Exact LIFT samples a target time `t` and an extra corruption amount `rho`, runs
a stopped-gradient confidence pass on the more heavily masked `t+rho` view,
selects approximately `t * valid_tokens`, reveals rejected masked tokens, and
runs a second gradient pass at the resulting lower-noise view. LIFT-3 chooses
among random, easy, and hard selection using weights `3t(1-t)`, `t`, and
`1-t`; this yields hard selection at low noise, random selection in the middle,
and easy selection at high noise.

## Why the first DRM experiment is explicitly an approximation

DRM samples and embeds its output diffusion state inside `diffusion_state()`.
A literal LIFT port would require a first recurrent confidence pass, rebuilding
the recurrent state after revealing rejected cells, and a second recurrent
gradient pass. That roughly doubles expensive recurrent compute and changes
more than the selection policy in the first test.

The implemented `learnability_loss_mode=lift3` instead keeps DRM's sampled
state fixed and selects the primary supervised-cell mask from stopped-gradient
gold-token confidence:

- `k = round(t * valid_output_cells)`, with at least one cell for a nonempty
  output;
- low noise: select the `k` lowest-confidence cells;
- middle noise: select `k` cells from an exact-resume random ranking;
- high noise: select the `k` highest-confidence cells.

This is named **LIFT-inspired one-pass selection**, not LIFT. It does not claim
the paper's exact objective or estimator.

## Required controls

The primary comparison is not against dense TTT alone. Sparse supervision can
change optimization even without confidence information, so the experiment
contains:

1. `dense`: historical loss on every valid output cell;
2. `random_matched`: exactly the same per-example `k` as treatment, selected
   from a deterministic random ranking;
3. `lift3`: confidence/time selection with the same `k`.

All arms share source SHA, examples and ordering, dynamic augmentations,
optimizer, LR schedule, batch size, update count, checkpoint horizons, and
evaluation suite. The selection generator is isolated from global RNG, so it
does not perturb data augmentation, diffusion masks, or model randomness.
Selection operates only on support labels available during TTT and is disabled
during evaluation.

Primary ranking is ARC-2 holdout-30 pass@2, then pass@1, pass@5, and cell
accuracy. A useful result requires `lift3` to beat `random_matched`, ideally at
more than one horizon. Beating only `dense` is insufficient evidence for the
confidence curriculum.

## Follow-ups

- If the one-pass treatment beats matched random, implement exact two-pass
  `t+rho` LIFT and measure gain per unit of wall-clock compute.
- Compare LIFT-2 (hard/easy only) with LIFT-3; ARC cells have only ten color
  classes, so confidence and spatial role are more informative than global
  token frequency.
- Test a structure-aware difficulty score combining gold confidence with
  boundary/change-map uncertainty, but only after the confidence-only causal
  comparison.
- Promote only a replicated winner to full ARC-1.5 hard100 and full ARC-AGI-2
  evaluation; do not spend full-suite compute on all exploratory variants.
