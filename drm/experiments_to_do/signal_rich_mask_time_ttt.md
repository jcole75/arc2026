# Signal-rich mask-time sampling for DRM TTT

## Motivation

Huang and Mirzasoleiman, [*Tuning the Implicit Regularizer of Masked
Diffusion Language Models*](https://arxiv.org/abs/2601.22450), argue that
uniformly sampling the complete forward diffusion clock can waste updates at
low-signal extremes. Their 50M language-model screen favors narrow middle
windows around `t=0.5`, and their 8B discriminative experiments use
`t in [0.45, 0.55]`. The paper also reports the opposite lesson for generative
reasoning: GSM8K and MATH improve as the interval includes more high-noise
states, with `t in [0.5, 1.0]` their best reported generative arm.

ARC is a generative reconstruction problem. We should therefore not copy only
the headline middle window. The prespecified DRM screen compares:

- `uniform`: `t in [0.0, 1.0]`, the historical objective;
- `middle`: `t in [0.45, 0.55]`, the paper's signal-rich recognition arm;
- `high`: `t in [0.5, 1.0]`, the paper's generative-reasoning arm.

This is a TTT objective-distribution experiment, not an RL algorithm. It is
relevant to the RL program because every post-TTT RL comparison depends on the
quality and candidate coverage of its adapted source. A successful high-noise
TTT source can later receive the established paired RL treatment.

## Implementation

`RecursiveReasoningConfig` now has two backward-compatible training-only
fields:

```text
diffusion_training_timestep_min_fraction = 0.0
diffusion_training_timestep_max_fraction = 1.0
```

The defaults reproduce the historical `torch.randint(0, T, ...)` draw exactly.
The interval affects only randomly sampled forward-process training states; it
does not change DRM reverse-process inference. Training logs now expose both
the realized timestep fraction and realized mask ratio. Externally injected
training states are also logged, but deliberately retain their explicit
timestep rather than being silently clipped to the configured interval.

Direct tests cover historical RNG equivalence, interval bounds, invalid
windows, and metric exposure.

## Prespecified experiment

Launcher:
`drm/DenoisingRecursionModels/scripts/run_gh200_w2048_signal_rich_ttt.sh`

Source and controls:

- identical width-2048 step-1.6M checkpoint for every arm;
- full ARC1.5 hard100 plus full ARC-AGI-2 suite;
- TTT uses only 758 official support rows;
- batch 16, Adam-Atan2, flat `3e-5`, 400-step warmup;
- fresh dynamic online dihedral, color, and translation augmentation;
- AIRV-32 with random remasking, identical seed and inference batch;
- query labels are absent from TTT.

All three arms train to 625 steps (10,000 support-example exposures) and are
evaluated. Independently of those results, `uniform` and `high` continue to
3,500 and 6,250 steps; at batch 16 the final point is exactly 100,000 support
examples. The `middle` arm is not promoted from the short screen, preventing
adaptive reuse of full-suite query labels for arm selection.

The summarizer validates the complete 100-task ARC1.5 and 120-task/172-query
ARC2 candidate diagnostics, reproduces pass@1/2/5/10/max, and emits paired
whole-task bootstrap intervals for middle-minus-uniform at 625 and
high-minus-uniform at every common checkpoint.

## Queue status

The launcher is staged behind both the current serialized RL terminal marker
and the conjoint-by-RL factorial terminal marker. It then confirms the GH200 is
idle before starting. This avoids racing the already authorized full conjoint
evaluation and post-conjoint RL queue while ensuring the new experiment is a
durable successor rather than an untracked idea.

The persistent runner is `drm_w2048_signal_rich_ttt_20260810`; independent
watchdog session `monitor_drm_w2048_signal_rich_ttt_20260810` relaunches it
after a nonterminal failure and exits only after `SIGNAL_RICH_TTT_COMPLETE`.

The first decision is whether high-noise sampling improves exact candidate
rank/coverage at matched exposure. Cell accuracy is diagnostic and shape
accuracy is a secondary check; neither can override worse exact pass@1/pass@2.
If high-noise TTT wins, the next causal experiment is identical generalized
GRPO from the matched uniform and high-noise 6,250-step sources.
