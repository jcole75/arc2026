# Fresh RL preparation while R59 evaluates

Status at 05:24 UTC: CPU preparation is frozen and R60 is queued behind R59;
no new GPU job, training update or native sampling acceptance has occurred.
R59 remains the only GPU workload. Its result must choose whether the optional
second answer belongs in training. See `arc2_fresh_rl_r60_20260924.md` for the
new controller, exact bundle and queued acceptance contract.

The old continuation command is not suitable for this restart: it still builds
the older nonthinking-compaction prompt policy and its capture proxy forces
unfiltered `top_p=1, top_k=-1`. The selected evaluation policy uses default
compaction and `top_p=.95, top_k=20`. Reusing that old runner would silently
change the policy. Use a fresh controller built from the accepted R59 harness,
with explicit presentation and phase settings, rather than resuming R29.

## Prepared components

- `rlvr_policy_capture.py` uses the corrected evaluation proxy's exact sampling,
  thinking and date handling, adds token IDs and processed log probabilities,
  checks the accepted adapter route, and explicitly bounds each completion to
  the 65,536-token gradient window. It requires a serving receipt from the pinned
  vLLM 0.29 image with `processed_logprobs`; masked/forced decoding is rejected.
- `rlvr_serving.py` has a separately selected `selected_029` profile. It uses
  `qwen3_xml`, explicit xhigh and processed log probabilities, retaining namespace
  export and live adapter-effect checks. The existing legacy profile is unchanged.
  Fresh training should serve the BF16 base without speculative decoding so the
  trainer can replay that backend. This is a declared training-backend difference
  from the NVFP4/MTP evaluation server, not an assertion of backend equivalence.
- `rlvr_sampling.py` replays top-k followed by top-p with the pinned sampler's
  ascending cumulative-tail rule, including boundary ties. The updater uses
  these processed action probabilities. The frozen base reference remains its
  unfiltered distribution. Captured actions outside replay support fail closed;
  no invented finite likelihood substitutes for them.
- `rlvr_core.load_capture` binds the actual request sampling to the capture's
  logprob mode. A filtered request carrying raw logprobs is rejected. Legacy
  unfiltered captures remain readable. Controlled interruptions include nested
  second-phase stage receipts; isolation also checks the second phase.

Seventy-three focused tests passed: sampling probabilities and gradients,
capture/route/identity rejection, exact capture parsing, second-phase interruption
and isolation, legacy replay, serving namespace/effect checks, native proxy,
trainer guards and existing second-answer integration.

## CPU evidence

Evidence directory:
`/media/jcole75/8T/arc2026-runs/arc2_fresh_rl_preflight_20260924`.

`SAMPLING_CPU_PARITY.json` compares local replay to the actual
`apply_top_k_top_p_pytorch` function extracted from the pinned running image,
using random logits and tied boundaries. All 629 retained action comparisons
passed with maximum absolute error 4.77e-7. This is CPU function parity, not live
GPU backend or processed-logprob acceptance. The upstream source is retained
with SHA256 `60d816d829797436240bada454dd66d6ab583522656e5db5d6ed3342c109eefc`.

`PRISTINE_IDENTITY.json` rechecks the original setup's step-zero adapter:
SHA256 `5f40b85194af16becc2913b7751b0ef8d62cf6ce0eacaf7dfbf4ae946452a033`.
All 992 F32 tensors are finite and every B tensor is zero. It has no trained
effect and requires a new optimizer. None of R29's updated weights or optimizer
is the initial state for fresh RL.

## Required next integration and acceptance

The queued R60 bounded fresh controller and frozen bundle use R59's immutable
`harness/`, plus the narrowly reviewed RL modules. Include the new sampling and
capture modules with the namespace exporter. Build rollout commands through
`rlvr_eval_policy.evaluation_command`, select external boards, and bind the
second-phase choice to R59's accepted final evidence. Preserve the date pin and
actual initial-prompt checks. The existing continuation command must not be
dispatched unchanged.

The controller must independently host-verify both solver sources when a second
phase executes, capture and replay both phases including controlled prefixes,
and preserve all invalid/skipped group diagnostics. Reward shaping can remain
based on first-phase host training metrics, while exact query rewards use the
preserved two-slot final submission and token cost includes both phases.

Before more than one update, require a fresh native solver and exact-token gate,
full-action 65,536-capable connected FP32 segmented Torch gradients, numerical
backend replay acceptance, a finite nonzero update, then a new server with a
positive live adapter effect and stable base controls. Run another real native
generation using that updated adapter. A last-update receipt without that next
generation is insufficient. At most eight pilot updates precede fresh matched
holdout30 evaluation. The CPU evidence here does not satisfy those GPU gates.
