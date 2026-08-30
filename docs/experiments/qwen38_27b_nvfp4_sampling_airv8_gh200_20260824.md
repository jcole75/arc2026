# Qwen3.8-27B NVFP4 sampling correction and validator-width audit (2026-08-24)

> **Correction:** The runs in this note are not AIRV4 or AIRV8. They contain
> one model rollout per task. The four/eight transforms were only applied by
> the host-side candidate validator. Real AIRV requires an independent model
> rollout for each transformed task, inverse mapping, and cross-view voting.

The subsequent genuine eight-view run is documented in
`qwen38_27b_nvfp4_real_airv8_gh200_20260824.md`. It executed 40 independent
transformed rollouts and scored 2/5 in 1,368.13 seconds. Nothing in the present
note should be cited as an AIRV score.

A larger genuine AIRV8 follow-up at 65,536 output tokens and 262,144 context
then scored **4/5** with 29/40 exact views. See
`qwen38_27b_nvfp4_real_airv8_max65k_gh200_20260824.md`.

## Conclusion

The original NVFP4 result was materially depressed by the evaluator's greedy
decoding setting. Changing the request policy from `temperature=0` to the
Qwen3.8-recommended `temperature=1.0`, `top_p=0.95`, and `top_k=20` recovered
three of the four original NVFP4 failures. The corrected four-transform
validator retry scored
3/4, with exact top-1 recoveries on tasks 20, 24, and 34. Task 21 used tools but
never committed a candidate.

A coherent full-five run with all eight dihedral validator transforms scored 3/5 in
2,713.73 seconds (45:13.73). That is only 82.24 seconds, or 3.1%, slower than
the 2/5 GGUF matched run. It is also 55.25 seconds slower than the FP8 adaptive
two-pass result, which scored the same 3/5. These comparisons match wall time,
not the exact inference protocol: the corrected NVFP4 run used 131,072 context
and 65,536 maximum response tokens.

## Corrected protocol

- Official Unsloth Qwen3.8-27B-NVFP4 checkpoint, revision
  `7d6f8d4d72f56b92b3cdbf22f156b90e1bab0108`.
- vLLM 0.27.1 on one GH200, using the Marlin Hopper weight-only fallback.
- MTP with two speculative tokens, one serial sequence, 8 GiB KV allocation,
  prefix caching, Qwen3 tool parser, and Qwen3 reasoning parser.
- 131,072 context; 65,536 maximum response tokens; 16,384 intermediate
  reasoning budget; no final free-form synthesis; 12 tool rounds.
- Sampling: temperature 1.0, top-p 0.95, top-k 20, min-p 0.0, presence penalty
  0.0, repetition penalty 1.0, fixed request seed 0.
- Validator-4: identity plus 90/180/270-degree rotations, used only to check a
  candidate within one model rollout.
- Validator-8: validator-4 plus horizontal, vertical, diagonal, and
  counter-diagonal mirrors, again within one rollout.

The evaluator now exposes, forwards, prints, and records every sampling field.
A focused payload test verifies that the live request contains the configured
values.

## Results

| Run | Scope | Exact | Completion tokens | Eval time | Completion tok/s | Peak eval HBM |
|---|---:|---:|---:|---:|---:|---:|
| Greedy capacity retry | four prior failures | 0/4 | 168,987 | 863.91 s | 195.6 | 33,325 MiB |
| Corrected sampling, validator-4 | four prior failures | **3/4** | 357,806 | 2,380.65 s | 150.3 | 34,011 MiB |
| Corrected sampling, validator-8 | full five | **3/5** | 407,974 | 2,713.73 s | 150.3 | 34,011 MiB |

Corrected validator-4 task details:

| Task | Result | Completion tokens | Time | Tool calls | Candidate committed |
|---|---:|---:|---:|---:|---:|
| 20 | **hit** | 67,138 | 435.07 s | 7 | yes |
| 21 | miss | 213,496 | 1,449.15 s | 13 | no |
| 24 | **hit** | 24,611 | 157.31 s | 8 | yes |
| 34 | **hit** | 52,561 | 339.07 s | 10 | yes |

Validator-8 full-five task details:

| Task | Result | Completion tokens | Time | Tool calls | Candidate committed |
|---|---:|---:|---:|---:|---:|
| 11 | miss | 50,168 | 326.05 s | 7 | yes |
| 20 | **hit** | 67,138 | 439.20 s | 7 | yes |
| 21 | miss | 213,496 | 1,451.46 s | 13 | no |
| 24 | **hit** | 24,611 | 157.25 s | 8 | yes |
| 34 | **hit** | 52,561 | 339.74 s | 10 | yes |

## Interpretation

The decoder correction eliminated the zero-tool pathology on all four prior
failures. It also reduced aggregate completion throughput from about 195.6 to
150.3 tokens/s because stochastic top-k/top-p sampling lowered MTP acceptance
and the corrected trajectories included many tool round trips. The quality gain
was large enough to outweigh the speed loss.

Validator-8 did not improve the four tasks shared with validator-4. With fixed seed 0, all
four shared traces had identical token counts and outcomes. Task 21 never called
`commit_candidate()`, so additional validation transforms could not affect its
search. The wider views are cheap host-side validation, not independent model
rollouts, and therefore do not themselves consume a meaningful equal-time
budget.

The clean headline for this single-rollout audit is 3/5 in 45:13.73. It is not
an AIRV8 result. An adaptive
policy that retains the original greedy task-11 hit and uses the corrected
validator-4 retry for the other four reaches 4/5, but costs 3,231.59 seconds
(53:51.59) and mixes decoding policies across passes.

## Artifacts

Local root:

`/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_nvfp4_compare_20260824/sampling_fixed`

It contains both result bundles, checkpoints, HTML/session reports, timed run
logs, and copied server/GPU telemetry. The remote copy remains under:

`/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/sampling_fixed`

The NVFP4 server, telemetry sampler, and local SSH tunnel were stopped after
artifact collection. The other GH200's independent W1280 evaluation was not
modified.
