# Qwen3.8-27B NVFP4 real AIRV8 on GH200 (2026-08-24)

> **Larger-budget follow-up:** The subsequent 65,536-output, 262,144-context
> real AIRV8 run improved this result from 2/5 to **4/5**, with 29/40 exact
> transformed views. See
> `qwen38_27b_nvfp4_real_airv8_max65k_gh200_20260824.md`. The 24k result below
> remains the controlled lower-budget baseline, not the recommended setting.

## Conclusion

The real AIRV8 run scored **2/5 top-1 and 2/5 top-2 exact** on the fixed
ARC-1.5 tasks `task_11`, `task_20`, `task_21`, `task_24`, and `task_34`.
It completed 40 independent transformed model rollouts in **1,368.13 seconds
(22:48.13 wall time)** using eight concurrent vLLM sequences.

This is genuine outer-view AIRV. Each of the eight views transformed every
training input, training output, and test input before an independent model
conversation. Each view had a separate persistent Python session. Predictions
were then inverse-transformed into canonical coordinates and majority-voted.

The two solved tasks showed different augmentation behavior:

- `task_20`: only `rot90` solved, so AIRV recovered a one-view hit.
- `task_34`: identity, `rot90`, `rot270`, and `dmirror` all solved and voted
  4-0 for the exact canonical grid.

Tasks 11, 21, and 24 produced no committed candidate. There were no wrong
committed grids and no disagreements among valid candidates.

## Protocol

- Model: official Unsloth Qwen3.8-27B-NVFP4, served by vLLM 0.27.1 on one
  NVIDIA GH200. Hopper used the Marlin weight-only NVFP4 fallback rather than
  native FP4 compute.
- Eight outer views: identity, `rot90`, `rot180`, `rot270`, `hmirror`,
  `vmirror`, `dmirror`, and `cmirror`.
- Five tasks x eight independent views = 40 model rollouts.
- 131,072-token model context and 24,576 maximum output tokens per model turn.
- 16,384 reasoning budget, up to 12 stateful Python tool rounds, and no forced
  verification retries.
- Sampling: temperature 1.0, top-p 0.95, top-k 20, min-p 0.0, presence
  penalty 0.0, repetition penalty 1.0, request seed 0.
- MTP with two speculative tokens, eight parallel sequences, 32,768 maximum
  batched tokens, prefix caching, Qwen3 tool parser, and Qwen3 reasoning
  parser.
- A 52 GiB KV allocation exposed 1,397,171 KV tokens and 10.66x maximum
  concurrency at the full 131,072-token context.

An initial 49,152-context launch was aborted and excluded from scoring after
vLLM correctly rejected a second tool turn whose existing prompt plus the
new 24,576-token allowance exceeded the server context. Unlike llama.cpp,
vLLM does not silently shrink the requested output allowance. The clean run
was restarted from zero at 131,072 context; it had no HTTP, context, or OOM
errors.

## Results

| Task | AIRV top-1/top-2 | Exact views | Valid candidates | Completion tokens | Summed view time |
|---|---:|---|---:|---:|---:|
| task 11 | miss / miss | none | 0 | 205,681 | 1,981.2 s |
| task 20 | **hit / hit** | rot90 | 1 | 199,007 | 1,895.6 s |
| task 21 | miss / miss | none | 0 | 196,608 | 1,912.7 s |
| task 24 | miss / miss | none | 0 | 236,280 | 2,072.7 s |
| task 34 | **hit / hit** | identity, rot90, rot270, dmirror | 4 | 197,640 | 1,987.2 s |
| **Total** | **2/5 / 2/5** | **5/40 exact views** | **5** | **1,035,216** | **9,849.4 s** |

The run consumed 1,738,000 prompt tokens and 2,773,216 total tokens. Aggregate
completion throughput was 756.7 tokens/s. Mean view duration was 246.2 seconds,
and concurrency compressed 9,849.4 summed view-seconds into 1,368.13 wall
seconds. Peak observed GPU memory was 88,493 MiB versus a 77,203 MiB idle
server allocation.

Only 7/40 views reached a Python tool call, with 46 tool events in total:
`task_11/rot90`, `task_20/rot90`, `task_24/cmirror`, and four task-34 views.
Most misses exhausted the 24,576-token first turn before calling a tool. This
suggests that candidate-production latency, not voting width, is the immediate
bottleneck under this historical AIRV token budget.

## Comparison with the mislabeled validator-width run

The earlier `AIRV8` label was incorrect. That evaluator made one model rollout
per task and merely checked any candidate under eight host-side transforms.
Its corrected name is the validator-8 single-rollout audit.

| Run | Independent model rollouts | Exact | Wall time | Completion tokens | Peak HBM |
|---|---:|---:|---:|---:|---:|
| Validator-8 single-rollout audit | 5 | 3/5 | 2,713.73 s | 407,974 | 34,011 MiB |
| **Real AIRV8** | **40** | **2/5** | **1,368.13 s** | **1,035,216** | **88,493 MiB** |

These are not quality-controlled counterparts: the validator audit used the
inspection harness, 65,536 maximum output tokens, and one serial sequence;
real AIRV8 used the historical nested-AIRV prompt/tool contract, 24,576 maximum
output tokens, and eight parallel sequences. Therefore the table establishes
resource cost and correct semantics, not that AIRV reduced accuracy. Real
AIRV8 used 2.54x as many completion tokens but only 50.4% of the wall time due
to parallel execution.

## Verification and artifacts

The focused evaluator suite passes 16 tests, including an exact round trip for
all eight transforms on rectangular inputs, outputs, and test grids. The saved
result contains five queries with eight `airv_views` each, per-view prompts,
tool traces, raw predictions, inverse-mapped canonical predictions, and voting
diagnostics.

Local artifact root:

`/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_nvfp4_compare_20260824/real_airv8`

Authoritative result:

`nvfp4_ctx131k_max24k_sampling_seed0_real_airv8_fixed5.json`

The invalid 49k-context pilot is retained under `aborted_ctx49k/` for audit and
is not included in the reported score. Server and GPU telemetry are copied to
`remote_logs/`.
