# GH200 to Kaggle L4x4 runtime calibration, first pass

## What can be estimated now

The current Qwen3.8-27B OpenCode workload is served by a single GH200 on Lambda and tensor-parallel four L4s on Kaggle. A device specification ratio is not an end-to-end conversion: Kaggle adds notebook setup, model startup, PCIe tensor-parallel communication, scheduler behavior, and a different KV/cache pressure envelope. The L4 has 24 GB and 300 GB/s memory bandwidth per GPU; GH200 has 96 GB HBM3 and up to 4 TB/s GPU bandwidth. Those figures explain why a raw FLOPS ratio is unsuitable, but are not the conversion factors used below.

| Phase | GH200 observation | Kaggle L4x4 observation | Provisional ratio |
|---|---:|---:|---:|
| Cold model readiness | 289.554 s, first-candidate step3 seed10 | 825.575 s, full120 c16 | 2.851 L4/GH200 |
| Sustained aggregate output | 872.8 tokens/s median in 96 intervals with >=10 running requests, shared-backfill | 417.5 and 418.9 tokens/s with 16 active requests, warm decode | ~2.087 GH200/L4x4 |

These are **unpaired observations from different runs**, not a validated conversion. The GH200 throughput sample has a different active-request distribution; the startup measurements use different container and notebook paths. The 2.087 factor is a scenario input, not a confidence interval or a score/hour forecast. `scripts/project_opencode_l4_runtime.py` computes `L4 startup + (GH200 wall - GH200 startup) * 2.087` for rough planning. It deliberately reports `scenario_only_unpaired_throughput`. A 2,100.5-second GH200 run would project to about 4,606 seconds, but the historical 2,291.7-second L4 original control is stage-timeout-censored on every task and cannot validate or refute that projection.

The actual four-L4 full120 c16 run took 6,955.06 seconds, returned eight tasks, scored 5.6667 official-equivalent points, and had 16 active requests. Its cold startup consumed 825.58 seconds, leaving about 6,129.5 seconds for solver work and teardown. It is an actual L4 throughput anchor, but its task order, long-tail censoring, and score distribution must not be transferred to a 15-task GH200 panel by multiplying one wall-clock number. The later stage70/rescue10 three-hour Kaggle run also has a 6.0/120 host-score receipt; it uses a different policy and is not a hardware calibration pair.

## Required matched calibration

After the DRM step-1,825,000 checkpoint and safe GH200 handoff, run a **label-free fixed 15-task replay** with the exact same model weights, tokenizer, quantization, prompt/tool policy, seed, context/output caps, concurrency, and request order as an existing Kaggle L4x4 run. If the Kaggle run lacks complete per-request traces, prepare a small future L4 diagnostic on Vast or Kaggle only within the user's separate budget preference. Keep query labels host-only. Preserve the original timing and usage artifacts; do not tune a scaling coefficient on scores.

Collect on both systems: cold launch-to-ready; first-request overhead; request start/end and prompt/output token counts; vLLM prompt and generation throughput by 30-second interval; running/waiting requests; KV occupancy/preemption; agent/tool time; task admission/completion and score-time checkpoints. Compare warm output tokens/s at matched running-request buckets (1–2, 4–8, 12–16) and similar prompt lengths. Fit separate startup, prefill, decode, and tool/CPU terms. Use task-event replay with L4 service times and c16 admission to estimate the full120 queue; treat unfinished tasks as right-censored. Validate on a second seed/panel and report median absolute percentage error plus 80% prediction interval. Only then call a factor reliable for this configuration.

An emulator should emulate **service-time distributions and queue admission**, not artificial GPU sleeps. Sleeping on GH200 would preserve neither L4 TP4 scheduling nor KV saturation. We can run the exact solver on GH200 and rescale its request traces, then simulate c16 L4 availability; that allows faster Lambda iteration while retaining a final physical-L4 confirmation gate for promoted changes.

## Sources

- Local GH200 startup audit: `docs/experiments/opencode_rlm27_startup_cost_breakdown_20260910.md`.
- Local GH200 throughput audit: `docs/experiments/opencode_shared_backfill_20260908.md`.
- Local L4 receipts: `eval_out/opencode_kaggle_l4_full_eval_c16_20260909/STARTUP_BREAKDOWN.json`, `LIVE_WARM_DECODE_20260910T0046.json`, `HOST_FINAL_SCORE.json`.
- Censored L4 comparator: `docs/experiments/opencode_l4_original_random15_censoring_receipt_20260908.json`.
- Hardware specifications: NVIDIA L4 product brief and NVIDIA Grace Performance Tuning Guide.
