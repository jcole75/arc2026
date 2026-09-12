# GH200 to Kaggle L4x4 runtime calibration, first pass

## What can be estimated now

The current Qwen3.8-27B OpenCode workload is served by a single GH200 on Lambda and tensor-parallel four L4s on Kaggle. A device specification ratio is not an end-to-end conversion: Kaggle adds notebook setup, model startup, PCIe tensor-parallel communication, scheduler behavior, and a different KV/cache pressure envelope. The L4 has 24 GB and 300 GB/s memory bandwidth per GPU; GH200 has 96 GB HBM3 and up to 4 TB/s GPU bandwidth. Those figures explain why a raw FLOPS ratio is unsuitable, but are not the conversion factors used below.

## September 12 matched request replay (Vast four L4s, not Kaggle)

We replayed the **same 16 label-free archived OpenCode request bodies** (183,123 total prompt tokens) against Qwen3.8-27B NVFP4 on a single GH200 and a TP4 Vast L4x4 server. Both served model ID `qwen38-nvfp4`, context 262144, max sequences 16, MTP2, and a 768-token per-request output cap. The GH200 server used its existing warm Docker cache; each L4 rental had a fresh server start, with an on-disk compilation cache after the first rental. Each concurrency level sent the same 16 requests, not 16 new tasks. Every request returned without HTTP errors; generated output-token totals varied by system and level.

| Order | c | GH200 wall (s) | L4x4 wall (s) | L4/GH wall | GH output tokens | L4 output tokens |
|---|---:|---:|---:|---:|---:|---:|
| 8→12→16 | 8 | 28.198 | 170.205 | 6.04 | 9,850 | 8,760 |
| 8→12→16 | 12 | 13.774 | 71.457 | 5.19 | 9,354 | 9,243 |
| 8→12→16 | 16 | 11.801 | 69.163 | 5.86 | 7,585 | 9,326 |
| 16→12→8 | 16 | 12.031 | 153.554 | 12.76* | 8,006 | 9,167 |
| 16→12→8 | 12 | 12.047 | 67.871 | 5.63 | 5,936 | 8,703 |
| 16→12→8 | 8 | 16.534 | 75.888 | 4.59 | 9,521 | 8,768 |

*The reverse-order c16 request batch was cold on L4 but warm on GH200, so 12.76 is **not a hardware conversion factor**. The warm-request wall ratios span roughly 4.6–5.9, conditional on these request lengths/output caps and their differing generated lengths. The warm c16 aggregate output-rate ratio is 642.723/134.84 = 4.77; it is not a clean decode-only ratio because prefill and request setup are inside each batch wall. These are useful planning anchors, not a calibrated full OpenCode runtime or score prediction.

The order reversal exposes the cache confound: L4 c8 took 170.2 seconds when first and 75.9 seconds when last; c16 took 153.6 seconds when first and 69.2 seconds when last. Thus the dramatic first sweep's c8→c16 gain is mostly warm-cache reuse. At the warm end c12 was 67.9–71.5 seconds and c16 69.2 seconds, too close to declare an optimal solver concurrency. Cold c16 was modestly faster than cold c8 on this fixed request batch, with no evidence yet about full 120-task score per hour.

The two Vast rentals were stopped after complete archives; exact provider state was `exited/stopped`. The first failed start (API 429 race) and one reverse-order workspace preflight failure were separately stopped and never produced benchmark numbers. The launcher now paces Vast API calls, cancels queued starts even after ambiguous responses, verifies stopped desired and actual state, probes both SSH port representations, and uses a unique remote workspace per run.

Evidence: `/media/jcole75/8T/arc2026-runs/opencode_l4_concurrency_replay_20260912_run3/` and `/media/jcole75/8T/arc2026-runs/opencode_l4_concurrency_replay_20260912_run5_reverse/`, including per-request JSON, both GH200 result copies, server logs, source request hashes, lifecycle receipts, and STOP.json. No task transformations were executed or scored. A real c8/c12/c16 OpenCode solve-rate sweep remains outstanding.

### Physical OpenCode c8 dispatch attempt at 20:35 UTC

The label-free, frozen 30-task/40-output c8 transport bundle under `/media/jcole75/8T/arc2026-runs/opencode_rlm30_c8_l4_prepared_20260912/bundle` passed its manifest, exact challenge digest, adapted-runner CLI, and dry-run checks. The proposed four-L4 lifecycle was limited to 3,300 seconds including startup, a 300-second archive/stop reserve, and a $1.28 compute reserve. The fresh Vast guard projected $4.84 for the provider's UTC-day charges plus this compute and the verified retained disk's future storage. That charge accounting is not proven to equal a Chicago local day.

The authorized dispatch `opencode_rlm30_c8_l4_vast_20260912_retry4` produced **no inference**: Vast immediately rejected the retained instance's start with `resources_unavailable`. The launcher canceled Vast's queued start; its [final receipt](</media/jcole75/8T/arc2026-runs/opencode_rlm30_c8_l4_vast_20260912_retry4/FINAL_RECEIPT.json>) records 2.66 seconds and failure. A separate exact-ID provider lookup verified instance `50192591` remained `exited/stopped`. A read-only offer search for verified, currently rentable four-L4 hosts returned zero even after lowering the disk threshold to 60 GB. This is a capacity failure, not a solver score or L4 runtime measurement. Retry only after a fresh capacity and budget check; do not count this attempt in a hardware calibration ratio.

| Phase | GH200 observation | Kaggle L4x4 observation | Provisional ratio |
|---|---:|---:|---:|
| Cold model readiness | 289.554 s, first-candidate step3 seed10 | 825.575 s, full120 c16 | 2.851 L4/GH200 |
| Sustained aggregate output | 872.8 tokens/s median in 96 intervals with >=10 running requests, shared-backfill | 417.5 and 418.9 tokens/s with 16 active requests, warm decode | ~2.087 GH200/L4x4 |

These older observations are **unpaired measurements from different runs**, not a validated conversion. Their 2.087 ratio is superseded for the matched request-replay envelope above. The GH200 throughput sample has a different active-request distribution; the startup measurements use different container and notebook paths. `scripts/project_opencode_l4_runtime.py` now defaults to the matched warm c16 output-rate observations (4.77), still labels any full-run projection as a scenario, and is not a score/hour forecast. The historical 2,291.7-second L4 original control is stage-timeout-censored on every task and cannot validate or refute a full-run projection.

The actual four-L4 full120 c16 run took 6,955.06 seconds, returned eight tasks, and scored **7/172 test outputs (4.07%) top-2** in its visible public-evaluation host receipt. Its older `5.6667/120` number is a task-macro diagnostic, not the Kaggle metric. It had 16 active requests. Its cold startup consumed 825.58 seconds, leaving about 6,129.5 seconds for solver work and teardown. It is an actual L4 throughput anchor, but its task order, long-tail censoring, and score distribution must not be transferred to a 15-task GH200 panel by multiplying one wall-clock number. The later stage70/rescue10 three-hour Kaggle run returned 33 tasks but also scored **7/172 top-2** in its visible host receipt (`6.0/120` task-macro). It uses a different policy and is not a hardware calibration pair. Neither visible receipt is a scored hidden-rerun leaderboard result.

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
