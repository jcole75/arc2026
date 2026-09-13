# Swift versus base Qwen3.8-27B: full GH200 OpenCode screen

This experiment asks whether `ukisai/Swift-Qwen3.8-27B-GGUF` produces useful OpenCode ARC programs sooner than base Qwen3.8-27B on the GH200. The previous four-task, c2, 20-minute pilot was too small to decide this. Both new arms are full 30-task, 43-query runs with continuous admission at c16. The matched base arm is staged to dispatch only after Swift has a valid terminal receipt and its owned GPU units have stopped. Neither arm accesses query labels; scoring occurs on the workstation from consistent saved submission and record checkpoints.

## Frozen protocol

- Panel: `disjoint_public_eval30_seed20260912`, challenge SHA-256 `c7a1b2cf1fd892f1005de789a5e36a2e902f3314cb886fb37f2400b3fc8e14f2`, 30 ARC-2 public-evaluation task groups and 43 query outputs. This is a previously exposed diagnostic panel, not independent confirmation. Nine task IDs overlap the fixed NVARC holdout30; this comparison is only a Swift/base OpenCode screen.
- Same frozen OpenCode/RLM runner code, prompt-only query inputs, visible-SJF order, seed `20260910`, xhigh thinking, training-only REPL verification, 65,536 context per slot, 32,768 output limit, c16, one attempt, no individual task timeout.
- Same native GH200 llama.cpp server binary, OpenCode ARM binary, Q8 KV, 8,192 batch, 512 microbatch, 16 slots with at least 65,536 context each, no speculative decoding, same sampling parameters, and a 3,600-second startup-inclusive external clock per arm. Server readiness, actual slot context, peak memory, tokens, errors and cleanup are recorded.
- Swift GGUF Q4_K_M revision `b12fc8f44af7bdf31a3c3309891acb345d3106a2`, SHA-256 `ad5811e291431bd0de1cec0c4004a5eac98daee9850882edac69a823209e88ab`. Base GGUF UD-Q4_K_XL SHA-256 `bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372`. Different quantization layouts make this a deployment comparison, not a clean adapter ablation.
- Primary decision measures: exact top-1/top-2 query hits versus time, completed task groups versus time, generated and prompt tokens per completed task and overall, time to first correct output, startup and decode/prefill throughput. Host-side score counts unfinished tasks as zero at the global cutoff and records censoring explicitly.

Swift run ID: `qwen38_swift_gh200_opencode_n30_c16_hour_20260913_v1`. Base run ID: `qwen38_base_gh200_opencode_n30_c16_hour_20260913_v1`. Prepared bundles and immutable plans live under `/media/jcole75/8T/arc2026-runs/`; remote runs under `/lambda/nfs/east-3/arc2026-drm/runs/`; host-only score mirrors under `eval_out/`. The dashboard shows live status and official-equivalent output-weighted score. These GH200 runs cannot establish four-L4 Kaggle runtime without physical calibration.

Promotion requires a material score-time or solves/hour benefit with retained accuracy, then a frozen independent panel and a complete-entry comparison against the protected primary. No such result is claimed at dispatch.
