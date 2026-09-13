# First matched GH200 to four-L4 OpenCode calibration, September 13

The valid physical four-L4 Kaggle version-7 diagnostic and the GH200 c8 run used the same frozen ARC-2 public-evaluation 30-task order, 40-query denominator, Qwen3.8-27B NVFP4 weights, 262,144-token context setting, 32,768-token output cap, seed, and RLM/OpenCode solver policy. Both continuously admitted a new task when a slot freed. This is one paired **end-to-end policy** observation; its served runtime and sandbox transports differ. The comparison is reproducibly assembled without opening query labels by `scripts/analyze_opencode_gh200_l4_matched_c8_20260913.py`, with numerical receipt `opencode_gh200_l4_matched_c8_calibration_20260913.json`.

| Measured component | GH200 c8 | Physical L4x4 c8 |
| --- | ---: | ---: |
| Cold launch to solver | 290.1 s | 827.6 s |
| Startup-inclusive charged wall | 3,603.1 s | 3,359.8 s |
| Inference phase available | about 3,313 s | 2,472 s |
| Completed task groups / 30 | 12 | 3 |
| Official-equivalent top-2 hits / 40 queries | 7 (17.5%) | 1 (2.5%) |
| Captured HTTP requests with final usage | 513 / 550 | 84 / 98 |
| Captured prompt + completion tokens | 43.05 million | 2.54 million |
| Median completed HTTP request duration | 8.9 s | 29.4 s |
| 90th-percentile completed HTTP request duration | 121.5 s | 605.8 s |

The L4 cold-start multiple was **2.85x**. Only three task groups completed on both systems; their L4/GH200 task-time ratios were **1.47x, 2.06x, and 3.37x**, median **2.06x**. One of those tasks passed visible training verification only on L4, showing that identical seeds do not force identical trajectories across different serving stacks. The 7-to-1 score ratio is therefore **not** a hardware conversion factor. Request-duration distributions are also not matched requests; prompt lengths and tool histories diverged. The captured token totals are lower bounds on complete-request usage and include some preflight work, not a per-item bill or comparable amount of work.

The four-L4 service uses tensor parallelism, 8 GiB KV cache per GPU, an 8,192-token maximum batch and PRoot transport. The GH200 service uses one GPU, a larger KV allotment, a 32,768-token maximum batch and bubblewrap. These differences are part of the real Kaggle configuration. They prevent attributing the full observed gap to GPU silicon alone. The Kaggle `score_curve.json` mistakenly calls the task-denominator value `1/30` an `official_top2_rate`; the independently scored official-query equivalent is **1/40**.

This first physical test is strong evidence that the current c8 27B RLM policy yields too few *saved solves per hour* on four L4s. It is not sufficient to give a reliable runtime or score projection for c12/c16, a second task panel, or a changed solver. A subsequent conversion should compare stage- and request-level matched traces at c8/c12/c16 and validate the resulting prediction on a separate panel; until then, dashboard projections must remain labeled uncalibrated. A materially cheaper solver or model is a more promising route than treating task completion as the objective.

Source receipts: GH200 `eval_out/opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912/live_score/OFFICIAL_QUERY_SCORE.json` and the archived `text/` tree under `/media/jcole75/8T/arc2026-runs/opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912/`; L4 `eval_out/opencode_kaggle_l4x4_matched_c8_eval30_hour_v7_20260912/` and the immutable `/media/jcole75/8T/arc2026-runs/opencode-l4-v7-20260912/submission_artifacts.tar.gz`.
