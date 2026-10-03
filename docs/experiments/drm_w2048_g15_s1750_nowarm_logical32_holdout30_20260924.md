# W2048 step-1.8M group-15, 1,750-step no-warmup local run

Status: **complete and independently verified**. The run scored **7/50 exact top-two outputs** on the ARC-2 holdout30 development panel, tying the prior group-15, 2,000-step/warmup286 run. It tested 1,750 optimizer steps per cohort with **zero LR warmup**, retaining the same checkpoint, challenge panel, seed, group size, logical batch 32, Adam-Atan2 `6e-5` cosine decay to `6e-6`, weight decay 0.1, EMA 0.999, training augmentations, deterministic Flash SDPA, and AIRV-32.

The local RTX 3090 cannot fit native physical batch 32, so each logical batch 32 is sliced into four microbatches of 8. There are two independent 15-task cohorts and 3,500 total optimizer updates. This matches the total update count of the historical group-30 3,500-step run, though it changes the cohort partition and per-task exposure; it is not an isolated warmup or group-size ablation against that run. Compared with group-15/2,000/warmup286, both step count and warmup change.

The challenge SHA-256 is `5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c`; the source checkpoint SHA-256 is `753e0d70c7f58b687fd7b92da6abdc1802cb952875c90b465ef622a9072b3825`. The solver receives only `suite/challenges.json`, which has no test outputs; real solutions remain outside the run and are used only for host-side scoring after inference. This panel was used in earlier development and is not an untouched holdout or Kaggle score.

Launcher: `/home/jcole75/arc2026/drm/DenoisingRecursionModels/scripts/run_local_w2048_step1800k_g15_s1750_nowarm_logical32_holdout30_20260924.sh`. Artifacts: `/media/jcole75/8T/arc2026-runs/drm_w2048_step1800k_g15_s1750_nowarm_logical32_m8a4_airv32_holdout30_20260924`.

Both independent 15-task cohorts completed exactly 1,750 optimizer steps and saved final adapted checkpoints. Finetune reports verify microbatch 8 × accumulation 4, 56,000 examples/cohort, zero warmup, cosine LR, and EMA 0.999. AIRV-32 processed all 50 outputs in 1,650 views. Both TTT and AIRV manifests record `query_labels_available=false`; the solver had only challenges. The final submission covers 30 tasks and 50 outputs, with no missing or fallback tasks. `STEP_BUDGET_VALIDATED` and `COMPLETE` are present.

One raw `attempt_1` was empty for `f560132c` query 0. The runner copied its valid `attempt_2` into that slot. The copied prediction is 10 × 10 while the real target is 15 × 15, so the repair did not change the exact score. The historical raw group-30 submissions also contain an empty attempt for that query; independent comparison counted it as incorrect rather than treating it as a valid grid.

| Setting on the same 30-task/50-output panel | Top-1 exact | Top-2 exact | Fully solved tasks | Mean strict query-pixel accuracy |
| --- | ---: | ---: | ---: | ---: |
| Group 15, 1,750/cohort, no warmup, logical batch 32, AIRV-32 | **7/50** | **7/50** | 3/30 | 0.7629 |
| Group 15, 2,000/cohort, 286 warmup, logical batch 32, AIRV-32 | 7/50 | 7/50 | 3/30 | 0.7663 |
| Group 30, 3,500, native batch 32, AIRV-32 | 8/50 | **9/50** | 4/30 | 0.7762 |
| Group 30, 3,500, logical batch 32, AIRV-32 | 8/50 | **8/50** | 3/30 | 0.7984 |

The new run and group-15/2,000 solved exactly the same seven queries: `221dfab4` queries 0 and 1, `36a08778` query 0, `4a21e3da` queries 0 and 1, `7666fa5d` query 0, and `d35bdbdc` query 2. The new run gained none versus either group-30 comparator. It lost `53fb4810` query 0 and `78332cb0` query 0 versus native group 30, and `b6f77b65` query 2 versus logical-batch group 30. It matched output shape for 43/50 queries. Independent host-side recount matches `host_score.json`; see `independent_verification.json` in the artifact root for taskwise hits and cohort checks.

Runner time was 15,477.7 seconds (4 h 17 m 58 s). AIRV took 27 m 52 s for 1,650 views, or 0.987 views/s. Peak CUDA allocated memory was 13.92 GiB (14.44 GiB reserved). The no-warmup/1,750 setting did not improve exact outputs, and its mean strict query-pixel accuracy was slightly lower than group-15/2,000. Because both step count and warmup changed from that run, this result does not isolate warmup's effect. The 9/50 group-30 native-batch run remains the best exact-output W2048 evidence on this development panel. This is not a Kaggle hidden-rerun score; dummy-label evaluator metrics were not used.
