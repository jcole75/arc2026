# CodeT5/LongT5-conditioned DRM compute-match results (2026-08-17)

## Selection contract

Every eligible new hybrid received the same 900-second GH200 training budget per seed and two seeds. Pretrained native/base controls were excluded from winner eligibility. LR selection used 32 whole Forge tasks; final ranking used a separate 32-task holdout with zero task overlap. Inherited DRM and CodeT5 weights were not reinitialized.

## Six-family tuned frontier

| Candidate | Proposal | Wall s | Examples | Peak LR | LR min ratio | Weight decay | p@1 | p@2 | p@10 | Cell | Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small_edit_1024 | a_00 | 299.7 | 27160 | 6.565e-05 | 0.1017 | 0.1302 | 0.00 | 0.00 | 0.00 | 0.7773 | 0.8254 |
| longt5_layerdo_full_edit | a_00 | 297.2 | 11088 | 6.565e-05 | 0.1017 | 0.1302 | 0.00 | 0.00 | 0.00 | 0.6738 | 1.1208 |
| longt5_small_v2_full_edit | a_03 | 305.0 | 19740 | 5.268e-05 | 0.2586 | 0.2034 | 0.00 | 0.00 | 0.00 | 0.6637 | 1.3860 |
| codet5_base_v233_full_edit | a_00 | 303.5 | 18816 | 6.565e-05 | 0.1017 | 0.1302 | 0.00 | 0.00 | 0.00 | 0.5842 | 1.6299 |
| code_layerdo_full_edit | a_03 | 300.4 | 10880 | 5.268e-05 | 0.2586 | 0.2034 | 0.00 | 0.00 | 0.00 | 0.5136 | 1.8348 |
| large_full_edit | a_00 | 296.1 | 10368 | 6.565e-05 | 0.1017 | 0.1302 | 0.00 | 0.00 | 0.00 | 0.4504 | 1.9949 |

Frontier checks: proposal batches agree=True; evaluation halves agree=True; search doubling converged=True; primary boundary dimensions=[]

## Tuning and two-seed aggregate

| Candidate | Cap | Layers | Edit | Batch | Enc micro | Ex/s | Peak GiB | LR | Mean p@1 | Mean p@2 | Mean p@10 | Cell | Loss |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small_edit_1024 | 1024 | all | yes | 140 | 64 | 86.15 | 79.46 | 6.565e-05 | 0.00 | 0.00 | 0.00 | 0.5682 | 1.6027 |
| longt5_layerdo_full_edit | 3400 | all | yes | 112 | 8 | 39.30 | 63.74 | 6.565e-05 | 0.00 | 0.00 | 0.00 | 0.7599 | 0.9462 |

## Per-seed final endpoints

| Candidate | Seed | Wall s | Steps | Examples | p@1 | p@2 | p@10 | Cell | Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small_edit_1024 | seed42 | 870.4 | 616 | 86240 | 0.0 | 0.0 | 0.0 | 0.5915 | 1.5357 |
| longt5_layerdo_full_edit | seed42 | 869.6 | 319 | 35728 | 0.0 | 0.0 | 0.0 | 0.7795 | 0.7577 |
| small_edit_1024 | seed43 | 868.0 | 616 | 86240 | 0.0 | 0.0 | 0.0 | 0.5450 | 1.6697 |
| longt5_layerdo_full_edit | seed43 | 858.7 | 319 | 35728 | 0.0 | 0.0 | 0.0 | 0.7402 | 1.1346 |

## Pretraining mechanics-only throughput confirmation

These disposable runs did not participate in architecture ranking. They varied only physical batching for the selected full LongT5 hybrid and removed each terminal scratch checkpoint after measurement.

| Global batch | Encoder microbatch | Steps | Examples/s | Peak GiB |
|---:|---:|---:|---:|---:|
| 112 | 8 | 40 | 39.30 | 63.74 |
| 112 | 16 | 40 | 41.48 | 63.74 |
| 112 | 32 | 40 | 40.00 | 63.74 |
| 112 | 64 | 40 | 35.28 | 63.74 |
| 128 | 8 | 40 | 39.38 | 72.34 |
| 128 | 16 | 40 | 41.97 | 72.34 |
| 128 | 32 | 40 | 40.96 | 72.34 |
| 140 | 8 | 40 | 38.36 | 78.92 |
| 140 | 16 | 40 | 41.79 | 78.92 |
| 112 | 16 | 200 | 45.25 | 63.74 |

Resumed pretraining therefore keeps the tuned global batch of 112 and peak LR of `6.565e-05`, but increases only the encoder microbatch from 8 to 16. The 200-step confirmation processed 22,400 examples at 45.25 examples/s, a 15.15% gain over the original 112×8 pilot, without changing inherited weights or optimizer semantics.

## Winner

The prespecified two-seed rank selected `longt5_layerdo_full_edit`. The canonical optimizer-bearing continuation checkpoint is `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_compute_matched_finals_20260816/finals/longt5_layerdo_full_edit/seed42/checkpoints/step_1600319`.

## Authoritative artifacts

- Batch/microbatch tuning: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_layerdo_compute_match_pilots_20260816`
- LR screen: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_compute_match_lr_screen_20260816`
- Architecture frontier: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_policy_frontier_20260816/finalists.json`
- Equal-time finals: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_compute_matched_finals_20260816`
- Throughput expansion: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_longt5_winner_throughput_expansion_v3_20260817`
- Microbatch boundary: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_longt5_winner_microbatch_boundary_20260817`
- 200-step throughput confirmation: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_longt5_winner_b112m16_longconfirm_20260817`
- Split manifest: `/lambda/nfs/east-3/arc2026-drm/data/concept_forge_data_experiment_20260815/forge_probe_compute_match_split_20260816/split_manifest.json`
