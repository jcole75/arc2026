# DiffusionGemma ARC-1 AIRV64 and TTT256 results, September 12

The larger test-time search did **not** increase exact solves. This is a task-disjoint mechanism panel from ARC-AGI-1 training, not an ARC-2 or competition score. Fifteen task IDs were sampled with seed 1846 after excluding the 53 ARC-1 training IDs among the direct SFT pilot's 128 source tasks. The panel was frozen without an answer-size or prior-score filter. The base model's pretraining overlap is unknown. Input-only challenges were deployed to the GH200; solutions stayed on the host.

| Arm | Fixed subset | Generated grids | Wall time | Top-1 | Top-2 | Oracle among candidates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct LoRA, two stochastic samples | 15 queries | 30 | 58.0 s | 1/15 | 1/15 | 1/15 |
| Same baseline, matched first five | 5 queries | 10 | 29.3 s cumulative | 1/5 | 1/5 | 1/5 |
| AIRV64, global vote | 5 queries | 320 | 376.8 s | 0/5 | 0/5 | 1/5 |
| AIRV64, original-color eight-view vote, host analysis | Same five | Already generated | Same 376.8 s | 1/5 | 1/5 | 1/5 |
| Same baseline, matched first three | 3 queries | 6 | 24.5 s cumulative | 1/3 | 1/3 | 1/3 |
| TTT256 + AIRV64, global vote | 3 queries | 192 plus 768 optimizer steps | 1084.4 s | 0/3 | 0/3 | 0/3 |
| TTT256 + AIRV64, original-color vote, host analysis | Same three | Already generated | Same 1084.4 s | 0/3 | 0/3 | 0/3 |

AIRV crossed all eight D4 geometries with eight deterministic mappings of colors 1–9 while holding color 0 fixed. On the one solved task, six of the eight original-color geometry views produced the exact grid. Several relabelled-color views instead agreed strongly on wrong grids, so the preregistered global vote lost that solve. None of the other four tasks had an exact candidate anywhere in the 64-sample pool. The original-color vote is a post-hoc analysis on this development panel, not an independently validated improvement.

TTT used 192 distinct leave-one-out visible-demo episodes per task, 256 LoRA updates per task, and restored the global adapter between tasks. All 192 generated grids parsed; there were no generation exceptions. It changed predictions but removed the baseline's exact candidate, even at oracle@64. Its training loss is not evidence of test generalization. On this small panel the 64-view inference spent about 13 times the matched five-query baseline time, and TTT plus inference spent about 44 times the matched three-query baseline time, while exact score fell.

These results reject this **specific** direct-grid SFT checkpoint and TTT/AIRV policy for promotion. The global adapter was trained on only 238 accepted episodes from 128 source tasks, with a single 256-token canvas and a simplified loss; a stronger checkpoint or a different validation-driven TTT method remains untested. The separately trained short-code adapter is queued for a merged-model OpenCode evaluation.

Frozen protocol: `docs/experiments/diffusiongemma_arc1_aug64_ttt256_protocol_20260912.md`. Local panel, records, submissions, and host-only candidate analyses: `eval_out/diffusiongemma_direct_arc1train15_20260912/`. Remote immutable runs: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_direct_arc1train15_20260912/` and `/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_direct_arc1_aug64_20260912/`.
