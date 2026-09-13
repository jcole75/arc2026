# Competition sprint progress — September 13

The active goal is the complete 12-hour four-L4 submission. This record distinguishes queued work, completed checks, and still-missing promotion evidence.

## Swift GH200 screen

The local RTX 3090 Swift/base pilot uses a fixed four-task, eight-query public-evaluation panel. The GH200 Swift arm ran from that exact label-free bundle under `arc-swift-gh200-pilot-20260913.service`. Its remote root is `/lambda/nfs/east-3/arc2026-drm/runs/swift_qwen38_27b_gh200_20260913_v1`; the corresponding local host-only score mirror is `eval_out/swift_qwen38_27b_gh200_20260913_v1/`.

The pinned `ukisai/Swift-Qwen3.8-27B-GGUF` Q4_K_M file at revision `b12fc8f44af7bdf31a3c3309891acb345d3106a2` passed size and full SHA-256 verification before inference. The GH200 bundle manifest and native isolated REPL/model-relay smoke passed. The remote generator received only prompt inputs; scoring used the workstation's query labels after saved submission/record checkpoints agreed. The server reached readiness in **4.1 seconds**. The run was stopped at its 1,200-second startup-inclusive boundary and its owned server and capture units exited cleanly. It made 37 successful generated model responses, totaling 99,382 completion tokens and 480,499 prompt tokens. Of four tasks, two completed; one output was correct, for **1/8 official top-1 and top-2**. The other two tasks were budget-censored. Both completed tasks passed their training verifier, but one missed both held-out outputs.

The local comparison has now ended: Swift and base each completed one of four tasks and scored **0/8 top-2 outputs** within their 20-minute startup-inclusive limits. Swift's warm model load was 15.2 seconds; base's cold load was 295.6 seconds, so work completed during the fixed clock cannot identify an architecture speedup. The completed-response active-slot decode rates were 25.25 versus 23.62 tokens/s, respectively. See `swift_qwen38_local_harness_pilot_20260913.md` for the scoped interpretation.

The runs differ in hardware, ARM versus x86 OpenCode binary, and llama.cpp build, so any speed ratio is a deployment measurement rather than a causal Swift-model effect or a four-L4 conversion. The local Swift and base Q4 files also use different quantization layouts. The GH200 pilot's 1/8 versus local Swift's 0/8 is one changed output on four exposed tasks, not a quality estimate. This screen does not justify a larger Swift panel or a switch in the complete entry; a same-GH200 base control would be required before claiming model speed advantage.

## Best submission source recovery

Kaggle's submission API identifies entry `52337198`, public score **32.36**, with `scriptVersionId=316667294` and notebook version **2**. The authenticated standard `kernels pull` endpoint returned current notebook version **6**. Its source and metadata are retained at `/media/jcole75/8T/arc2026-runs/kaggle_best32_baseline_recovery_20260913/`, SHA-bound in `RECOVERY_STATUS.json`. Version 6 cannot stand in for the scored version 2. The exact version-2 source, input revisions and runtime settings are still an open recovery requirement; no baseline rerun or comparison has been claimed.

## Cross-solver panel exposure

The current OpenCode `disjoint_public_eval30_seed20260912` panel is disjoint from its selected *OpenCode tuning* panels. An ID-only audit found that **9 of its 30 tasks** are in the fixed ARC-2 holdout30; the other **21 are outside** that holdout. The SHA-bound receipt is `eval_out/competition_sprint_20260913/PANEL_EXPOSURE_AUDIT.json`. Since the NVARC training policy used the fixed holdout30 boundary, this OpenCode panel is not automatically a task-disjoint NVARC confirmation set. The exact step-93000 corpus requires a separate task/content exposure audit before comparing primary and residual scores on those 21 tasks. No query solutions were read for the panel audit.

The next primary experiment should use a truly task/content-disjoint panel and an exact source binding. The Swift screen and its 3090 control are the current residual-direction work; further concurrency or encoding sweeps would not close either competition-level evidence gap.
