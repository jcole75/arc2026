# GH200 all-9B RLM training15 comparison

Status: **frozen and queued**, controller PID **3876009**, independently verified live on 2026-09-08 at approximately 11:50 UTC. No 9B model server or ARC inference has started for this run. Run ID: `opencode_rlm_all9b_training15_20260908`.

The treatment is one Qwen3.5-9B BF16 text arm. Its control is the text arm of `opencode_rlm_vision_pair_training15_20260908`, using Qwen3.8-27B NVFP4. Both use the same fixed public-training15 panel, seed 20260909, concurrency15, native xhigh, client context65536/output32768, two helper calls with8192 tokens/90 seconds, training verification, and no task/run deadline. The training panel is a development comparison, not public-evaluation promotion evidence.

## Frozen implementation and serving differences

Seventeen data and solver-harness files were copied byte-for-byte from the frozen vision control, including the fallback, evaluator, relay, REPL, helper, renderer, capture proxy and challenge file. The controller alone changed to support the independent predecessor policy, repeated empty-GPU observations, pre-create manifest/source checks, and an optional long-input admission probe enabled for this treatment. No current or earlier queued bundle was altered.

The 9B server uses one GH200, BF16, MTP1, KV40GiB, maximum batch32768, maximum sequences15, and admission131072. The control uses NVFP4, MTP2 and admission262144 with the same KV/batch/sequence settings. Both servers enable image handling, but both ARC arms receive text only. This is a practical model/system comparison, not isolated model-size attribution. Fixed queue order and different startup/cache conditions must be reported.

## Queue and runtime checks

The controller waits for the mixed-helper GPU smoke's TERMINAL marker and then an empty GPU. It may proceed after a failed dual-model smoke because single-model admission is an independent question. It never stops the predecessor. Source image, mount and command identity were independently checked remotely before dispatch; the frozen bundle is rechecked after the queue wait.

Before ARC generation, the existing synthetic image probe must deliver content. A required long-input probe must report at least40000 input tokens with the unchanged32000 native output request, natural completion and nonempty content. Probe thinking is disabled only for synthetic runtime validation. There is no probe decode deadline. This checks the earlier 65536-admission defect without shortening solver reasoning.

GLOBAL_STARTED_UNIX precedes Docker startup. Total elapsed time includes startup, image and long-input preflights, capture setup and generation. The extra long-input probe is treatment-only overhead and must be separated in the comparison. Local observers score arriving task predictions and preserve immutable checkpoints; no separate candidate worker runs here. Query outputs were independently confirmed absent from all15 deployed challenge queries.

## Receipts

Canonical plan: `eval_out/opencode_rlm_all9b_training15_20260908/bundle/PLAN.json`.

Plan SHA256: `f2e5cc79ea6852e752d93c6d60cefa86301dec546e405171dfb928f06e55984c`.

Manifest SHA256: `96563720aa38ffe26d30f92530a8633f511476c40e9010cacdcdc2263bf29e49`.

See `FREEZE_RECEIPT.json`, `MATCHED_POLICY_RECEIPT.json`, `SOURCE_RUNTIME_RECEIPT.json` and `DISPATCH_RECEIPT.json` in the control directory. The controller's focused suite passed9 tests. The draft remains planning history; the canonical bundle and receipts define the launched run. No score or speed improvement is claimed before generation and host scoring complete.
