# Three-item NVARC timing and Uno loading repair

The three-item NVARC profile ended after 1,123.27 seconds, with all 20 decoding
batches observed. It is **not a complete prediction-coverage result**: both
queries of `6e4f6532` had no decoded candidates and required fallback entries.
The other decoded query keys were `8e5c0c38_0`, `8e5c0c38_1`, and `aa4ec2a5_0`.
No official accuracy was computed. Worker exit was zero and runtime errors were
empty; the controller correctly failed its stricter coverage gate.

Source hashes and label-safety checks passed the independent audit. Timing
schema v1 does not record explicit timeout outcomes, so the audit retains
`coverage_incomplete_censoring_unresolved`. The log contains no cutoff or
exception messages, but that alone is not promoted to an uncensored result.

| Stage | Seconds |
|---|---:|
| Training | 150.45 |
| Decode, including prefill | 750.05 |
| Rescoring | 56.90 |
| Other process time | 165.88 |
| Whole process | 1,123.27 |

Decode accounted for 66.77% of observed wall time. Hypothetically halving that
entire stage with no overhead would reduce the whole process to 748.25 seconds
(1.50×); a threefold decode speedup would give 623.24 seconds (1.80×).
These are projections, not measured diffusion-head improvements. The panel is
only the first three items of random15, uses a warm compilation cache, and has
incomplete candidate coverage. It cannot establish L4 throughput, accuracy,
or a matched OpenCode speedup.

Evidence: `eval_out/uno_nvarc_qwen3_4b_step93000_20260908/profile3/COMPLETION_AUDIT.json`,
`NVARC_STAGE_PROFILE_CONTROLLER.json`, `INPUT_BINDINGS.json`, and `COMPLETION.log`.
Run artifacts remain under
`/media/jcole75/8T/arc2026-runs/uno_nvarc_qwen3_4b_stage_profile3_20260908`.

## Uno loading failure and repair

The first Uno benchmark attempt failed in its AR control before decoding.
The engine had set PyTorch's default device to CUDA, and safetensors temporary
tensors were allocated there despite the loader requesting CPU. The traceback
ends in `safe_open(...).get_tensor(...)` with 22.45 GiB allocated and a further
96 MiB allocation failing on the 23.56 GiB RTX 3090.

The retry explicitly scopes base and adapter `get_tensor` calls to CPU. It
preserves tensor values, dtype, original packing/copy hooks, prompts, and
decoding parameters, and applies to both AR and Uno arms. Eight CPU tests pass,
including exact BF16 tensor loading under a non-CPU default device and restoration
of that outer device context. Model-level loading and throughput remain to be
verified by the retry.

The original launchers and validation receipt were preserved in
`ar_control/pre_cpu_loader_20260909`. The failed queue directory remains
`ar_control/queue_runs/queue_20260909T021123_1145693`.
`CPU_WEIGHT_STAGING_REPAIR.json` binds the revised launcher files and tests.
All these Uno paths are under
`/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908`.

## First successful GPU comparison

The CPU staging repair allowed both arms to complete in
`ar_control/queue_runs/queue_20260909T022934_1184552`. Each generated 384 tokens
(three prompts × 128 tokens). AR generation took 11.006 seconds and Uno took
6.335 seconds, a measured 1.737× generation speedup in this small check.
Decoder forward counts were 381 and 172 respectively. Prefill and decode
were not separately timed. Startup-inclusive times were 115.06 and 26.00
seconds, but cache warming and run order confound that comparison; it is not
a valid startup speedup claim.

Only the synthetic prompt matched all token IDs. Both ARC-style training
prompts first diverged at zero-based output index 19. The exact-agreement gate
therefore stopped the controller before the 512-token phase. There is **no
demonstrated lossless speedup or ARC accuracy improvement**.

The original comparator mislabeled common sequence length as common-prefix
length. Its exact-match and first-mismatch checks were correct. The corrected
CPU-tested comparator now reports prefixes of 128, 19, and 19; the original
comparison remains preserved beside `comparison_initial_corrected_prefix.json`.
`INITIAL_GPU_COMPARISON_20260909.json` binds both completed results.

A separate two-arm diagnostic now records top logits at identical context
hashes for the first 32 output positions. It will distinguish repeatability
and numerical near-ties from larger target-logit discrepancies. It does not
change logits or token selection, reads no query answers, and is explicitly
excluded from throughput comparisons because tracing adds synchronization.
It runs exactly the 128-token arms and cannot promote itself to the 512-token
benchmark. Nine CPU tests passed before dispatch.

The diagnostic completed in
`ar_control/queue_runs/logit_20260909T023811_1188601`. Both arms reproduced
their respective first-run token sequences exactly on all three prompts.
At the two index-19 disagreements, context-token hashes match between AR
and Uno. The one-row AR path has a 0.25 top-logit margin; the eight-row Uno
verification path has tied top logits and selects the lower token ID.
The two pairs are 1588 versus 504, and 1052 versus 279. These are clean
verification rows, not noise rows with the adapter enabled.

This supplies evidence for a numerical explanation: BF16-quantized logits
change their ordering between the one-row and eight-row computations.
It does not establish that all implementation differences are harmless or
that downstream ARC quality is preserved. The next numerical ablation should
test more precise output logits or a carefully measured target recheck; do
not pad or slow the AR baseline merely to force token agreement.
`TARGET_LOGIT_DIAGNOSTIC_20260909.json` records exact contexts, top logits,
repeatability, and source hashes. The original exact-agreement gate remains
failed; no 512-token speed promotion has occurred.

## Matched FP32 output-head ablation

The first FP32-head trial at 85% GPU memory completed AR but failed Uno KV-cache
admission. A separately frozen 90% memory plan was then used for both arms;
the original BF16 plan was preserved. Transformer blocks remained BF16.

`queue_20260909T025335_1194518` completed both initial arms: AR generated 384
tokens in 10.981391s; Uno in 6.684423s (1.643x generation speedup). Both ARC
training prompts matched all 128 token IDs. The synthetic prompt diverged
at output index 43, leaving exact agreement at 2/3 prompts. The 512-token
benchmark was not started. This is not evidence of preserved ARC quality.
The change from the earlier BF16 run also includes memory allowance, so the
cross-run comparison is not a pure precision ablation.

A separate matched 90%-memory FP32 diagnostic traces the first 64 output
positions to inspect identical-context logits around the remaining mismatch.
Tracing leaves sampling unchanged but adds synchronization; its timings are
excluded from performance comparisons. Both original launchers and prior
receipts remain archived. No task query answers are involved.

The FP32 trace finished in `logit_20260909T030330_1200257`, reproducing the
2/3 exact matches. Across 169 same-context comparisons, one argmax differs:
synthetic output index 43, context hash
`c2ee261454691fad3ced1a3fe285453f6b7e31703d1deff425846297e402138a`.
AR ranks token 8670 at 45.099785 above 1084 at 45.083961 (margin 0.015824).
Uno's clean block-verification row ranks 1084 at 45.714321 above 8670 at
45.619049 (margin 0.095272). This residual difference survives FP32 output
projection; remaining BF16 hidden-state computations and block-versus-single
execution require investigation before claiming exact preservation. This is
not proof of a semantic quality loss either. The bound receipt is
`FP32_TARGET_LOGIT_DIAGNOSTIC_20260909.json`. No 512-token promotion occurred.
