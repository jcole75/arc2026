# Local9B early-source prompt: completed comparison

The early-source prompt is not promoted. On the fixed public-training15 panel,
both control and treatment finished at6/15 official-equivalent top-1 and top-2,
solving the same six tasks. Treatment generation took7.35% longer. The result
does not establish an improvement on public evaluation or competition hardware.

Both arms used local RTX3090, Qwen3.5-9B Q4_K_M, four task slots and the same
shared server. The prompt was the treatment; immutable source capture and
training-based candidate selection were available in both arms. Both generators
and consumers exited0, all15 task/query records are present, and final host
receipts bind the last durable early-selection checkpoint. Each final checkpoint
has predictions for9 of15 queries; missing answers remain zero in the denominator.
The separate mutable pilot submissions are not substituted for these scores.

| Measurement | Control | Early-source prompt |
|---|---:|---:|
| Final top-1 / top-2 points |6 /6|6 /6|
| Arm generation time |111.87 min|120.09 min|
| Reconstructed startup-inclusive time |120.94 min|129.17 min|
| Points per reconstructed hour |2.98|2.79|
| Points available by20 min |3|2|
| Points available by30 min |4|2|
| Points available by60 min |4|4|
| Points available by90 min |6|6|

There is one useful qualification: the treatment first reached six observed
points at73.11 reconstructed minutes, versus85.90 for control, then spent a
longer tail without adding score. This is a descriptive threshold crossing,
not an authorized gold-based stopping rule. At the fixed20- and30-minute
checkpoints the control was ahead. Early capture remains useful measurement
infrastructure; forcing early source in the prompt has not justified expansion.

Standalone times are reconstructions that charge105.876 seconds of shared
startup and436.979 seconds of shared preflight to each arm, plus that arm's
own setup and generation. Control ran first and treatment reused the server;
cache/order effects and single-seed variation remain limitations. Completion
of the pair triggered its existing server shutdown; both local service handles
were gone and GPU model memory was released when checked.

Machine-readable evidence with every scored immutable checkpoint, input hashes,
clock hashes and final score receipt paths:
`eval_out/opencode_rlm_local9b_early_source_pair_training15_20260908/FINAL_EARLY_SOURCE_COMPARISON_20260908.json`.
This completed result supersedes the earlier interim timing audit for current
status, while preserving its original receipts. Next research priority remains
the public vision, model-size and native compaction comparisons already queued.
