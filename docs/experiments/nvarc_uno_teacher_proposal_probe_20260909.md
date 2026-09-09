# Trained NVARC4B teacher with a diffusion proposal

Launched on the local RTX3090 on2026-09-09. Output root: `/media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_proposal_probe_20260909`. The systemd unit is `arc-nvarc-uno-teacher-proposal-probe-20260909.service`; the frozen source copy and full launch command/hash are retained in the output root.

This is a new component diagnostic, not a rerun or relabeling of the failed HF numerical gate. The frozen full4B teacher gate remains failed at its0.05 absolute-logit tolerance. Its complete teacher generations did match both HF references; a subsequent prefill probe found HF attention backends also exceed that threshold and the isolated residual-rounding change does not consistently help.

The same Uno engine holds the authentic rank64 RS-LoRA teacher plus the existing rank8 proposal. Teacher updates apply to all rows; proposal updates apply only to draft noise rows. AR uses block width1 and the proposal decoder uses width4. Engine setup and adapter loading are shared, both widths receive one unmeasured warmup, and measurement order alternates AR-first/proposal-first by prompt. Six prompts are the prior three support-context variants with identity and cyclic color shift. No held-out or query outputs enter this script; the saved prompts contain support outputs and held-out input only.

For each prompt, save both full token sequences, EOS/cap flags, wall time bracketed by CUDA synchronization, and decoder statistics. Exact complete sequence match is required. Reaching the1024-token safety cap is inconclusive, never an exactness pass. Report warm generation timing only, not startup-inclusive task speed. This first diagnostic uses eager execution, concurrency1, and one measured pair per prompt. Confidence requires broader tasks, repeated/order-balanced timings, practical batching/graphs, and the actual DFS/rescoring integration before an ARC or competition-speed claim.

No production runtime, frozen GH200 bundle, or experimental score threshold was changed. Any failure remains preserved in this fresh root.


Timing qualification before results: the unmeasured warmup covers the longest prompt and both decoder widths. The first measured occurrences of shorter prompt lengths can still trigger shape-specific compilation in decorated kernels despite eager runner execution. Pooled timing is therefore exploratory and cannot alone establish a warmed production speedup. A follow-up must warm each relevant shape and repeat balanced measurements; all current rows will be retained rather than dropping inconvenient timing samples.


## Completed eager result

All six measured pairs matched complete teacher token sequences and reached EOS without hitting the cap. There were 3 distinct teacher outputs. Measured AR generation totaled 198.354s versus 162.887s with the proposal: **1.218x pooled generation speedup**, or 17.9% less measured generation time. Forward counts were 3588 and 2306. These are exploratory eager-c1 component timings under the qualifications above. Root independently compared all full token arrays and saved ROOT_RESULT_REVIEW.json; its bound result SHA256 is fde05a0806aa3bc60768e82e874c90a7d4abb12e6958c5829cca26d0c6a4b4ac.

## CUDA-graph follow-up

Completed comparison preserved at `/media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_proposal_graph_probe_20260909`. All six complete 598-token outputs match between AR and proposal; there are three distinct teacher outputs. Aggregate AR generation 52.154080s versus proposal 50.949223s, **1.023648x** speedup (2.31% less time). Unlike the eager result, this shows no material generation benefit. The configuration enabled CUDA graphs but this run did not persist graph hit counters; the next batch probe records them explicitly. These are six variants of one task, not ARC accuracy or end-to-end NVARC speed.
