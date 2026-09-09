# NVARC4B numerical prefill probe, 2026-09-09

The root-owned local RTX3090 probe completed all five variants and saved all 16 logits for each of three prompts. No query outputs, generated answers, teacher adapter, or proposal adapter were used. It compares the same BF16 model, same tokenized support-only prompts, and original frozen Uno source. Only the isolated `RMSNorm.add_rms_forward` diagnostic variant changes residual rounding; the frozen source files remain untouched.

| Comparison | Maximum logit errors across three prompts | Next-token agreement |
|---|---|---|
| HF FA2 vs HF eager | 0.1875, 0.125, 0.125 | 3/3 |
| HF FA2 vs original Uno | 0.0625, 0.125, 0.0625 | 3/3 |
| HF FA2 vs rounded-residual Uno | 0.0625, 0.0625, 0.125 | 3/3 |

Original Uno versus HF FA2 total-variation distances were approximately 1.84e-7, 1.55e-6, and 7.78e-7. These first-token distributions are very confident, so this is weak evidence about ambiguous later positions. HF SDPA/eager/FA2 differ internally above the original 0.05 absolute-logit threshold. The rounded-residual variant does not consistently reduce differences and is not promoted.

The earlier full-teacher gate remains failed under its frozen numerical criterion, while its three complete 598-token teacher sequences matched both HF references. Rather than silently relax that gate or spend another sweep on low-bit logit tuning, the next separately scoped diagnostic tests exact full-sequence equality and timing between the same Uno teacher with and without the trained diffusion proposal. That can establish proposal compatibility within the test; it cannot establish general HF losslessness, ARC score, or end-to-end TTT gains.

Artifacts: `/media/jcole75/8T/arc2026-runs/nvarc_uno_base_prefill_probe_20260909/{STARTED.json,PREFILLS.json,RESULT.json,ROOT_REVIEW.json,ROOT_LAUNCH_RECEIPT.json,SOURCE.py}`. The launch receipt records the full command and source hash. The model is loaded offline, sequentially across HF variants; all caches and artifacts remain on8T.


## Boundary to a usable NVARC integration

The measured NVARC profile uses `inference_turbo_dfs` / `turbo_dfs` from `uno_nvarc_qwen3_4b_stage_profile3_20260908.extract/arc_solver.py`, lines141–250. It accumulates per-token negative log probabilities, keeps all branches below a score threshold, retains EOS candidates, and recursively explores alternatives. Summary settings record `dfs_min_prob=0.2`, 16 inference augmentations and8 rescoring augmentations. A single greedy output equality test does not validate this search.

A production integration must retain per-position verifier logits, cumulative candidate scores, branch/cache isolation, EOS handling, all admitted candidates, and augmentation rescoring/selection. It must compare the complete candidate set and selected top two against a matched no-proposal decoder, then measure full task wall time with TTT and loading. The local profile's decode-inclusive timer was only44.6% of process wall; even eliminating it entirely would leave55.4% of that particular total. This is an arithmetic ceiling from one reconstructed3090 profile, not an L4 performance estimate. The diffusion proposal is therefore a potential incremental NVARC improvement, not by itself proof of the RLM half-time goal.
