# Codex task (10-31 night): deep research on the imminent Qwen release

Jack: "do a deep research into what is known. What models are likely to be released." Teammate Son heard a Qwen release is
due in about 12 hours (around 11-01 morning US time). Research only: web search allowed, no GPU/cloud/Kaggle jobs, no
spending, never touch arc3-*. Deliverable: `docs/experiments/qwen_release_research_codex_20261031.md` (at most 900 words,
with source links and dates), committed to dev (`git pull --rebase origin dev`, then `git commit <path>`), message
`codex: Qwen release research 10-31`.

Context: we compete in ARC Prize 2026 (ARC-AGI-2, Kaggle, 4x NVIDIA L4 = 4 x 24 GB, ~12 h, no internet; final entry Sun 11-01 18:01 CST,
deadline Mon 11-02). We currently run Qwen3.8-Flash-Next (qwen4_exp architecture: 512-expert MoE top-10, Gated DeltaNet +
GQA hybrid, sparse-attention indexer, PLE/engram tables, hyper-connections, MTP head) pruned to 192/256 experts, W4A16 + FP8 PLE,
on vLLM 0.30, and previously Qwen3.8-27B (dense, NVFP4). Jack assumes a new 27B would share Flash-Next's architecture but dense.

Answer:
1. What exactly is announced or rumoured (model names, sizes, dense vs MoE, active params, context, architecture changes),
   with dates and sources; separate confirmed from rumour.
2. Which candidates could fit 4x L4 (96 GB total) at 4-bit with room for a useful KV pool, and the likely tokens/s class
   relative to Qwen3.8-27B (~500-600 tok/s on 4x L4) and Flash-Next (~1,300-1,400 tok/s).
3. Day-one tooling: are vLLM / SGLang / transformers support and 4-bit or FP8 quantized checkpoints (official, unsloth, RedHatAI,
   AutoRound) expected at release? What has Qwen done for past launches?
4. Reported reasoning benchmarks relevant to ARC-AGI-2 (ARC Prize leaderboard entries if any), and whether a license or
   gating could block use in a Kaggle notebook.
5. A concrete go/no-go checklist for trying it in our final ~30 hours.
