# Uno diffusion acceleration triage — 2026-09-08

User-bookmark identification verified in the signed-in X Bookmarks UI: DailyPapers https://x.com/HuggingPapers/status/2097237233413566799 links to **Unlocking Lossless Speedups in LLMs via Discrete Diffusion** (Uno).

Authoritative sources:
- Paper https://arxiv.org/pdf/2609.04010 (especially sections 3, 4, 5.2 and throughput tables)
- Released code https://github.com/ifm-ai/uno
- Released Qwen bundle https://huggingface.co/s-sahoo/uno-qwen3-8B

Decision: prioritize a bounded serving feasibility review. Do not assume the released Qwen3-8B adapter fits our Qwen3.5-9B or Qwen3.8-27B checkpoints. Inspect native architecture support, sampling parameters, KV rollback, tool formatting, ARM support, tensor parallelism and actual L4-compatible attention paths before dispatch. Preserve the current GH200 runs and Vast budget. No model download, installation or GPU trial has been launched for Uno.

The first useful measurement is a matched AR versus Uno runtime comparison of the SAME supported checkpoint on captured label-free ARC prompts, with thinking enabled and fixed output/concurrency/context. Then use a fixed public-eval15 panel for actual score/time. An existing supported Uno model is a lower-cost feasibility route than immediately training an adapter for 27B; this is a research recommendation, not a tested result.
