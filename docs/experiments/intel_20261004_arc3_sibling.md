# ARC-3 sibling session: transferable findings (2026-10-04 16:00 CDT)

Source: Claude session "arc 3 solution working" (notes in `/home/jcole75/Documents/ChatGPT/arc3 late season 2026/research/`).
Their stack: 1× RTX PRO 6000 96 GB (SM120), Qwen3.8-Flash-Next (125B/6B active) Intel W4A16 AutoRound, SGLang fork
"Pennyroyal" v2.5.3, MTP INT4 draft (NEXTN 3 steps / 4 tokens), FR-Spec 64k map, FP8 KV pool 1.01M tokens, 10 streams.

| lever (their measurement) | effect | transfer to our vLLM TP=4 L4 27B? |
|---|---|---|
| relaxed/lossy spec acceptance (`SPEC_ACCEPT_ACC` 0.7 → 0.5) | +7.9% replay / +11% live; 0.5 another +4.9% | plausible; needs a vLLM rejection-sampler patch; must check solves (lossy) |
| FR-Spec trimmed draft vocab (~64k hot tokens) for MTP lm_head | in use; map rebuild null | plausible and maybe larger on L4: the 248k-vocab bf16 lm_head is read per draft step |
| concurrency R=12→14 | +10.8–20.5% until KV-bound | matches our finding (pool-bound) |
| online MXFP8 of dense weights | KV +35%, decode −30% | no |
| KV headroom (memfrac 0.975) | OOM (JIT kernels need 2.5–3 GB after pool sizing) | note for kv_cache_bytes tuning |
| compact-reasoning prompt (27B) | −32% tokens/action, no score gain (p=0.59) | risky for xhigh ARC-2; not now |
| Marlin W4A16 vs CUTLASS NVFP4 | within 1–3% at high concurrency | consistent with our +5–10% W4A16 |

Models: Flash-Next beat the dense 27B for ARC-3 (Franzen, rellik13); a LoRA on the 27B "scored badly". GLM-5.3-Flash
scores 65.8% ARC-AGI-2 but does not fit. **Qwen 4 27B announced 09-22, not released — watch daily.** Flash-Next on
4×L4: smallest public builds are 77 GB (NVFP4 non-PLE) → ~2–3 GB/GPU left for KV; not viable for 85k-token attempts.

Quota: Kaggle weekly ~60 GPU-h shared with ARC-3; ARC-3 self-limits to ~4 h/day and wants ≤30 h/week "unless ARC-2
needs more"; 2 concurrent GPU sessions account-wide (their queued kernels blocked our pushes on 10-04).
