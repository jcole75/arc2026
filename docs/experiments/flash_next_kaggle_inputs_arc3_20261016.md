# Flash-Next Kaggle inputs used by ARC-3 (from the ARC-3 session, 2026-10-16 ~07:45 CT)
ARC-3's Kaggle launcher (Franzen Milestone-2 notebook, RTX PRO 6000) loads — all public Kaggle inputs owned by dfranzen:
- target: Intel W4A16 AutoRound INT4 — model `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1`
  (Qwen4ExpForConditionalGeneration, quant_method auto-round, bits 4). ~181 GB incl. **BF16 PLE tables** (host RAM).
- drafter: `dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1` (mtp-dense BF16 + routed experts INT4 g32
  RTN, derived from RadixArk NVFP4's MTP layer).
- engine wheels: dataset `dfranzen/pennyroyal-v253` (SGLang fork, SM120 wheels — not usable on SM89 as-is);
  harness: dataset `dfranzen/taaf-kaggle-source-bundle-copy`.
- The GH200 runs RadixArk NVFP4 under vLLM (not Kaggle-comparable). nvidia FP4-Local unused (Blackwell-only stack).
Implications for the ARC-2 L4 canary (C24): the Intel INT4 target is attachable without upload; BF16 PLE (~100 GB) must
fit host RAM on the Kaggle L4 machine (~188 GB stated) next to everything else — check, or prefer an FP8-PLE source
(albucino W4A16-FP8PLE on HF; RadixArk NVFP4 via keithtyser already has FP8 PLE).
