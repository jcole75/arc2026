# Public leads for an L4 / vLLM throughput bug (searched 2026-10-12 20:20 CT)

No public source describes the "serving-library bug" a competitor reportedly fixed (that attribution itself is
unverified). Leads worth checking against our stack (vLLM 0.30, unsloth Qwen3.8-27B NVFP4, TP4 on 4×L4, MTP-2):
1. vllm#52688: does num_speculative_tokens>1 reuse only MTP layer 0 for qwen3_5_mtp? If so MTP-2's second draft is
   weak; compare MTP-1 vs MTP-2 acceptance and tok/s on L4.
2. vllm#52480: qwen3_5_mtp drafter loads with the wrong effective world size at TP≥2 (crash in their case). Check our
   drafter's TP/world size in the startup log at TP4; a silent mis-shard would show as low acceptance.
3. Model cards for Qwen3.8-27B NVFP4: if the bf16 MTP head is treated as NVFP4, drafting silently gets 0% acceptance
   and is slower than no MTP; keep `mtp.*` in quantization_config.ignore (ARC-3 measured 0.60–0.75 acceptance on the
   GH200, so probably fine, but check on L4).
4. SM89 has FP8 tensor cores but no FP4: NVFP4 runs as Marlin weight-only dequant on L4. An FP8 (W8A8) 27B would use
   L4's FP8 tensor cores; worth a tok/s comparison (accuracy: FP8 is the reference precision).
5. vLLM logs which kernel each linear layer uses; vllm#47749-style backend-selection bugs pick slower paths silently.
6. vllm#49548: dynamic speculative decoding collapses throughput at batch thresholds (we use static K; confirm).
7. hanxiao/Qwen3.8-27B-UD-Q4_K_XL-L4: a one-line CUDA kernel-routing patch worth 16% decode on a single L4
   (llama.cpp, not vLLM) — shows L4 kernel selection matters.
8. llama.cpp#27623: decode collapse past ~80K context positions (llama.cpp only; check vLLM tok/s by depth).
