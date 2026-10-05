#!/usr/bin/env python3
"""Idempotent source patches for the local vLLM 0.30.0 venv used by the 3090 speed study (2026-10-04).

Every patch is gated by an environment variable, so an unpatched launch behaves exactly like stock vLLM.

1. ARC_EMBED_UVA=1 — Qwen3.5 input embedding (248,320 x 5,120 bf16 = 2.54 GB) lives in pinned host memory and is
   read through a UVA view. The lookup reads one 10 KB row per token over PCIe, so this is free at decode and
   lossless. (--cpu-offload-params cannot reach it: the UVA offloader only wraps decoder layers.)
2. ARC_MTP_SHARE_HEADS=1 — the MTP drafter is built without its own embed_tokens / lm_head and never loads the
   checkpoint's copies; load_eagle_model() then points it at the target's modules. Stock vLLM builds and loads
   both copies (3.8 GB) and only frees them after sharing, so the peak OOMs a 24 GB card.

usage: patch_vllm030.py [--venv /home/jcole75/vllm030-3090-env | --site <dir containing vllm/>]
Written against vLLM 0.30.0 exactly; every anchor is asserted, so a different version fails loudly instead of
patching the wrong place.
"""
import argparse
from pathlib import Path

MARK = "# ARC3090 patch"


def patch(path: Path, old: str, new: str, tag: str):
    src = path.read_text()
    if f"{MARK}: {tag}" in src:
        print(f"already applied: {tag}")
        return
    assert src.count(old) == 1, f"{tag}: anchor found {src.count(old)} times in {path}"
    path.write_text(src.replace(old, new))
    print(f"applied: {tag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--venv", default="/home/jcole75/vllm030-3090-env")
    ap.add_argument("--site", default=None, help="site-packages dir holding vllm/ (e.g. a pip --target dir); overrides --venv")
    args = ap.parse_args()
    site = Path(args.site) if args.site else Path(args.venv) / "lib/python3.12/site-packages"
    models = site / "vllm/model_executor/models"

    patch(models / "qwen3_5.py",
          """        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
        )

        def get_layer(prefix: str):""",
          f"""        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
        )
        import os  {MARK}: embed-uva
        if os.environ.get("ARC_EMBED_UVA") == "1":
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
            _w = self.embed_tokens.weight
            _cpu = torch.empty(_w.shape, dtype=_w.dtype, device="cpu").pin_memory()
            _w.data = get_accelerator_view_from_cpu_tensor(_cpu)
            _w._vllm_is_uva_offloaded = True
            logger.info("ARC_EMBED_UVA: embed_tokens %s in pinned host memory (UVA)", tuple(_w.shape))

        def get_layer(prefix: str):""",
          "embed-uva")

    mtp = models / "qwen3_5_mtp.py"
    patch(mtp,
          """        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
        )
""",
          f"""        import os  {MARK}: mtp-share-embed
        if os.environ.get("ARC_MTP_SHARE_HEADS") == "1":
            self.embed_tokens = None  # set to the target's module by load_eagle_model()
        else:
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
            )
""",
          "mtp-share-embed")
    patch(mtp,
          """        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(""",
          f"""        import os  {MARK}: mtp-share-lm-head
        if os.environ.get("ARC_MTP_SHARE_HEADS") == "1":
            self.lm_head = None  # set to the target's lm_head by load_eagle_model()
        elif get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(""",
          "mtp-share-lm-head")
    patch(mtp,
          """                elif any(key in name for key in ["embed_tokens", "lm_head"]):
                    if "embed_tokens" in name:""",
          f"""                elif any(key in name for key in ["embed_tokens", "lm_head"]):
                    import os  {MARK}: mtp-skip-head-weights
                    if os.environ.get("ARC_MTP_SHARE_HEADS") == "1":
                        continue
                    if "embed_tokens" in name:""",
          "mtp-skip-head-weights")

    # 3. R-SWA for Qwen3.5/3.8 full-attention layers: our own 0.28 adapter
    #    (patches/vllm-v0.28.0-qwen3next-rswa.patch) re-applied to 0.30. Inert unless the model config carries
    #    rswa_window; then the 16 full-attention layers see the prompt plus the last rswa_window generated tokens and
    #    the KV manager evicts the gap blocks (the 48 Gated DeltaNet layers still carry the full history).
    nxt = models / "qwen3_next.py"
    patch(nxt,
          "from vllm.model_executor.layers.attention import Attention\n",
          f"from vllm.model_executor.layers.attention import Attention\n"
          f"from vllm.model_executor.layers.attention.rswa_attention import RSWAAttention  {MARK}: rswa-import\n",
          "rswa-import")
    patch(nxt,
          """        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_type=attn_type,
            **{""",
          f"""        rswa_window = model_config.rswa_window if model_config is not None else None  {MARK}: rswa-attn
        if rswa_window is not None and (rswa_window <= 0 or attn_type != AttentionType.DECODER):
            raise ValueError(f"R-SWA needs a positive window on causal layers, got {{rswa_window}}")
        attention_cls = RSWAAttention if rswa_window is not None else Attention
        rswa_kwargs = {{"rswa_window": rswa_window}} if rswa_window is not None else {{}}
        self.attn = attention_cls(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{{prefix}}.attn",
            attn_type=attn_type,
            **rswa_kwargs,
            **{{""",
          "rswa-attn")

    # 4. R-SWA crash fix: after a preemption the Triton metadata builder's num_reqs can exceed the number of
    #    prompt lengths in the batch (5 vs 6 seen on 2026-10-04 22:38), and copy_() raised a size mismatch that
    #    killed the engine. Copy the lengths that exist and zero the padded tail.
    tri = site / "vllm/v1/attention/backends/triton_attn.py"
    patch(tri,
          """            persistent_prefix_lens = self.persistent_rswa_prefix_lens[:num_reqs]
            persistent_prefix_lens.copy_(rswa_prefix_lens[:num_reqs])""",
          f"""            persistent_prefix_lens = self.persistent_rswa_prefix_lens[:num_reqs]
            _n = min(num_reqs, rswa_prefix_lens.shape[0])  {MARK}: rswa-prefix-lens
            persistent_prefix_lens[:_n].copy_(rswa_prefix_lens[:_n])
            if _n < num_reqs:
                persistent_prefix_lens[_n:].zero_()""",
          "rswa-prefix-lens")

    # 5. R-SWA gap skip in the Triton unified-attention kernel. Upstream disables tile pruning under R-SWA
    #    (can_prune_sliding = not USE_R_SWA), so every step still loops over all tiles up to seq_len and only masks
    #    the evicted gap: attention cost keeps growing with depth although the KV is gone (7 streams fell from
    #    ~225 to ~150 tok/s by ~20k depth). Visit only [0, prefix tiles) and [first window tile, end) by remapping a
    #    virtual tile index; 3D segments partition the virtual range (empty segments store M=-inf, which the
    #    segment reduce weights to zero). Per-element masking is unchanged, so the result is identical.
    uni = site / "vllm/v1/attention/ops/triton_unified_attention.py"
    patch(uni,
          """        mm_prefix_range_ptr,
        seq_idx,
    )

    # iterate through tiles (now limited to the sliding window range)
    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t""",
          f"""        mm_prefix_range_ptr,
        seq_idx,
    )

    rswa_pre_tiles = 0  {MARK}: rswa-gap-skip
    rswa_gap = 0
    if USE_R_SWA:
        rswa_pre_tiles = cdiv_fn(tl.load(rswa_prefix_lens_ptr + seq_idx), TILE_SIZE)
        rswa_q_lo = context_len + q_block_local_idx * BLOCK_Q
        rswa_win_tile = tl.maximum(rswa_q_lo - R_SWA_WINDOW + 1, 0) // TILE_SIZE
        rswa_gap = tl.maximum(rswa_win_tile - rswa_pre_tiles, 0)
        rswa_num_v = cdiv_fn(max_seq_prefix_len, TILE_SIZE) - rswa_gap
        if IS_3D:
            loop_lo = segm_idx * tiles_per_segment
            loop_hi = tl.minimum((segm_idx + 1) * tiles_per_segment, rswa_num_v)
        else:
            loop_lo = 0
            loop_hi = rswa_num_v

    # iterate through tiles (now limited to the sliding window range)
    for jj in range(loop_lo, loop_hi):
        if USE_R_SWA:
            j = jj + rswa_gap * (jj >= rswa_pre_tiles).to(tl.int32)
        else:
            j = jj
        seq_offset = j * TILE_SIZE + offs_t""",
          "rswa-gap-skip")

    # 6. R-SWA for the MTP drafter. The speculator builds its draft-step attention metadata without
    #    rswa_prefix_lens, so the MTP layer's attention ran plain causal attention over every token up to seq_len,
    #    including evicted gap blocks that now hold the null block's zeros: O(depth) work per draft step and a
    #    diluted draft (the target still verifies every token, so outputs stay exact). Hand the target batch's
    #    prompt lengths to the speculator and pass them through.
    gpu = site / "vllm/v1/worker/gpu"
    patch(gpu / "model_runner.py",
          """            prompt_lens = self.req_states.prompt_len.gpu[idx_mapping]
""",
          f"""            prompt_lens = self.req_states.prompt_len.gpu[idx_mapping]
            if self.speculator is not None:  {MARK}: rswa-draft-prefix-runner
                self.speculator._arc_rswa_prompt_lens = prompt_lens
""",
          "rswa-draft-prefix-runner")
    patch(gpu / "spec_decode/speculator.py",
          """            seq_lens_cpu_upper_bound=draft_seq_lens_cpu_upper_bound,
            is_prefilling=self.draft_is_prefilling[:num_reqs],
        )
        return attn_metadata""",
          f"""            seq_lens_cpu_upper_bound=draft_seq_lens_cpu_upper_bound,
            is_prefilling=self.draft_is_prefilling[:num_reqs],
            rswa_prefix_lens=getattr(self, "_arc_rswa_prompt_lens", None),  {MARK}: rswa-draft-prefix-speculator
        )
        return attn_metadata""",
          "rswa-draft-prefix-speculator")

    # 7. ARC_TRITON_3D_MAXQ=N: let the split-KV ("3D") Triton kernel take decode batches whose queries are up to N
    #    tokens (MTP verify = 1 + k), not only single-token decodes, when the per-token segment buffers have room
    #    (rows = seq_threshold_3D). Upstream sends every q_len > 1 batch to the 2D kernel, which runs one program per
    #    (q-block, kv head) over the whole visible KV — 84 programs for 7 streams on an 82-SM card (vLLM #59054).
    #    The reduce kernel and the per-row causal/R-SWA masks already work per query token.
    patch(uni,
          """        or max_seqlen_q > 1
        or num_seqs > seq_threshold_3D
        or is_batch_invariant
    )""",
          f"""        or (max_seqlen_q > 1 and not (max_seqlen_q <= _ARC_3D_MAXQ  {MARK}: triton-3d-multiq
                                      and q.shape[0] <= softmax_segm_output.shape[0]))
        or num_seqs > seq_threshold_3D
        or is_batch_invariant
    )""",
          "triton-3d-multiq")
    patch(uni,
          "def unified_attention(\n",
          f"import os as _arc_os  {MARK}: triton-3d-multiq-env\n"
          f"_ARC_3D_MAXQ = int(_arc_os.environ.get(\"ARC_TRITON_3D_MAXQ\", \"1\"))\n\n\n"
          "def unified_attention(\n",
          "triton-3d-multiq-env")

    # 8. R-SWA through CUDA graphs. Graph capture runs on dummy batches whose prompt_lens is None, so the builder
    #    returned rswa_prefix_lens=None and every captured attention launch was compiled with USE_R_SWA=False: at
    #    replay the target layers ran plain causal attention over the whole sequence, including evicted gap blocks
    #    (null block, zeros). Memory was bounded but the math was not R-SWA, and cost grew with depth (torch
    #    profiler 2026-10-05: 2.1 ms/call shallow -> 4.0 ms deep, 65% of GPU time). Give dummy batches zero prefix
    #    lengths so the captured kernels take the R-SWA path and read the persistent prefix-length buffer.
    patch(tri,
          """        rswa_prefix_lens = common_attn_metadata.rswa_prefix_lens
""",
          f"""        rswa_prefix_lens = common_attn_metadata.rswa_prefix_lens
        if self.rswa_window is not None and rswa_prefix_lens is None:  {MARK}: rswa-cudagraph
            rswa_prefix_lens = torch.zeros(num_reqs, dtype=torch.int32, device=self.device)
""",
          "rswa-cudagraph")

    # 9. ARC_PTH_ALIGN16=1: 16-byte-aligned packing for int8/fp8 per-token-head KV. Upstream packs
    #    [K(256 B) | k_scale(4 B) | V(256 B) | v_scale(4 B)], so V rows start at byte 260 and head rows are 520 B apart:
    #    no 16-byte vector loads. Padding each half to 272 B makes the Triton attention 2.1x faster per call
    #    (microbench_pth_layout.py: 1.43 -> 0.68 ms at 9k) for +4.6% KV bytes. Both the write and read kernels take
    #    strides from the cache views, so only the content size and the scale-view offsets change.
    patch(tri,
          """        content = (hs_k + hs_v) * get_dtype_size(spec.dtype) + 2 * scale_bytes""",
          f"""        if (__import__("os").environ.get("ARC_PTH_ALIGN16") == "1"  {MARK}: pth-align16-spec
                and mode in (KVQuantMode.INT8_PER_TOKEN_HEAD, KVQuantMode.FP8_PER_TOKEN_HEAD)):
            scale_bytes = 16
        content = (hs_k + hs_v) * get_dtype_size(spec.dtype) + 2 * scale_bytes""",
          "pth-align16-spec")
    patch(tri,
          """        scale_pad = get_dtype_size(torch.float32) // dtype_sz  # e.g. 4""",
          f"""        scale_pad = get_dtype_size(torch.float32) // dtype_sz  # e.g. 4
        if (__import__("os").environ.get("ARC_PTH_ALIGN16") == "1"  {MARK}: pth-align16-views
                and self._kv_quant_mode in (KVQuantMode.INT8_PER_TOKEN_HEAD, KVQuantMode.FP8_PER_TOKEN_HEAD)):
            scale_pad = 16 // dtype_sz""",
          "pth-align16-views")

    # 10. With patch 7's multi-query 3D path, give each sequence's verify tokens one q-block
    #     (BLOCK_M = next_pow2(q_len * GQA group), the vLLM #59054 / PR #59085 approach). Patch 7 alone kept
    #     BLOCK_Q = 2, splitting a 3-token verify over two q-blocks, and was wrong for one R-SWA case.
    patch(uni,
          """    )

    # The kernel signature is the same for 2D and 3D — only the launch""",
          f"""    )
    if use_3d and max_seqlen_q > 1:  {MARK}: triton-3d-oneblock
        BLOCK_M = triton.next_power_of_2(max_seqlen_q * num_queries_per_kv)
        BLOCK_Q = BLOCK_M // num_queries_per_kv
        total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs

    # The kernel signature is the same for 2D and 3D — only the launch""",
          "triton-3d-oneblock")

    # 11. ARC_RSWA_PREFIX_CAP=N: R-SWA inherits full-attention sizing, so the startup check demands a pool that holds
    #     max_model_len tokens per request, although R-SWA keeps at most prompt + window (+ one in-flight chunk). With
    #     the env set, size an R-SWA request as min(max_model_len, N + window + max_in_flight_tokens) — enough for
    #     prompts up to N tokens — so uncapped ARC attempts (245,760 tokens) can run with --max-model-len 262144 on
    #     the 3090. Runtime admission is unchanged (it only reserves the prompt's blocks).
    kvi = site / "vllm/v1/kv_cache_interface.py"
    patch(kvi,
          """            rswa_window=rswa_windows.pop(),
        )
""",
          f"""            rswa_window=rswa_windows.pop(),
        )

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:  {MARK}: rswa-prefix-cap
        import os
        cap = os.environ.get("ARC_RSWA_PREFIX_CAP")
        if not cap:
            return super().max_memory_usage_bytes(vllm_config)
        max_len = min(vllm_config.model_config.max_model_len,
                      int(cap) + self.rswa_window + vllm_config.max_in_flight_tokens)
        return cdiv(max_len, self.block_size) * self.page_size_bytes
""",
          "rswa-prefix-cap")


if __name__ == "__main__":
    main()
