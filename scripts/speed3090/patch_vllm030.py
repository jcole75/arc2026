#!/usr/bin/env python3
"""Idempotent source patches for the local vLLM 0.30.0 venv used by the 3090 speed study (2026-10-04).

Every patch is gated by an environment variable, so an unpatched launch behaves exactly like stock vLLM.

1. ARC_EMBED_UVA=1 — Qwen3.5 input embedding (248,320 x 5,120 bf16 = 2.54 GB) lives in pinned host memory and is
   read through a UVA view. The lookup reads one 10 KB row per token over PCIe, so this is free at decode and
   lossless. (--cpu-offload-params cannot reach it: the UVA offloader only wraps decoder layers.)
2. ARC_MTP_SHARE_HEADS=1 — the MTP drafter is built without its own embed_tokens / lm_head and never loads the
   checkpoint's copies; load_eagle_model() then points it at the target's modules. Stock vLLM builds and loads
   both copies (3.8 GB) and only frees them after sharing, so the peak OOMs a 24 GB card.

usage: patch_vllm030.py [--venv /home/jcole75/vllm030-3090-env]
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
    args = ap.parse_args()
    models = Path(args.venv) / "lib/python3.12/site-packages/vllm/model_executor/models"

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
    tri = Path(args.venv) / "lib/python3.12/site-packages/vllm/v1/attention/backends/triton_attn.py"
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
    uni = Path(args.venv) / "lib/python3.12/site-packages/vllm/v1/attention/ops/triton_unified_attention.py"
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


if __name__ == "__main__":
    main()
