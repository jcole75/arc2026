"""A tiny random Flash-Next (``qwen4_exp``) and a synthetic checkpoint in the real on-disk layout, for CPU tests and ``--tiny`` dry runs.

Layout written by :func:`write_checkpoint` (same names as the GH200 files):

* ``<dir>/dense/model-0000{1,2}.safetensors`` + ``model.safetensors.index.json``: every non-expert tensor of
  ``Qwen4ExpForConditionalGeneration`` (vision, PLE n-gram table split into ``split_ngram_parts`` shards ``ngram_embedding.shard_{i}.weight``,
  routers, shared experts, lm_head) plus a few ``mtp.*`` tensors that the loader must ignore;
* ``<dir>/experts/L{NN}.safetensors`` + ``L{NN}.json``: the ``arc3-intel-expert-cache-v1`` expert cache (router + per-expert GPTQ
  ``qweight/qzeros/scales``, sym int4 g128);
* ``<dir>/config/config.json``: the model config.

:func:`reference_model` returns the plain transformers model with the same weights and its routed experts set to the dequantised W4 values,
so the loader's teacher must reproduce it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.router_kd import checkpoint as ck
from scripts.router_kd import w4_experts as w4

H, I = 128, 128          # hidden, expert intermediate (multiples of the W4 group 128)
N_EXPERTS, TOP_K, LAYERS = 8, 2, 4


def text_config_dict(**over) -> dict[str, Any]:
    d = dict(hidden_size=H, num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
             indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4,
             linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
             num_experts=N_EXPERTS, num_experts_per_tok=TOP_K, moe_intermediate_size=I, shared_expert_intermediate_size=64,
             hc_count=2, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=32, ngram_vocab_size_base=1000, split_ngram_parts=4,
             vocab_size=512, eos_token_id=1, bos_token_id=1, output_gate_type="sigmoid", full_attention_interval=4, max_position_embeddings=4096,
             rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1],
                              "mrope_interleaved": True})
    d.update(over)
    return d


def vision_config_dict() -> dict[str, Any]:
    return dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=H, patch_size=4, spatial_merge_size=2,
                temporal_patch_size=2, num_position_embeddings=16)


IMAGE_TOKEN, VIDEO_TOKEN, VISION_START, VISION_END = 500, 501, 502, 503


def config(**text_over):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig  # noqa: PLC0415

    return Qwen4ExpConfig(text_config=text_config_dict(**text_over), vision_config=vision_config_dict(), image_token_id=IMAGE_TOKEN,
                          video_token_id=VIDEO_TOKEN, vision_start_token_id=VISION_START, vision_end_token_id=VISION_END)


def _packed_expert(rng, k: int, n: int) -> dict[str, Any]:
    import torch  # noqa: PLC0415

    q = rng.integers(0, 16, size=(k, n))
    w = np.zeros((k // 8, n), np.uint32)
    for i in range(8):
        w |= (q[i::8].astype(np.uint32) & 0xF) << np.uint32(4 * i)
    z = np.full((k // w4.GROUP, n), 7)
    zw = np.zeros((k // w4.GROUP, n // 8), np.uint32)
    for i in range(8):
        zw |= (z[:, i::8].astype(np.uint32) & 0xF) << np.uint32(4 * i)
    s = rng.uniform(0.004, 0.02, size=(k // w4.GROUP, n)).astype(np.float32)
    return {"qweight": torch.from_numpy(w.view(np.int32).copy()), "qzeros": torch.from_numpy(zw.view(np.int32).copy()),
            "scales": torch.from_numpy(s).to(torch.bfloat16)}


def write_checkpoint(root: Path | str, *, seed: int = 0, **text_over) -> dict[str, Any]:
    """Random weights -> the on-disk layout above.  Returns {"root", "config", "state"} (``state``: the dense float32 state dict used)."""
    import torch  # noqa: PLC0415
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M  # noqa: PLC0415

    root = Path(root)
    (root / "dense").mkdir(parents=True, exist_ok=True)
    (root / "experts").mkdir(parents=True, exist_ok=True)
    (root / "config").mkdir(parents=True, exist_ok=True)
    cfg = config(**text_over)
    cfg.save_pretrained(root / "config")
    torch.manual_seed(seed)
    model = M.Qwen4ExpForConditionalGeneration(cfg).float()
    gen = torch.Generator().manual_seed(seed + 1)
    state = {}
    for name, t in model.state_dict().items():
        if ".mlp.experts." in name:
            continue
        if t.is_floating_point():
            noise = torch.randn(t.shape, generator=gen) * (0.5 if name.endswith("mlp.gate.weight") else 0.05)
            t = (t + noise).to(torch.bfloat16).float()   # bf16-representable, like the real BF16 checkpoint
        state[name] = t
    tc = cfg.text_config
    parts = tc.split_ngram_parts
    dense: dict[str, Any] = {}
    for name, t in state.items():
        if name.endswith("ngram_embedding.weight"):
            for i, chunk in enumerate(torch.chunk(t, parts, dim=0)):
                dense[name.replace("ngram_embedding.weight", f"ngram_embedding.shard_{i}.weight")] = chunk.to(torch.bfloat16)
        elif "rotary" in name and "inv_freq" in name:
            continue
        else:
            dense[name] = t.to(torch.bfloat16) if t.is_floating_point() else t
    dense["mtp.layers.0.mlp.gate.weight"] = torch.zeros(tc.num_experts, tc.hidden_size, dtype=torch.bfloat16)
    dense["mtp.fc_hidden.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    names = sorted(dense)
    half = len(names) // 2
    wm = {}
    for fi, chunk in enumerate((names[:half], names[half:])):
        fname = f"model-0000{fi + 1}.safetensors"
        ck.write_safetensors(root / "dense" / fname, {n: dense[n] for n in chunk})
        wm.update({n: fname for n in chunk})
    (root / "dense" / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    rng = np.random.default_rng(seed + 2)
    for layer in range(tc.num_hidden_layers):
        tensors = {w4.ROUTER_NAME.format(layer=layer): dense[f"model.language_model.layers.{layer}.mlp.gate.weight"]}
        for e in range(tc.num_experts):
            for proj, (k, n) in (("gate_proj", (tc.hidden_size, tc.moe_intermediate_size)), ("up_proj", (tc.hidden_size, tc.moe_intermediate_size)),
                                 ("down_proj", (tc.moe_intermediate_size, tc.hidden_size))):
                for part, t in _packed_expert(rng, k, n).items():
                    tensors[w4.EXPERT_NAME.format(layer=layer, expert=e, proj=proj, part=part)] = t
        path = root / "experts" / f"L{layer:02d}.safetensors"
        ck.write_safetensors(path, tensors)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        (root / "experts" / f"L{layer:02d}.json").write_text(json.dumps({"format": "arc3-intel-expert-cache-v1", "layer": layer,
                                                                        "bytes": path.stat().st_size, "file_sha256": digest}))
    return {"root": root, "config": cfg, "state": state}


def reference_model(info: dict[str, Any], dtype=None):
    """transformers' model with the checkpoint's dense weights and the dequantised W4 experts (float32 by default)."""
    import torch  # noqa: PLC0415
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M  # noqa: PLC0415

    root, cfg = Path(info["root"]), info["config"]
    model = M.Qwen4ExpForConditionalGeneration(cfg).float()
    sd = model.state_dict()
    for name, t in info["state"].items():
        sd[name] = t
    cache = ck.ExpertCache(root / "experts")
    tc = cfg.text_config
    for layer in range(tc.num_hidden_layers):
        bank = w4.stack_layer_experts(cache.getter(layer), layer, range(tc.num_experts))
        gu = torch.stack([bank.dense(e)[0].T for e in range(tc.num_experts)])
        dn = torch.stack([bank.dense(e)[1].T for e in range(tc.num_experts)])
        sd[f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"] = gu
        sd[f"model.language_model.layers.{layer}.mlp.experts.down_proj"] = dn
    model.load_state_dict(sd)
    model.eval()
    return model.to(dtype) if dtype is not None else model


def random_mask(n_experts: int = N_EXPERTS, layers: int = LAYERS, drop: int = 3, seed: int = 0) -> dict[int, list[int]]:
    """{layer: kept ids} dropping ``drop`` experts per layer."""
    rng = np.random.default_rng(seed)
    return {layer: sorted(set(range(n_experts)) - set(rng.choice(n_experts, drop, replace=False).tolist())) for layer in range(layers)}
