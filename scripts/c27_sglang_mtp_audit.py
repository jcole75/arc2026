#!/usr/bin/env python3
"""CPU/meta check of the stock drafter constructor, matching and loader shapes.

Use the existing C24 stock-wheel environment with CUDA_VISIBLE_DEVICES=''.
No model tensors are read; CUDA initialization raises. The Marlin repack kernel
is a shape-only stand-in. This is source/geometry evidence, not L4 execution.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from c27_sglang_mtp import CONFIG_SHA, INDEX_SHA, draft_config, observe_draft
from c26_sglang_memory_audit import inventory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        p.error("CUDA_VISIBLE_DEVICES must be explicitly empty")
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA must never be initialized")
    def forbidden(*a, **kw):
        raise AssertionError("C27 CPU audit forbids CUDA initialization")
    torch.cuda._lazy_init = forbidden
    torch.cuda.is_available = lambda: True
    torch.cuda.current_device = lambda: 0
    torch.cuda.get_device_capability = lambda *a, **kw: (8, 9)
    torch.cuda.get_device_properties = lambda *a, **kw: SimpleNamespace(
        major=8, minor=9, multi_processor_count=58, name="NVIDIA L4", total_memory=23659151360)
    from sglang.srt.runtime_context import get_context, get_parallel, set_stream
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
    from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
    from sglang.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16_moe as scheme
    from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod
    from sglang.srt.layers.moe import initialize_moe_config

    for name, expected in (("config.json", CONFIG_SHA), ("model.safetensors.index.json", INDEX_SHA)):
        assert hashlib.sha256((args.metadata_dir / name).read_bytes()).hexdigest() == expected
    cfg = draft_config(json.loads((args.metadata_dir / "config.json").read_text()))
    wm = json.loads((args.metadata_dir / "model.safetensors.index.json").read_text())["weight_map"]
    torch.set_default_dtype(torch.bfloat16)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for rank in range(4):
        sa = ServerArgs(model_path=str(args.metadata_dir), tp_size=4, ep_size=4,
            moe_runner_backend="auto", moe_a2a_backend="none", dtype="bfloat16",
            device="cuda", mamba_ssm_dtype="bfloat16", boundary_reduction="rs+rsv")
        get_context().set_server_args(sa)
        initialize_moe_config()
        group = SimpleNamespace(world_size=4, rank_in_group=rank,
            is_first_rank=rank == 0, is_last_rank=rank == 3, device_group=None, cpu_group=None)
        pp = SimpleNamespace(world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True)
        get_parallel().override_permanently(tp_rank=rank, pp_rank=0, attn_tp_rank=rank,
            attn_dp_rank=0, moe_ep_rank=rank, moe_tp_rank=0, moe_dp_rank=0,
            tp_group=group, pp_group=pp, attn_tp_group=group, moe_ep_group=group,
            moe_tp_group=SimpleNamespace(world_size=1, rank_in_group=0))
        set_stream("alt", SimpleNamespace())
        quant = CompressedTensorsConfig.from_config(cfg["quantization_config"])
        quant.packed_modules_mapping = Qwen4ExpForCausalLMMTP.packed_modules_mapping
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.cuda, "Stream", return_value=SimpleNamespace()))
            stack.enter_context(patch.object(torch, "get_device_module", return_value=SimpleNamespace(
                current_device=lambda: torch.device("meta"), Stream=lambda: SimpleNamespace())))
            stack.enter_context(torch.device("meta"))
            def repack(weight, perm, size_k, size_n, bits):
                assert bits == 4 and perm.numel() == 0
                return torch.empty((weight.shape[0], size_k // 16, size_n * 2), dtype=torch.int32)
            stack.enter_context(patch.object(scheme, "gptq_marlin_moe_repack", new=repack))
            stack.enter_context(patch.object(scheme, "marlin_make_workspace",
                new=lambda device, blocks: torch.empty(58 * blocks, dtype=torch.int32, device=device)))
            model = Qwen4ExpForCausalLMMTP(Qwen4ExpConfig(**cfg), quant)
            constructed = inventory(model)
            experts = model.model.layers[0].mlp.experts
            method = experts.scheme
            assert isinstance(method, scheme.CompressedTensorsWNA16MoE), type(method)
            assert method.group_size == 32 and method.num_bits == 4 and method.get_min_capability() <= 89
            # Exercise the actual inherited stock loader using meta-shaped zero
            # tensors. Shapes are derived from the constructed local parameters;
            # no serialized tensor bytes or hidden labels enter this audit.
            params = dict(model.named_parameters())
            shapes = {}
            for name in wm:
                if name == "lm_head.weight":
                    shapes[name] = (248320, 2560)
                elif name == "model.language_model.embed_tokens.weight":
                    shapes[name] = (248320, 2560)
                elif ".experts." in name:
                    proj, suffix = name.split(".experts.")[1].split(".")[1:]
                    n, k = (2560, 640) if proj == "down_proj" else (640, 2560)
                    shapes[name] = {"weight_packed": (n, k // 8), "weight_scale": (n, k // 32),
                                    "weight_shape": (2,)}[suffix]
                else:
                    mapped = name.replace("mtp.", "model.").replace("model.fc", "fc").replace("model.pre_fc", "pre_fc").replace(".self_attn", "")
                    if name.endswith("self_attn.o_proj.weight"):
                        shapes[name] = (2560, 24 * 256)
                    elif mapped in params:
                        shapes[name] = tuple(params[mapped].shape)
                    elif any(proj in name for proj in (".q_proj.", ".k_proj.", ".v_proj.")):
                        n = 24 * 256 if ".q_proj." in name else 2 * 256
                        if ".q_proj." in name:
                            n *= 2  # output gate
                        shapes[name] = (n, 2560)
                    elif ".shared_expert." in name:
                        shapes[name] = (2560, 640) if ".down_proj." in name else (640, 2560)
                    else:
                        raise AssertionError(f"unmapped draft tensor: {name}")
            def weights():
                for name in wm:
                    dtype = torch.int32 if name.endswith("weight_packed") else torch.bfloat16
                    if name.endswith("weight_shape"):
                        dtype = torch.int64
                    yield name, torch.empty(shapes[name], dtype=dtype)
            loaded = model.load_weights(weights())
            # The stock worker replaces lm_head from the target after loading;
            # act-order arrays are synthetic scratch and do not come from disk.
            unloaded = set(params) - loaded
            assert unloaded == {"lm_head.weight",
                "model.layers.0.mlp.experts.w13_weight_g_idx",
                "model.layers.0.mlp.experts.w2_weight_g_idx",
                "model.layers.0.mlp.experts.w13_g_idx_sort_indices",
                "model.layers.0.mlp.experts.w2_g_idx_sort_indices"}, unloaded
            for module in model.modules():
                m = getattr(module, "quant_method", None)
                if m is not None and not isinstance(m, BaseKVCacheMethod):
                    m.process_weights_after_loading(module)
            final = inventory(model)
            with patch("c24_sglang_canary.model_memory_receipt", new=lambda *a: None):
                observe_draft(model)
            # Share two full-vocab target tensors, as stock EagleDraftWorker
            # init_lm_head does. Report only the incremental draft allocations.
            shared = sum(params[n].numel() * params[n].element_size()
                         for n in ("model.embed_tokens.weight", "lm_head.weight"))
            row = dict(rank=rank, tp=4, ep=4, experts=512, local_experts=128,
                quant_method=type(method).__name__, min_capability=method.get_min_capability(),
                constructed_bytes=constructed["gpu_bytes"], final_before_sharing_bytes=final["gpu_bytes"],
                shared_embedding_head_bytes=shared, incremental_bytes=final["gpu_bytes"] - shared,
                loaded_parameter_names=sorted(loaded), indexed_tensors=len(wm),
                final_inventory=final)
            (args.output_dir / f"draft-rank{rank}.json").write_text(json.dumps(row, indent=2) + "\n")
            cases.append({k: v for k, v in row.items() if k not in ("final_inventory", "loaded_parameter_names")})
            print(json.dumps(cases[-1]), flush=True)
    result = dict(classification="stock constructor and loader on meta; fake L4 handles and Marlin kernel; no weights or CUDA",
        config_sha256=CONFIG_SHA, index_sha256=INDEX_SHA, cases=cases, cuda_initialized=torch.cuda.is_initialized())
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
