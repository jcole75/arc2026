#!/usr/bin/env python3
"""CPU/meta inventory of the pinned C24 SGLang wheel. Never initialize CUDA.

Run with the existing stock-wheel environment and CUDA_VISIBLE_DEVICES=''.
Inputs are config/quantization JSON and frozen masks, never tensor data. Outputs
belong outside git. CUDA handles/groups, the host-table allocator and the CUDA
repack kernel are mocked; real model constructors and scale transforms execute.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import c24_sglang_canary as canary
import c24_sglang_prune as prune


def category(name):
    if name.endswith("ngram_embedding.weight"):
        return "host_ple_table"
    if ".experts." in name:
        return "moe_" + name.rsplit(".", 1)[-1]
    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        return "embedding_and_head"
    if "cos_sin_cache" in name:
        return "rope_cache"
    if "hyper_connection" in name:
        return "hyperconnections"
    if ".ple." in name:
        return "ple_other"
    if ".mlp.gate." in name:
        return "router"
    if ".mlp." in name:
        return "shared_expert"
    if ".linear_attn." in name:
        return "gdn"
    if any(part in name for part in (".self_attn.", ".qkv_proj.", ".o_proj.", ".q_norm.",
                                    ".k_norm.", ".indexer.", ".attn.", ".rotary_emb.")):
        return "qsa_attention_and_indexer"
    return "other"


def inventory(model):
    """Every registered slot, including aliases, plus direct tensor attributes."""
    import torch
    result, storages = [], {}
    for module_name, module in model.named_modules(remove_duplicate=False):
        for kind, registry in (("parameter", module._parameters), ("buffer", module._buffers),
                               ("tensor_attribute", vars(module))):
            for local, tensor in registry.items():
                if not isinstance(tensor, torch.Tensor):
                    continue
                name = (module_name + "." if module_name else "") + local
                key = tensor.untyped_storage()._cdata
                first = key not in storages
                if first:
                    storages[key] = name
                loc = "host" if category(name) == "host_ple_table" or tensor.device.type == "cpu" else "gpu"
                result.append(dict(name=name, kind=kind, shape=list(tensor.shape), dtype=str(tensor.dtype),
                    logical_bytes=tensor.numel() * tensor.element_size(), location=loc,
                    storage_owner=storages[key], unique_storage_bytes=tensor.untyped_storage().nbytes() if first else 0,
                    category=category(name), persistent=(kind != "buffer" or local not in module._non_persistent_buffers_set)))
    groups = defaultdict(int)
    for row in result:
        groups[row["category"]] += row["unique_storage_bytes"]
    return dict(tensors=result, unique_bytes_by_category=dict(sorted(groups.items())),
        gpu_bytes=sum(r["unique_storage_bytes"] for r in result if r["location"] == "gpu"),
        host_bytes=sum(r["unique_storage_bytes"] for r in result if r["location"] == "host"))


def storage_refs(model):
    """Weak storage references identify originals still alive outside the model."""
    import torch
    from torch.multiprocessing.reductions import StorageWeakRef
    refs = {}
    for module_name, module in model.named_modules():
        for registry in (module._parameters, module._buffers, vars(module)):
            for name, tensor in registry.items():
                if isinstance(tensor, torch.Tensor) and not (module_name + "." + name).endswith("ngram_embedding.weight"):
                    storage = tensor.untyped_storage()
                    refs[storage._cdata] = (StorageWeakRef(storage), storage.nbytes(), module_name + "." + name)
    return refs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--quant-config", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--ranks", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--mask-tags", nargs="+", choices=("25", "375", "50"), default=["25", "375", "50"])
    p.add_argument("--variants", nargs="+", choices=("stock", "c26"), default=["stock", "c26"])
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        p.error("set CUDA_VISIBLE_DEVICES='' explicitly; this audit is CPU only")
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("refusing an already-initialized CUDA process")
    # Select CUDA/L4 constructor branches while making all real device access
    # impossible. Every tensor defaults to meta; explicit host tables are mocked.
    def forbidden(*a, **kw):
        raise AssertionError("C26 audit forbids CUDA initialization")
    torch.cuda._lazy_init = forbidden
    torch.cuda.is_available = lambda: True
    torch.cuda.current_device = lambda: 0
    torch.cuda.get_device_capability = lambda *a, **kw: (8, 9)
    torch.cuda.get_device_properties = lambda *a, **kw: SimpleNamespace(
        major=8, minor=9, multi_processor_count=58, name="NVIDIA L4", total_memory=23659151360)
    from sglang.srt.runtime_context import get_context, get_parallel, set_stream
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
    from sglang.srt.models import qwen4_exp as model_module
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
    from sglang.srt.layers.quantization import modelopt_quant as quant_module
    from sglang.srt.layers.quantization import marlin_utils_fp4 as fp4
    from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod
    from sglang.srt.layers.moe import initialize_moe_config

    base = args.config.read_bytes()
    if hashlib.sha256(base).hexdigest() != prune.CONFIG_SHA:
        raise ValueError("wrong checkpoint config")
    if hashlib.sha256(Path(model_module.__file__).read_bytes()).hexdigest() != prune.MODEL_SHA:
        raise ValueError("wrong model implementation")
    original_quant_source = Path(quant_module.__file__).read_text()
    patched = ast.parse(canary.patch_moe(original_quant_source))
    patched_class = next(n for n in patched.body if isinstance(n, ast.ClassDef)
                         and n.name == "ModelOptNvFp4FusedMoEMethod")
    old_class = quant_module.ModelOptNvFp4FusedMoEMethod

    # The only skipped numerical decisions are nonnegative/allclose checks on
    # unloaded meta values and KV scalar values; none changes tensor geometry.
    scale_fn = next(n for n in ast.parse(Path(fp4.__file__).read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "nvfp4_marlin_process_scales")
    scale_fn.body = scale_fn.body[1:]  # drop the nonnegative warning condition
    exec(compile(ast.Module(body=[scale_fn], type_ignores=[]), "meta-scale-check-only.py", "exec"), fp4.__dict__)
    def fake_kernel(*, b_q_weight, perm, size_k, size_n, num_bits):
        assert num_bits == 4
        return torch.empty((size_k // 16, size_n * 2), dtype=b_q_weight.dtype, device="meta")
    fp4.gptq_marlin_repack = fake_kernel
    torch.set_default_dtype(torch.bfloat16)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for variant in args.variants:
        if variant == "c26":
            exec(compile(ast.Module(body=[patched_class], type_ignores=[]), "c26-modelopt-class.py", "exec"), quant_module.__dict__)
        else:
            quant_module.ModelOptNvFp4FusedMoEMethod = old_class
        for tag, count in (("25", 384), ("375", 320), ("50", 256)):
            if tag not in args.mask_tags:
                continue
            mask = args.masks / ("prune" + tag + ".json")
            mask_sha = hashlib.sha256(mask.read_bytes()).hexdigest()
            plan = prune.load_plan(mask, mask_sha)
            assert plan["count"] == count
            for rank in args.ranks:
                gc.collect()
                if rank not in range(4):
                    raise ValueError("TP/EP ranks must be 0..3")
                cfg = json.loads(base)
                cfg["language_model_only"] = True
                cfg["text_config"].update(num_experts=count, ple_offload_embedding=True,
                    ple_offload_backend="pinned", mamba_ssm_dtype="bfloat16")
                conf = Qwen4ExpConfig(**cfg)
                sa = ServerArgs(model_path=str(args.config.parent), tp_size=4, ep_size=4,
                    moe_runner_backend="auto" if variant == "stock" else "marlin", moe_a2a_backend="none",
                    dtype="bfloat16", ple_offload_embedding=True, mamba_ssm_dtype="bfloat16",
                    device="cuda", disable_shared_experts_fusion=False, boundary_reduction="rs+rsv")
                get_context().set_server_args(sa)
                initialize_moe_config()
                group = SimpleNamespace(world_size=4, rank_in_group=rank, is_first_rank=rank == 0,
                    is_last_rank=rank == 3, device_group=None, cpu_group=None)
                pp = SimpleNamespace(world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True)
                get_parallel().override_permanently(tp_rank=rank, pp_rank=0, attn_tp_rank=rank,
                    attn_dp_rank=0, moe_ep_rank=rank, moe_tp_rank=0, moe_dp_rank=0,
                    tp_group=group, pp_group=pp, attn_tp_group=group, moe_ep_group=group,
                    moe_tp_group=SimpleNamespace(world_size=1, rank_in_group=0))
                set_stream("alt", SimpleNamespace())
                quant = quant_module.ModelOptFp4Config.from_config(json.loads(args.quant_config.read_text()))
                quant.packed_modules_mapping = model_module.Qwen4ExpForConditionalGeneration.packed_modules_mapping
                assert not quant.can_fuse_shared_expert()  # BF16 shared expert is explicitly excluded.
                with ExitStack() as stack:
                    stack.enter_context(patch.object(torch.cuda, "Stream", return_value=SimpleNamespace()))
                    # HC and GDN norms explicitly use the accelerator's current
                    # device, overriding torch.device('meta'). Route that handle
                    # to meta as well; otherwise hidden CUDA looks like CPU.
                    stack.enter_context(patch.object(torch, "get_device_module", return_value=SimpleNamespace(
                        current_device=lambda: torch.device("meta"), Stream=lambda: SimpleNamespace())))
                    # A MagicMock records its Tensor arguments and would itself
                    # retain every original global-scale storage. Use a plain
                    # function so the lifetime audit observes the loader alone.
                    stack.enter_context(patch.object(torch, "allclose", new=lambda *a, **kw: True))
                    stack.enter_context(patch.object(model_module, "allocate_ple_host_table",
                        side_effect=lambda **kw: torch.empty(kw["shape"], dtype=kw["dtype"], device="meta")))
                    stack.enter_context(patch.object(model_module, "make_ple_file_prefetcher", return_value=None))
                    stack.enter_context(patch.object(model_module, "make_ple_file_rss_trimmer", return_value=None))
                    stack.enter_context(torch.device("meta"))
                    model = model_module.Qwen4ExpForConditionalGeneration(conf, quant)
                    before = inventory(model)
                    originals = storage_refs(model)
                    for module in model.modules():
                        if isinstance(module, Qwen3_5GatedDeltaNet):
                            module.finalize_fused_in_proj()
                    for module in model.modules():
                        method = getattr(module, "quant_method", None)
                        if method is not None and not isinstance(method, BaseKVCacheMethod):
                            method.process_weights_after_loading(module)
                    after = inventory(model)
                    current = storage_refs(model)
                    orphaned = [(name, size) for key, (ref, size, name) in originals.items()
                                if key not in current and not ref.expired()]
                    gc.collect()
                    orphaned_after_gc = [(name, size) for key, (ref, size, name) in originals.items()
                                         if key not in current and not ref.expired()]
                filename = f"{variant}-prune{tag}-rank{rank}.json"
                obj = dict(variant=variant, rank=rank, tp=4, ep=4, experts=count, experts_per_rank=count // 4,
                    mask_sha256=mask_sha, original_expert_ids_by_layer={str(i): plan["kept"][i][rank * (count // 4):(rank + 1) * (count // 4)] for i in range(48)},
                    constructed=before, postprocessed=after,
                    original_storage_retained_outside_model=orphaned,
                    original_storage_retained_after_gc=orphaned_after_gc)
                (args.output_dir / filename).write_text(json.dumps(obj, indent=2) + "\n")
                summaries.append({k: v for k, v in obj.items() if k not in ("constructed", "postprocessed", "original_expert_ids_by_layer",
                    "original_storage_retained_outside_model", "original_storage_retained_after_gc")}
                    | dict(file=filename, constructed_gpu_bytes=before["gpu_bytes"], final_gpu_bytes=after["gpu_bytes"],
                        host_bytes=after["host_bytes"], categories=after["unique_bytes_by_category"],
                        original_storage_retained_bytes=sum(size for _, size in orphaned),
                        original_storage_retained_after_gc_bytes=sum(size for _, size in orphaned_after_gc)))
                print(json.dumps(summaries[-1]), flush=True)
                del model, before, after, obj, module, method
    result = dict(classification="actual stock constructors on meta, fake TP4/EP4 L4 handles; no weights or CUDA execution",
        config_sha256=prune.CONFIG_SHA, quant_config_sha256=hashlib.sha256(args.quant_config.read_bytes()).hexdigest(),
        source_sha256={"model": prune.MODEL_SHA, "modelopt": canary.MODELOPT_SHA, "marlin_fp4": canary.MARLIN_FP4_SHA},
        mocks=["CUDA capability/properties/streams; _lazy_init forbidden", "TP4/EP4/PP1 groups", "PLE host table allocation to meta",
               "CUDA gptq repack output metadata", "unloaded scale positivity/allclose and KV scalar value checks"],
        torch_version=torch.__version__, cases=summaries)
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
