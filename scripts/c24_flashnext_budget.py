#!/usr/bin/env python3
"""C24 NVIDIA vs RadixArk desk budgets from JSON only, not tensor downloads.

Reuses C23c's payload/reserve/KV/state model. Prospective MXFP8 rows describe a
new loader/kernel route, not stock SGLang support. Marlin padding and allocation
peaks are explicitly outside ideal encoded payload, inside assumed reserve.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import c23c_flashnext_budget as base

HEADER_DIR = Path("/media/jcole75/8T/arc2026-data/kaggle-kernel-sources/c15_20261013/models/flash-next-base")


def precision_ledger(config, headers):
    recipes = config["quantization_config"]["quantized_layers"]
    matrices = []
    norm_elements = 0
    for name, tensor in headers.items():
        if name == "__metadata__" or "mtp" in name or "visual" in name:
            continue
        if "hc_norm.weight" in name or (".ple.norm_" in name and name.endswith(".weight")):
            norm_elements += math.prod(tensor["shape"])
        recipe = recipes.get(name.rsplit(".", 1)[0], {})
        if recipe.get("quant_algo") != "MXFP8" or not name.endswith(".weight"):
            continue
        if tensor["dtype"] != "BF16" or recipe["group_size"] != 32:
            raise ValueError("unrecognized dense conversion geometry")
        n, k = tensor["shape"]
        if ".self_attn.indexer." in name:
            rule, div = "replicated QSA indexer", 1
        elif ".self_attn.k_proj." in name or ".self_attn.v_proj." in name:
            rule, div = "two global KV heads", 2
        else:
            rule, div = "TP4 dense/shared/GDN", 4
        elements = n * k // div
        if n * k % div or elements % 32:
            raise ValueError("bad TP/group32 shape")
        matrices.append(dict(name=name, logical_shape=[n, k], partition=rule,
                             per_rank_elements=elements, bf16_bytes=2 * elements,
                             mxfp8_bytes=elements + elements // 32))
    if len(matrices) != 384 or norm_elements != 100 * 10240:
        raise ValueError("NVIDIA recipe/header inventory changed")
    return dict(matrices=len(matrices), logical_elements=sum(math.prod(r["logical_shape"]) for r in matrices),
                per_rank_elements=sum(r["per_rank_elements"] for r in matrices),
                bf16_bytes_per_rank=sum(r["bf16_bytes"] for r in matrices),
                mxfp8_bytes_per_rank=sum(r["mxfp8_bytes"] for r in matrices),
                norm_fp32_additional_bytes_per_rank=norm_elements * 2, details=matrices)


def calculate(config, index, header_dir=HEADER_DIR):
    headers = {}
    for p in header_dir.glob("header-model-bf16-*.safetensors.json"):
        headers.update(json.loads(p.read_text()))
    ledger = precision_ledger(config, headers)
    savings = ledger["bf16_bytes_per_rank"] - ledger["mxfp8_bytes_per_rank"]
    generic_marlin_scale_extra = ledger["per_rank_elements"] // 32
    norm = ledger["norm_fp32_additional_bytes_per_rank"]
    target = base.VISIBLE * base.UTILIZATION
    state = 32 * 2**20
    kv_context = 59008 * 6912
    rows = []
    for experts in (512, 448, 384):
        radix = base.nonexpert_bytes(experts) + base.expert_bytes(experts, "nvfp4")
        for label, weights, kv in [
            ("RadixArk / SGLang FP8 KV", radix, 6912),
            ("NVIDIA / all MXFP8 dequantized BF16 / SGLang FP8 KV", radix + norm, 6912),
            ("NVIDIA / prospective compact MXFP8 / SGLang FP8 KV", radix + norm - savings, 6912),
            ("NVIDIA / prospective generic FP8 Marlin BF16 scales / SGLang FP8 KV",
             radix + norm - savings + generic_marlin_scale_extra, 6912),
            ("NVIDIA / compact MXFP8 Marlin / vLLM BF16 QSA KV", radix + norm - savings, 13056),
        ]:
            pool = max(0, target - weights - 2.75 * 2**30)
            unit = 59008 * kv + state
            resident = max(0, math.floor(pool / unit))
            rows.append(dict(variant=label, experts=experts, pruned_percent=(512-experts) / 512 * 100,
                target_payload_gib=weights / 2**30, assumed_runtime_reserve_gib=2.75,
                cache_and_state_pool_gib=pool / 2**30, bytes_per_token_per_rank=kv,
                resident_59k=resident, required_per_resident_tok_s_for_300=(300 / resident if resident else None),
                mtp_steps=0, measured=False))
    suffix = Counter(k.rsplit(".", 1)[-1] for k in index["weight_map"])
    return dict(classification="JSON/header desk estimates; no new loaded fit, throughput or accuracy",
        visible_mib=23034, utilization=.97, page_rounded_context=59008,
        independent_state_allowance_mib=32, nvidia_index_tensor_bytes=index["metadata"]["total_size"],
        nvidia_index_tensor_gib=index["metadata"]["total_size"] / 2**30,
        nvidia_tensor_name_suffix_counts=dict(suffix), precision_ledger=ledger,
        ideal_compact_mxfp8_savings_bytes_per_rank=savings,
        ideal_compact_mxfp8_savings_gib_per_rank=savings / 2**30,
        generic_marlin_bf16_scale_extra_bytes_per_rank=generic_marlin_scale_extra,
        generic_marlin_savings_gib_per_rank=(savings - generic_marlin_scale_extra) / 2**30,
        host_ple=dict(radix_fp8_bytes=51200000000, nvidia_nvfp4_expanded_scale_payload_bytes=51200000000 * 9 // 16,
                      nvidia_bf16_dequant_bytes=51200000000 * 2,
                      note="Stock pinned-host PLE cannot use the NVFP4 layout; BF16 expansion is the conservative bridge. FP8 conversion changes precision."),
        caveats=["CSF disk compression is not a Marlin GPU scale-memory saving",
                 "NVIDIA norms add 2048000 bytes/rank relative to C23's BF16 payload ledger; runtime may already promote some norms",
                 "MXFP8 encoded payload omits tile padding, repacking scratch and duplicate buffers; not a loaded fit",
                 "SGLang 0.5.21 has no SM89 MXFP8 GEMM or native NVFP4 pinned-host PLE path",
                 "vLLM 0.30 retains BF16 QSA cache even with compact MXFP8 weights"], rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nvidia-config", type=Path, default=Path("/tmp/c24-source-audit-20261016/nvidia/config.json"))
    p.add_argument("--nvidia-index", type=Path, default=Path("/tmp/c24-source-audit-20261016/nvidia/model.safetensors.index.json"))
    p.add_argument("--bf16-header-dir", type=Path, default=HEADER_DIR)
    p.add_argument("--markdown", action="store_true")
    a = p.parse_args()
    data = calculate(json.loads(a.nvidia_config.read_text()), json.loads(a.nvidia_index.read_text()), a.bf16_header_dir)
    if not a.markdown:
        print(json.dumps(data, indent=2))
    else:
        print("| Variant | Pruned % | Payload GiB/rank | Cache+state GiB/rank | Resident 59k | tok/s/stream needed for 300 |")
        print("|---|---:|---:|---:|---:|---:|")
        for r in data["rows"]:
            rate = r["required_per_resident_tok_s_for_300"]
            print(f"| {r['variant']} | {r['pruned_percent']:g} | {r['target_payload_gib']:.6f} | "
                  f"{r['cache_and_state_pool_gib']:.6f} | {r['resident_59k']} | {f'{rate:.3f}' if rate else 'N/A'} |")
