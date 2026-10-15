#!/usr/bin/env python3
"""Fetch pinned source/config TEXT for C23c; never weights, wheels or GPU code execution.

Writes only to --output-dir (default /tmp/c23c-source-audit-20261015). Optional
--stock-wheel verifies an already existing official wheel without installing it.
No credentials are read or sent. HF requests are pinned JSON/config/index files.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile
from zoneinfo import ZoneInfo

STOCK = "e00930c5489053f26d86b179cee0d087f846acbb"
FORK = "d00d88efc8d6281b12be4f4073126aec95038c55"
INTEL = "4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897"
ALBUCINO = "c6af9fee7ad2cb8ef44b534a99b8c1b81fb0f6da"
WHEEL_SHA = "ac300998eb6b1afcb2971b31317b66ef12891003bdf9d1a5c7e34f9d4e3dcf0d"
COMMON = [
    "srt/models/qwen4_exp.py", "srt/models/qwen4_exp_mtp.py",
    "srt/layers/attention/qwen_sparse_attn_backend.py",
    "srt/layers/attention/qsa/sparse_attn.py",
    "srt/layers/attention/qsa/mqa.py", "srt/layers/attention/qsa/qsa_indexer.py",
    "srt/layers/attention/linear/gdn_backend.py",
    "srt/layers/quantization/auto_round.py",
    "srt/layers/quantization/modelopt_quant.py", "srt/mem_cache/qsa_kv_pool.py",
]
STOCK_ONLY = [
    "srt/configs/qwen4_exp.py", "srt/arg_groups/model_overrides/qwen4_exp.py",
    "srt/layers/attention/attention_registry.py", "srt/models/qwen3_5_mtp.py",
    "srt/layers/attention/linear/kernels/gdn_triton.py",
    "srt/layers/attention/linear/kernels/gdn_flashinfer.py",
    "srt/layers/quantization/marlin_utils.py",
    "srt/layers/quantization/marlin_utils_fp4.py",
    "srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16_moe.py",
    "srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py",
    "srt/layers/quantization/gptq/schemes/gptq_moe.py",
    "srt/hardware_backend/gpu/quantization/gptq_kernels.py",
    "srt/layers/moe/fused_moe_triton/layer.py", "srt/layers/hyperconnection.py",
    "srt/mem_cache/memory_pool.py", "srt/mem_cache/kv_cache_configurator.py",
    "srt/model_executor/pool_configurator.py", "srt/arg_groups/attention_hook.py",
    "srt/speculative/eagle_worker_v2.py", "srt/speculative/pp_draft_embedding.py",
    "srt/arg_groups/speculative_hook.py", "srt/configs/model_config.py",
    "srt/arg_groups/fields/exec_.py", "srt/models/qwen4_exp_ple_table.py",
    "srt/server_args.py", "srt/arg_groups/model_hook.py",
    "srt/models/qwen3_vl.py", "kernels/ops/gemm/hc_mix.py",
    "srt/arg_groups/fields/parallel.py", "srt/arg_groups/fields/mm.py",
    "srt/layers/attention/qsa/kernel.py",
    "kernels/ops/attention/fast_topk.py",
    "kernels/jit/csrc/elementwise/fast_topk.cuh",
    "kernels/jit/csrc/attention/qsa_indexer.cuh",
    "srt/layers/quantization/compressed_tensors/compressed_tensors.py",
    "srt/layers/quantization/compressed_tensors/utils.py",
]
FORK_DOCS = [
    "README.md", "BUILD.md", "BACKENDS.md", "PROVENANCE.md",
    "MEMORY-AND-PERSISTENCE.md", "python/pyproject.toml",
    "docker/pennyroyal/constraints.txt", "scripts/pennyroyal/build-env.sh",
    "configs/pennyroyal/frspec/flash-next-64k.manifest.json",
]


def fetch(item, root):
    name, url = item
    # Only the explicit text allowlist above/below is accepted; a hard bound
    # also prevents an unexpected server response from becoming a bulk download.
    if not url.split("?", 1)[0].endswith((".py", ".md", ".json", ".toml", ".txt", ".sh", ".h", ".cuh", "/json")):
        raise ValueError(f"Refusing non-text URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "C23c-source-study/1"})
    with urllib.request.urlopen(req, timeout=40) as response:
        data = response.read(2 * 1024**2 + 1)
    if len(data) > 2 * 1024**2:
        raise ValueError(f"Text size bound exceeded: {url}")
    data.decode("utf-8")
    dest = root / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dict(path=name, url=url, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/c23c-source-audit-20261015"))
    p.add_argument("--stock-wheel", type=Path)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    items = [("pypi.json", "https://pypi.org/pypi/sglang/json")]
    for label, repo, rev, paths in (
        ("stock", "sgl-project/sglang", STOCK, COMMON + STOCK_ONLY),
        ("fork", "jpezzulli/sglang-rtxpro6000", FORK, COMMON),
    ):
        items += [(f"{label}/sglang/{s}", f"https://raw.githubusercontent.com/{repo}/{rev}/python/sglang/{s}") for s in paths]
    items += [(f"fork/{s}", f"https://raw.githubusercontent.com/jpezzulli/sglang-rtxpro6000/{FORK}/{s}") for s in FORK_DOCS]
    for name, tag, path in (
        ("fa4_b18_interface.py", "fa4-v4.0.0.beta18", "flash_attn/cute/interface.py"),
        ("fa4_b18_flash_fwd.py", "fa4-v4.0.0.beta18", "flash_attn/cute/flash_fwd.py"),
        ("fa4_b35_interface.py", "fa4-v4.0.0.beta35", "flash_attn/cute/interface.py"),
        ("fa4_b35_flash_fwd.py", "fa4-v4.0.0.beta35", "flash_attn/cute/flash_fwd.py"),
        ("fa2_launch.h", "v2.8.3.post2", "csrc/flash_attn/src/flash_fwd_launch_template.h"),
    ):
        items.append((f"flash_attention/{name}", f"https://raw.githubusercontent.com/Dao-AILab/flash-attention/{tag}/{path}"))
    items += [("pypi_fa4.json", "https://pypi.org/pypi/flash-attn-4/json"),
              ("pypi_fa2.json", "https://pypi.org/pypi/flash-attn/json")]
    for name, repo, rev, path in (
        ("intel_config.json", "Intel/Qwen3.8-Flash-Next-W4A16-AutoRound", INTEL, "config.json"),
        ("draft_config.json", "albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE", ALBUCINO, "runtime/mtp-int4-g32/config.json"),
        ("draft_index.json", "albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE", ALBUCINO, "runtime/mtp-int4-g32/model.safetensors.index.json"),
    ):
        items.append((name, f"https://huggingface.co/{repo}/resolve/{rev}/{path}"))
    with ThreadPoolExecutor(max_workers=6) as executor:
        rows = list(executor.map(lambda x: fetch(x, a.output_dir), items))
    receipt = dict(central_time=datetime.now(ZoneInfo("America/Chicago")).isoformat(),
                   stock_commit=STOCK, notebook_fork_base=FORK,
                   latest_pypi_version=json.loads((a.output_dir/"pypi.json").read_text())["info"]["version"],
                   files=rows)
    if a.stock_wheel:
        wheel_hash = hashlib.sha256(a.stock_wheel.read_bytes()).hexdigest()
        if wheel_hash != WHEEL_SHA:
            raise ValueError("Existing wheel does not match inspected official 0.5.21 cp312 wheel")
        with zipfile.ZipFile(a.stock_wheel) as wheel:
            matches = {s: hashlib.sha256(wheel.read("sglang/"+s)).hexdigest()
                       == next(r["sha256"] for r in rows if r["path"] == "stock/sglang/"+s)
                       for s in COMMON+STOCK_ONLY}
            if not all(matches.values()):
                raise ValueError(f"Wheel/tag source mismatch: {matches}")
        receipt["existing_wheel"] = dict(path=str(a.stock_wheel), sha256=wheel_hash,
                                          source_files_matching_tag=len(matches))
    dest = a.output_dir / "receipt.json"
    dest.write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "files"}, indent=2))
    print(f"Saved {len(rows)} source/config text files; receipt: {dest}")


if __name__ == "__main__":
    main()
