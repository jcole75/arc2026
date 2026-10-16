#!/usr/bin/env python3
"""C24 anonymous primary-source/config/index collection; never tensor data.

Every endpoint is an explicit allowlisted text resource. No HF/Kaggle tokens
are read or sent. The NVIDIA index is unusually large (~47 MB); only that JSON
has a 64-MB bound. Source/code is saved, never imported or executed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import urllib.request
from zoneinfo import ZoneInfo

SGLANG = "e00930c5489053f26d86b179cee0d087f846acbb"
VLLM = "ced6857afa0ea7b2e3f0846a62e1394e90f15607"
NVIDIA = "b9ce18a6887e18c089fdea8509a33e63429a3300"


def sources():
    rows = []
    for local, remote in [("nvidia/config.json", "config.json"),
                          ("nvidia/model.safetensors.index.json", "model.safetensors.index.json"),
                          ("nvidia/README.md", "README.md")]:
        rows.append((local, f"https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local/resolve/{NVIDIA}/{remote}"))
    for name in ["srt/models/qwen4_exp.py", "srt/models/qwen4_exp_ple_table.py",
                 "srt/layers/quantization/modelopt_quant.py", "srt/layers/quantization/fp8.py",
                 "srt/layers/quantization/fp8_utils.py", "srt/utils/common.py",
                 "srt/layers/quantization/marlin_utils_fp4.py", "srt/model_loader/weight_utils.py",
                 "srt/layers/quantization/marlin_utils_fp8.py",
                 "srt/layers/attention/qwen_sparse_attn_backend.py", "srt/mem_cache/qsa_kv_pool.py",
                 "srt/observability/metrics_collector.py", "srt/arg_groups/fields/exec_.py",
                 "srt/arg_groups/fields/parallel.py", "srt/server_args.py"]:
        rows.append(("sglang/" + name, f"https://raw.githubusercontent.com/sgl-project/sglang/{SGLANG}/python/sglang/{name}"))
    for name in ["model_executor/layers/quantization/modelopt.py",
                 "model_executor/layers/quantization/utils/mxfp8_utils.py",
                 "model_executor/layers/quantization/utils/marlin_utils_fp8.py",
                 "model_executor/kernels/linear/__init__.py",
                 "model_executor/kernels/linear/mxfp8/marlin.py",
                 "model_executor/kernels/linear/mxfp8/emulation.py",
                 "model_executor/kernels/linear/scaled_mm/marlin.py",
                 "model_executor/layers/quantization/utils/nvfp4_utils.py",
                 "model_executor/model_loader/weight_utils.py"]:
        rows.append(("vllm/" + name, f"https://raw.githubusercontent.com/vllm-project/vllm/{VLLM}/vllm/{name}"))
    for name in ("ngram_embedding.py", "ple_layer.py", "model.py", "qsa.py"):
        path = "models/qwen4_exp/nvidia/" + name
        rows.append(("vllm/" + path, f"https://raw.githubusercontent.com/vllm-project/vllm/{VLLM}/vllm/{path}"))
    rows.extend([
        ("packages/sglang.json", "https://pypi.org/pypi/sglang/0.5.21/json"),
        ("packages/fa2.json", "https://pypi.org/pypi/flash-attn/2.8.3.post2/json"),
        ("packages/fa2-release.json", "https://api.github.com/repos/Dao-AILab/flash-attention/releases/tags/v2.8.3.post2"),
        ("packages/fa2-setup.py", "https://raw.githubusercontent.com/Dao-AILab/flash-attention/v2.8.3.post2/setup.py"),
        ("lil-model-info.json", "https://huggingface.co/api/models/local-inference-lab/Qwen3.8-Flash-Next-NVFP4"),
        ("lil-earlier-README.md", "https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4/resolve/b13380df4558eb60e58a628b8d4718dbbd5cf5a2/README.md"),
        ("lil-eval-pr61.json", "https://api.github.com/repos/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark/pulls/61"),
    ])
    return rows


def collect(out):
    out.mkdir(parents=True, exist_ok=True)
    def fetch(row):
        name, url = row
        limit = 64_000_000 if name == "nvidia/model.safetensors.index.json" else 3_000_000
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "arc2026-c24-source-audit/1"})
            with urllib.request.urlopen(request, timeout=45) as r:
                raw = r.read(limit + 1)
            if len(raw) > limit:
                raise ValueError("text metadata exceeds response bound")
            if name.endswith(".json"):
                json.loads(raw)
            dest = out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            return dict(path=name, url=url, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        except Exception as exc:
            return dict(path=name, url=url, error=str(exc))
    with ThreadPoolExecutor(max_workers=6) as pool:
        receipt = list(pool.map(fetch, sources()))
    # Pin this secondary primary model card via its current immutable revision.
    info = out / "lil-model-info.json"
    if info.exists():
        rev = json.loads(info.read_text())["sha"]
        receipt.append(fetch(("lil-README.md", f"https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4/resolve/{rev}/README.md")))
    obj = dict(time_ct=datetime.now(ZoneInfo("America/Chicago")).isoformat(),
               sglang_commit=SGLANG, vllm_commit=VLLM, nvidia_revision=NVIDIA,
               scope="anonymous config/index/model-card/source text only; zero tensor bytes", files=receipt)
    (out / "receipt.json").write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps(dict(output=str(out), files=len(receipt), errors=[r for r in receipt if "error" in r]), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/c24-source-audit-20261016"))
    collect(p.parse_args().output_dir)
