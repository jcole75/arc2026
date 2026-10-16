#!/usr/bin/env python3
"""C24 binary/import/CLI qualification on CPU with GPUs hidden. No GPU calls."""
import argparse
import ast
from datetime import datetime
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from unittest.mock import patch
import urllib.request
import zipfile
import io
from zoneinfo import ZoneInfo


def download_inspector(root):
    """Small official CPU tool; never part of the notebook/runtime attachment."""
    root.mkdir(parents=True, exist_ok=True)
    url = "https://pypi.org/pypi/nvidia-cuda-cuobjdump/13.4.92/json"
    obj = json.load(urllib.request.urlopen(url, timeout=25))
    wheel = next(p for p in obj["urls"] if "x86_64" in p["filename"])
    with urllib.request.urlopen(wheel["url"], timeout=30) as f:
        data = f.read(2_000_001)
    if len(data) > 2_000_000 or hashlib.sha256(data).hexdigest() != wheel["digests"]["sha256"]:
        raise ValueError("CPU inspector wheel identity/bound failed")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        name = next(n for n in z.namelist() if n.endswith("/bin/cuobjdump"))
        dest = root / "cuobjdump"
        dest.write_bytes(z.read(name))
        dest.chmod(0o755)
    (root / "receipt.json").write_text(json.dumps(dict(url=wheel["url"],
         sha256=wheel["digests"]["sha256"], bytes=len(data), version="13.4.92"), indent=2) + "\n")
    return str(dest)


def verify(out):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import flash_attn
    import flash_attn_2_cuda
    from c24_sglang_canary import QSA_SHA, server_command
    from sglang.srt.server_args import ServerArgs
    assert torch.__version__ == "2.13.0+cu130" and torch.version.cuda == "13.0"
    assert importlib.metadata.version("sglang") == "0.5.21"
    assert importlib.metadata.version("flash-attn") == "2.8.3.post2"
    site = Path(torch.__file__).resolve().parents[1]
    source = (site / "sglang/srt/layers/attention/qwen_sparse_attn_backend.py").read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == QSA_SHA
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_resolve_flash_attn_varlen_func")
    fn.decorator_list = []
    scope = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), "exact-stock-qsa-resolver.py", "exec"), scope)
    # Isolate the hardware selection predicate. Import/binary resolution is real;
    # no actual SM89 kernel or full QSA backend is exercised on this workstation.
    with patch("sglang.srt.utils.is_sm121", return_value=False):
        resolved = scope["_resolve_flash_attn_varlen_func"]()
    assert resolved is flash_attn.flash_attn_varlen_func
    assert resolved.__module__ == "flash_attn.flash_attn_interface"
    argv_checks = []
    for cap in (4, 9):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        argv = server_command("/tmp/c24-config-only-checkpoint", cap)[3:]
        parsed = vars(parser.parse_args(argv))
        argv_checks.append(dict(admission=cap, tp=parsed["tp_size"], ep=parsed["ep_size"],
            kv=parsed["kv_cache_dtype"], ssm=parsed["mamba_ssm_dtype"], host_ple=parsed["ple_offload_embedding"],
            speculative_algorithm=parsed["speculative_algorithm"], argv=argv))
    checked = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True, check=True)
    binary = Path(flash_attn_2_cuda.__file__)
    versions = subprocess.run(["readelf", "--version-info", str(binary)], capture_output=True, text=True, check=True).stdout
    glibcs = sorted({tuple(map(int, v.split("."))) for v in re.findall(r"GLIBC_([0-9]+\.[0-9]+)", versions)})
    glibcxx = sorted({tuple(map(int, v.split("."))) for v in re.findall(r"GLIBCXX_([0-9]+\.[0-9]+\.[0-9]+)", versions)})
    maximum = max([(2, 34)] + glibcs)
    cuobjdump = os.environ.get("C24_CUOBJDUMP") or shutil.which("cuobjdump")
    arch_check = subprocess.run([cuobjdump, "--list-elf", str(binary)], capture_output=True, text=True) if cuobjdump else None
    arch_text = (arch_check.stdout + arch_check.stderr) if arch_check else "tool unavailable"
    (out / "fa2-cubin-architectures.txt").write_text(arch_text)
    if arch_check is None or arch_check.returncode != 0 or "sm_89" not in arch_text:
        raise ValueError("could not independently inspect SM89 cubin coverage; see architecture receipt")
    obj = dict(time_ct=datetime.now(ZoneInfo("America/Chicago")).isoformat(), gpu_access=False,
        cuda_visible_devices="", torch=torch.__version__, cuda=torch.version.cuda,
        cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI, fa2_callable=resolved.__module__,
        qsa_resolver_mode="exact stock function, SM121 predicate mocked false on CPU; actual four-rank device proof pending",
        minimum_glibc=".".join(map(str, maximum)), fa2_glibcxx_max=".".join(map(str, glibcxx[-1])) if glibcxx else None,
        fa2_binary=str(binary), fa2_binary_bytes=binary.stat().st_size,
        fa2_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        cuobjdump=cuobjdump,
        sm89_cubin_entries=arch_text.count("sm_89"), stock_cli_checks=argv_checks,
        pip_check=checked.stdout.strip(),
        versions={n: importlib.metadata.version(n) for n in ("sglang", "flash-attn", "flash-attn-4", "torch", "sglang-kernel", "flashinfer-python", "transformers")})
    (out / "cpu-validation.json").write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps(obj, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--download-inspector-to", type=Path)
    a = p.parse_args()
    if a.download_inspector_to:
        os.environ["C24_CUOBJDUMP"] = download_inspector(a.download_inspector_to)
    verify(a.dataset_dir)
