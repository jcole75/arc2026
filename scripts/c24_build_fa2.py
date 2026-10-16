#!/usr/bin/env python3
"""CPU-only FA2 wheel build for exact stock Torch2.13/CUDA13/Python3.12.

Run with the already offline-installed C24 build Python. No torch.cuda calls,
no device discovery; CUDA_VISIBLE_DEVICES is empty before importing Torch.
Two low-priority compile workers preserve existing workloads.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import urllib.request
from zoneinfo import ZoneInfo


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out, build_root):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    if torch.__version__ != "2.13.0+cu130":
        raise ValueError("exact stock Torch2.13 cu130 build environment required")
    site = Path(torch.__file__).resolve().parents[1]
    cuda = site / "nvidia/cu13"
    if not (cuda / "bin/nvcc").exists():
        raise ValueError("CUDA13 offline compiler not installed")
    obj = json.load(urllib.request.urlopen("https://pypi.org/pypi/flash-attn/2.8.3.post2/json", timeout=30))
    source = next(p for p in obj["urls"] if p["packagetype"] == "sdist")
    build_root.mkdir(parents=True, exist_ok=True)
    archive = build_root / source["filename"]
    if not archive.exists():
        with urllib.request.urlopen(source["url"], timeout=45) as r:
            data = r.read(20_000_001)
        if len(data) > 20_000_000:
            raise ValueError("source archive exceeds bound")
        archive.write_bytes(data)
    if digest(archive) != source["digests"]["sha256"]:
        raise ValueError("FA2 sdist differs from official PyPI digest")
    with tarfile.open(archive) as tar:
        tar.extractall(build_root, filter="data")
    root = build_root / "flash_attn-2.8.3.post2"
    if not root.exists():
        root = build_root / "flash-attn-2.8.3.post2"
    setup = root / "setup.py"
    original = setup.read_text()
    # Upstream's architecture selector exposes 80/90/100/120, not 89. Compile
    # its unchanged portable SM80-family kernels for actual compute_89/sm_89.
    old = 'cc_flag.append("arch=compute_80,code=sm_80")'
    new = 'cc_flag.append("arch=compute_89,code=sm_89")'
    if original.count(old) != 1:
        raise ValueError("upstream FA2 architecture anchor changed")
    patched = original.replace(old, new)
    patched = patched.replace('# "-DFLASHATTENTION_DISABLE_BACKWARD",', '"-DFLASHATTENTION_DISABLE_BACKWARD",', 1)
    patched = patched.replace('"cxx": compiler_c17_flag,',
                              '"cxx": compiler_c17_flag + ["-DFLASHATTENTION_DISABLE_BACKWARD"],', 1)
    # Keep the backward translation units: the host API exports a dispatcher
    # referencing their symbols even when public backward entry points throw.
    # The upstream macro disables their GPU kernels, so these compile as stubs.
    backward_stub_units = patched.count('"csrc/flash_attn/src/flash_bwd')
    if backward_stub_units != 24:
        raise ValueError("backward-stub source inventory changed")
    setup.write_text(patched)
    env = dict(os.environ, CUDA_HOME=str(cuda), CUDA_PATH=str(cuda),
        TORCH_CUDA_ARCH_LIST="8.9", FLASH_ATTN_CUDA_ARCHS="80", FLASH_ATTENTION_FORCE_BUILD="TRUE",
        MAX_JOBS="2", NVCC_THREADS="2", CMAKE_BUILD_PARALLEL_LEVEL="2",
        PATH=str(Path(sys.executable).parent) + ":" + str(cuda / "bin") + ":" + os.environ.get("PATH", ""),
        TMPDIR=str(build_root), PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    args = [sys.executable, "-m", "pip", "wheel", "--verbose", "--no-deps", "--no-build-isolation", "--no-index",
            "--wheel-dir", str(out / "wheels"), str(root)]
    provenance = dict(started_ct=datetime.now(ZoneInfo("America/Chicago")).isoformat(),
        source_url=source["url"], source_sha256=source["digests"]["sha256"],
        original_setup_sha256=hashlib.sha256(original.encode()).hexdigest(), patched_setup_sha256=digest(setup),
        source_edit={old: new}, backward_disabled=True, retained_backward_stub_units=backward_stub_units,
        torch=torch.__version__, torch_cuda=torch.version.cuda,
        cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI, compiler=str(cuda / "bin/nvcc"),
        argv=args, target_sm="8.9", max_jobs=2, nvcc_threads=2, gpu_access=False,
        note="SM89 gencode and upstream inference-only backward guard; 24 backward translation units retained as stubs for host dispatcher symbols. Forward attention kernel sources unchanged. Device execution remains unverified.")
    (out / "fa2-build-plan.json").write_text(json.dumps(provenance, indent=2) + "\n")
    os.nice(15)
    subprocess.run(args, env=env, cwd=root, check=True)
    wheels = list((out / "wheels").glob("flash_attn-2.8.3.post2-*.whl"))
    if len(wheels) != 1:
        raise ValueError("expected one built FA2 wheel")
    provenance.update(finished_ct=datetime.now(ZoneInfo("America/Chicago")).isoformat(),
                      wheel=wheels[0].name, bytes=wheels[0].stat().st_size, sha256=digest(wheels[0]))
    (out / "fa2-build-receipt.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--build-root", type=Path, default=Path("/tmp/c24-fa2-build"))
    a = p.parse_args()
    build(a.dataset_dir, a.build_root)
