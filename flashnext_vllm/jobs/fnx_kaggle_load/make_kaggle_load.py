#!/usr/bin/env python3
"""Build the Kaggle pieces of the Flash-Next fast-load track: jobs/fnx_kaggle_load/_kaggle/<kind>/ (gitignored).

  probe    notebook   io_probe.py: /kaggle/input read rates (gcsfuse) on 4x L4
  bundle   dataset    <owner>/arc2fnx-load-bundle: kaggle_fast.py, fnx_boot.py + helpers, plugin wheels
  overlay  dataset    <owner>/arc2fnx-k384jack-overlay: a box job's overlay dir, if built on a box instead
  venv     notebook   <owner>/arc2fnx-venv-vllm030 (CPU, internet): offline vLLM 0.30 venv as tar parts
  build    notebook   <owner>/arc2fnx-k384-overlay-build (4x L4, offline): overlay + stock-vs-overlay hash check +
                      compile caches (kaggle_build_overlay.py -> box_overlay.py)
  cold     notebook   <owner>/arc2fnx-k384-coldboot (4x L4, offline): fast path, compile caches ignored
  warm     notebook   <owner>/arc2fnx-k384-fastload (4x L4, offline): fast path with the build run's caches
Push: C:\\Python312\\python.exe -m kaggle kernels push -p jobs/fnx_kaggle_load/_kaggle/<kind>
      C:\\Python312\\python.exe -m kaggle datasets create -p jobs/fnx_kaggle_load/_kaggle/<kind>  (then: datasets version)
Usage: make_kaggle_load.py <kind> [--owner sonphamorg] [--overlay-dir DIR] [--env K=V ...]
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HYBRID = "mirzamilanfarabi/qwen3-8-flash-next-w4a16-fp8ple-albucino"  # public: W4A16 experts + FP8 PLE, 125 GB
COMPETITION = "arc-prize-2026-arc-agi-2"
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
BUNDLE_FILES = {"kaggle_fast.py": HERE / "kaggle_fast.py", "kaggle_venv_build.py": HERE / "kaggle_venv_build.py",
                "fnx_boot.py": ROOT / "jobs/fnx_boot/fnx_boot.py", "depth_load.py": ROOT / "arc2vllm/depth_load.py",
                "vllm_metrics.py": ROOT / "arc2vllm/vllm_metrics.py",
                "kaggle_build_overlay.py": HERE / "kaggle_build_overlay.py", "box_overlay.py": HERE / "box_overlay.py",
                "build_overlay.py": HERE / "build_overlay.py", "prune_experts.py": ROOT / "arc2vllm/prune_experts.py",
                "requant_dense.py": ROOT / "arc2vllm/requant_dense.py",
                "safetensors_raw.py": ROOT / "arc2vllm/safetensors_raw.py", "fnx_lanes.py": ROOT / "jobs/fnx_lanes/fnx_lanes.py",
                "fnx_bootlab.py": ROOT / "jobs/fnx_bootlab/fnx_bootlab.py", "keep384_jack.json": ROOT / "masks/keep384_jack.json",
                # public ARC-AGI-2 data: next to this tree when it lives in the arc2026 repo, else Son's checkout of it
                "arc-agi-2_training_challenges.json": next(
                    (p for p in (ROOT.parent / "data/arc-agi-2_training_challenges.json",
                                 Path(r"D:\codex-work\arc2026\data\arc-agi-2_training_challenges.json")) if p.exists()),
                    ROOT.parent / "data/arc-agi-2_training_challenges.json")}
RUN_CELL = """import glob, os, subprocess, sys
os.environ.update({env})
script = sorted(glob.glob('/kaggle/input/**/{script}', recursive=True))[0]
r = subprocess.run([sys.executable, '-u', script])
print('exit', r.returncode)
"""


def notebook(cells, internet=False, gpu=True):
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    if gpu:  # the 4x L4 machine comes with the competition attached + this accelerator (as Jack's)
        meta["kaggle"] = {"accelerator": "nvidiaL4", "isGpuEnabled": True, "isInternetEnabled": internet,
                          "language": "python", "sourceType": "notebook"}
    return {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                       "source": c.splitlines(keepends=True)} for c in cells],
            "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


def write_kernel(out: Path, owner: str, name: str, cells, datasets, kernels=(), internet=False, gpu=True):
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    (out / f"{name}.ipynb").write_text(json.dumps(notebook(cells, internet, gpu), indent=1) + "\n", newline="\n")
    meta = {"id": f"{owner}/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
            "enable_internet": internet, "dataset_sources": list(datasets), "model_sources": [],
            "competition_sources": [COMPETITION] if gpu else [], "kernel_sources": list(kernels), "docker_image": IMAGE}
    if gpu:
        meta["machine_shape"] = "NvidiaL4"
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", newline="\n")
    print("built", out)


def write_dataset(out: Path, owner: str, slug: str, files: dict):
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for name, src in files.items():
        data = Path(src).read_bytes()
        if name.endswith(".py"):
            data = data.replace(b"\r\n", b"\n")
        (out / name).write_bytes(data)
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{owner}/{slug}", "licenses": [{"name": "other"}]}, indent=1) + "\n")
    print("built", out, len(files), "files", sum((out / n).stat().st_size for n in files) // (1 << 20), "MiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["probe", "bundle", "overlay", "venv", "build", "cold", "warm"])
    ap.add_argument("--owner", default="sonphamorg")
    ap.add_argument("--slug", default=None, help="overlay kind: dataset slug (e.g. arc2fnx-k384jack-int8-overlay)")
    ap.add_argument("--overlay-dir", type=Path, help="the box job's downloaded overlay/ dir")
    ap.add_argument("--env", action="append", default=[], help="extra NAME=value for kaggle_fast.py")
    a = ap.parse_args()
    o = a.owner
    out = HERE / "_kaggle" / a.kind
    bundle, overlay = f"{o}/arc2fnx-load-bundle", f"{o}/arc2fnx-k384jack-overlay"
    venv_nb, build_nb = f"{o}/arc2fnx-venv-vllm030", f"{o}/arc2fnx-k384-overlay-build"
    if a.kind == "probe":
        src = (HERE / "io_probe.py").read_text().replace("\r\n", "\n")
        write_kernel(out, o, "arc2fnx-io-probe", [src], [HYBRID])
    elif a.kind == "bundle":
        tmp = HERE / "_build/wheels"
        shutil.rmtree(tmp, ignore_errors=True)
        for pkg in (ROOT / "fnx/plugins", HERE / "plugin"):
            subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(tmp), str(pkg)], check=True)
        files = dict(BUNDLE_FILES, **{w.name: w for w in tmp.glob("arc2_fnx_*.whl")})
        write_dataset(out, o, "arc2fnx-load-bundle", files)
    elif a.kind == "overlay":
        files = {f.name: f for f in sorted(a.overlay_dir.iterdir()) if f.is_file()}
        write_dataset(out, o, a.slug or "arc2fnx-k384jack-overlay", files)
    elif a.kind == "venv":
        src = (HERE / "kaggle_venv_build.py").read_text().replace("\r\n", "\n")
        write_kernel(out, o, "arc2fnx-venv-vllm030", [src], [], internet=True, gpu=False)
    elif a.kind == "build":  # overlay + lossless check + compile caches, on Kaggle (box_overlay.py's steps)
        env = dict(e.split("=", 1) for e in a.env)
        write_kernel(out, o, "arc2fnx-k384-overlay-build",
                     [RUN_CELL.format(env=repr(env), script="kaggle_build_overlay.py")], [HYBRID, bundle], [venv_nb])
    else:  # overlay from the build notebook's output; warm: compile caches from the cold run's output
        env = {"FNX_MODE": a.kind, **dict(e.split("=", 1) for e in a.env)}
        name = "arc2fnx-k384-coldboot" if a.kind == "cold" else "arc2fnx-k384-fastload"
        if a.kind == "warm":
            env.setdefault("FNX_CACHE_HINT", "coldboot")
        kernels = [venv_nb, build_nb] + ([f"{o}/arc2fnx-k384-coldboot"] if a.kind == "warm" else [])
        write_kernel(out, o, name, [RUN_CELL.format(env=repr(env), script="kaggle_fast.py")], [HYBRID, bundle], kernels)


if __name__ == "__main__":
    main()
