#!/usr/bin/env python3
"""Build (not push) the Kaggle backup for the Flash-Next lanes job: jobs/fnx_kaggle/_kaggle/ (gitignored).

  _kaggle/bundle/   private dataset  <owner>/arc2fnx-lanes-bundle  (the fnx_lanes bundle + kaggle_entry.py)
  _kaggle/kernel/   notebook         <owner>/arc2fnx-lanes-<keeps>  (4x L4, internet on for the vLLM install)

Push only after Son picks the account whose GPU quota pays (an L4x4 hour costs ~4 quota hours):
  python -m kaggle datasets create -p jobs/fnx_kaggle/_kaggle/bundle      (later: datasets version -p ... -m msg)
  python -m kaggle kernels push -p jobs/fnx_kaggle/_kaggle/kernel
Usage: make_kaggle.py --owner sonphamorg [--keeps 384,256] [--max-lanes 64] [--hours 8]
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = "mirzamilanfarabi/qwen3-8-flash-next-w4a16-fp8ple-albucino"
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True)
    ap.add_argument("--keeps", default="384,256")
    ap.add_argument("--max-lanes", type=int, default=64)
    ap.add_argument("--hours", type=float, default=8.0, help="in-notebook budget (Kaggle sessions stop at 12 h)")
    a = ap.parse_args()
    out = ROOT / "jobs/fnx_kaggle/_kaggle"
    shutil.rmtree(out, ignore_errors=True)
    subprocess.run([sys.executable, str(ROOT / "jobs/fnx_lanes/make_bundle.py")], check=True)
    bundle = out / "bundle"
    shutil.copytree(ROOT / "jobs/fnx_lanes/_bundle", bundle)
    shutil.copy2(ROOT / "jobs/fnx_kaggle/kaggle_entry.py", bundle / "kaggle_entry.py")
    slug = "arc2fnx-lanes-bundle"
    (bundle / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{a.owner}/{slug}", "licenses": [{"name": "other"}]}, indent=1) + "\n")
    kernel = out / "kernel"
    kernel.mkdir(parents=True)
    keeps = a.keeps.replace(",", "-")
    cell = (
        "import os, subprocess, sys\n"
        f"os.environ.update(FNX_LANES_KEEPS={a.keeps!r}, FNX_LANES_MAX={str(a.max_lanes)!r},\n"
        f"                  BUDGET_SECONDS={str(int(a.hours * 3600))!r})\n"
        "subprocess.run(['nvidia-smi', '-L'])\n"
        f"r = subprocess.run([sys.executable, '-u', '/kaggle/input/{slug}/kaggle_entry.py'])\n"
        "print('exit', r.returncode)\n")
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": cell.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    name = f"arc2fnx-lanes-{keeps}"
    (kernel / f"{name}.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{a.owner}/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "machine_shape": "NvidiaL4",
        "dataset_sources": [CHECKPOINT, f"{a.owner}/{slug}"], "model_sources": [], "competition_sources": [],
        "kernel_sources": [], "docker_image": IMAGE}, indent=2) + "\n")
    print("built", out, "| push: datasets create -p", bundle, "| kernels push -p", kernel)


if __name__ == "__main__":
    main()
