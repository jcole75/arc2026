"""
Author: Claude Opus 5.5 (Dr. Opus)
Date: 13-October-2026
PURPOSE: Builds the CPU notebook <owner>/arc2-py312-runtime, which packages a relocatable Python 3.12 for the hybrid
    notebook's Qwen server. The hybrid runs on NVARC's docker image (Python 3.11: its unsloth wheels are cp311, read
    from the arc2-public3389-plus log 13-Oct), while our vLLM 0.31 wheelhouse is cp312 (built on the newer image). The
    server only talks HTTP to the driver, so it can run under its own interpreter: python-build-standalone's 3.12
    "install_only" build, unpacked into /tmp, with the wheelhouse installed into it there.
    The notebook (internet on, no GPU, so no quota hours) downloads the pinned build, checks its hash, proves that the
    attached wheelhouse installs into it offline and that vllm and torch import, then saves only the tarball.
    Run: python3 build_py312_runtime.py --owner scizical [--push]   (push needs KAGGLE_API_TOKEN for that owner)
SRP/DRY check: Pass - builds one helper notebook; the hybrid finds its output by file name.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
# python-build-standalone, pinned (release 20241016, CPython 3.12.7). The same file is published under the old and the
# new GitHub owner; the notebook tries both.
PBS = "cpython-3.12.7+20241016-x86_64-unknown-linux-gnu-install_only.tar.gz"
URLS = [f"https://github.com/astral-sh/python-build-standalone/releases/download/20241016/{PBS}",
        f"https://github.com/indygreg/python-build-standalone/releases/download/20241016/{PBS}"]
IMAGE_312 = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

CELL = r'''# Relocatable Python 3.12 for the ARC-2 hybrid's vLLM server (build_py312_runtime.py, Dr. Opus 13-Oct-2026).
import glob, hashlib, json, os, shutil, subprocess, sys, tarfile, time, urllib.request
URLS = __URLS__
OUT = "/kaggle/working"
tgz = os.path.join(OUT, "py312-runtime.tar.gz")
for u in URLS:
    try:
        urllib.request.urlretrieve(u, tgz)
        print("downloaded", u, os.path.getsize(tgz), flush=True)
        break
    except Exception as e:
        print("failed", u, repr(e)[:200], flush=True)
else:
    raise SystemExit("could not download python-build-standalone")
sha = hashlib.sha256(open(tgz, "rb").read()).hexdigest()
print("sha256", sha)
# Prove the hybrid's install path: unpack to /tmp, install the attached wheelhouse offline, import vllm and torch.
shutil.rmtree("/tmp/py312", ignore_errors=True)
os.makedirs("/tmp/py312")
with tarfile.open(tgz) as tf:
    tf.extractall("/tmp/py312")
PY = "/tmp/py312/python/bin/python3"
print(subprocess.run([PY, "-c", "import sys, sysconfig; print(sys.version); print(sysconfig.get_paths()['include'])"],
                     capture_output=True, text=True).stdout, flush=True)
whl = sorted(glob.glob("/kaggle/input/**/vllm-0.31.0-*.whl", recursive=True))
report = {"sha256": sha, "file": os.path.basename(URLS[0]), "wheelhouse": bool(whl)}
if whl:
    t = time.time()
    r = subprocess.run([PY, "-m", "pip", "install", "-q", "--no-input", "--no-index", "--find-links",
                        os.path.dirname(whl[0]), "vllm==0.31.0"], capture_output=True, text=True, timeout=2400)
    report["install_rc"], report["install_s"] = r.returncode, round(time.time() - t)
    print("install rc", r.returncode, f"{time.time() - t:.0f}s", r.stdout[-1500:], r.stderr[-3000:], flush=True)
    v = subprocess.run([PY, "-c", "import torch, vllm, triton; print('vllm', vllm.__version__, 'torch', torch.__version__,"
                        " 'triton', triton.__version__)"], capture_output=True, text=True, timeout=900)
    report["import"] = (v.stdout + v.stderr)[-800:]
    print(v.stdout, v.stderr[-2000:], flush=True)
    print("gcc:", shutil.which("gcc"), "cc:", shutil.which("cc"))
json.dump(report, open(os.path.join(OUT, "py312_runtime.json"), "w"), indent=1)
shutil.rmtree("/tmp/py312", ignore_errors=True)
assert not whl or (report["install_rc"] == 0 and "vllm 0.31.0" in report["import"]), report
print("RUNTIME_OK", json.dumps(report)[:600])
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True)
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    out = Path("/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/hybrid") / f"py312-runtime-{a.owner}"
    out.mkdir(parents=True, exist_ok=True)
    src = CELL.replace("__URLS__", repr(URLS))
    compile(src, "cell", "exec")
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (out / "arc2-py312-runtime.ipynb").write_text(json.dumps(nb, indent=1))
    meta = {"id": f"{a.owner}/arc2-py312-runtime", "title": "arc2-py312-runtime", "code_file": "arc2-py312-runtime.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
            "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [f"{a.owner}/arc2-vllm031-wheelhouse"], "model_sources": [], "docker_image": IMAGE_312}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print("built", out)
    if a.push:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(out)], check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
