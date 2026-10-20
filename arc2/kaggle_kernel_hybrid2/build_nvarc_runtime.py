"""
Author: Claude Opus 5.5 (Dr. Opus)
Date: 13-October-2026
PURPOSE: Builds the CPU notebook <owner>/arc2-nvarc-runtime: NVARC's whole Python world as one tarball of our own, so
    the hybrid notebook no longer depends on the docker image NVARC was pinned to (an image built from another
    user's notebook environment: if Kaggle retires it, or its author changes it, the entry stops running).
    What NVARC really ran with (its 13-Oct check-run banner: Unsloth 2025.9.7, Torch 2.8.0+cu128, Transformers
    4.55.4, xformers, FA2) is two layers: sorokin/pip-install-unsloth-flash-patch's output, a `pip install --target`
    of unsloth with its own torch, numpy and the rest plus a patched unsloth/models/qwen3.py and flash-attn, mounted
    first on the path as a "utility script"; under it, the pinned image's own packages. The notebook runs ON that
    image with that kernel attached (CPU, internet on, no quota hours). It copies the whole utility-script layer
    verbatim, then, byte for byte, every image package in the dependency closure of NVARC's imports that the layer
    does not already provide (first on the path wins, as at run time), into python-build-standalone's CPython of
    the same minor version, plus the image's ptxas for Triton. Same files, same versions, so NVARC's numbers do not move; only the place
    they load from changes. It checks the bundle imports torch, transformers, peft and datasets from its own tree,
    then saves nvarc-py311-runtime.tar.gz and a manifest of versions.
    Run: python3 build_nvarc_runtime.py --owner scizical [--push]
SRP/DRY check: Pass - builds one helper notebook; the hybrid finds its output by file name.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

NVARC_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868"
PBS_RELEASE = "20241016"
PBS_PY = {"3.11": "3.11.10", "3.12": "3.12.7"}

CELL = r'''# NVARC's Python world as a tarball of our own (build_nvarc_runtime.py, Dr. Opus 13-Oct-2026).
import importlib.metadata as md, json, os, re, shutil, subprocess, sys, sysconfig, tarfile, time, urllib.request
from pathlib import Path
from packaging.requirements import Requirement
from packaging.markers import default_environment

PBS = __PBS__
ver = f"{sys.version_info.major}.{sys.version_info.minor}"
print("image python", sys.version, flush=True)
full = PBS[ver]
name = f"cpython-{full}+__REL__-x86_64-unknown-linux-gnu-install_only.tar.gz"
ROOT = "/tmp/nvrt"
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(ROOT)
tgz = "/tmp/pbs.tar.gz"
for owner in ("astral-sh", "indygreg"):
    try:
        urllib.request.urlretrieve(f"https://github.com/{owner}/python-build-standalone/releases/download/__REL__/{name}", tgz)
        break
    except Exception as e:
        print("download failed", owner, repr(e)[:200])
else:
    raise SystemExit("no python-build-standalone download")
with tarfile.open(tgz) as tf:
    tf.extractall(ROOT)
SP_DST = f"{ROOT}/python/lib/python{ver}/site-packages"

# Layer 1: the utility script's --target install, copied whole (it shadows the image at run time).
# Kaggle mounts a utility script under /kaggle/usr/lib/<name> and puts it on the path, so ask Python where it is.
import importlib.util
print("path entries under /kaggle:", [p for p in sys.path if p.startswith("/kaggle")], flush=True)
_spec = importlib.util.find_spec("unsloth")
if _spec is None or not _spec.origin:
    raise SystemExit("unsloth is not on the path: attach sorokin/pip-install-unsloth-flash-patch")
LAYER = os.path.dirname(os.path.dirname(_spec.origin))
print("utility-script layer:", LAYER, sorted(os.listdir(LAYER))[:40], flush=True)
os.makedirs(SP_DST, exist_ok=True)
shutil.copytree(LAYER, SP_DST, dirs_exist_ok=True, symlinks=True)
sys.path.insert(0, LAYER)

# Layer 2: the dependency closure of NVARC's imports, from the installed metadata (markers evaluated for this
# machine), first location on the path winning.
ROOTS = ["unsloth", "unsloth_zoo", "torch", "transformers", "peft", "datasets", "trl", "accelerate", "numpy", "tqdm",
         "bitsandbytes", "xformers", "triton", "sentencepiece", "protobuf", "safetensors", "tokenizers",
         "huggingface_hub", "hf_transfer", "cut_cross_entropy", "psutil", "packaging", "torchvision", "diffusers",
         "msgspec", "typing_extensions", "flash_attn", "matplotlib", "scikit-learn", "tqdm", "regex", "pyarrow",
         "pandas", "einops", "jinja2", "markupsafe", "six"]
env = default_environment()
def norm(n):
    return re.sub(r"[-_.]+", "-", n).lower()
dists = {}
for d in md.distributions(path=sys.path):
    dists.setdefault(norm(d.metadata["Name"]), d)
want, todo = set(), [norm(r) for r in ROOTS if norm(r) in dists]
while todo:
    n = todo.pop()
    if n in want or n not in dists:
        continue
    want.add(n)
    for r in dists[n].requires or []:
        q = Requirement(r)
        if q.marker is None or q.marker.evaluate({**env, "extra": ""}):
            todo.append(norm(q.name))
# The nvidia-* CUDA libraries torch loads (some arrive only through torch's own markers).
want |= {n for n in dists if n.startswith("nvidia-")}
print(len(want), "distributions:", sorted(want), flush=True)

copied, manifest, missing = 0, {}, []
for n in sorted(want):
    d = dists[n]
    base = Path(d.locate_file(""))
    manifest[d.metadata["Name"]] = d.version
    if str(base).startswith(LAYER):
        continue  # already copied with the layer
    files = d.files
    if not files:
        # No RECORD (installed by the OS or distutils): copy its top-level modules from where Python finds them.
        tops = (d.read_text("top_level.txt") or n.replace("-", "_")).split()
        for t in tops:
            for cand in (base / t, base / f"{t}.py"):
                if cand.is_dir():
                    shutil.copytree(cand, Path(SP_DST) / t, dirs_exist_ok=True)
                elif cand.is_file():
                    shutil.copy2(cand, Path(SP_DST) / cand.name)
        missing.append(n)
        continue
    for f in files:
        src = Path(d.locate_file(f))
        rel = os.path.relpath(src, base)
        if rel.startswith(".."):
            continue  # scripts in bin/ and the like
        dst = Path(SP_DST) / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
print("files copied", copied, "| copied by module name (no file list):", missing, flush=True)
if os.path.exists("/usr/local/cuda/bin/ptxas"):
    shutil.copy2("/usr/local/cuda/bin/ptxas", f"{ROOT}/ptxas")
PY = f"{ROOT}/python/bin/python3"
clean = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
chk = subprocess.run([PY, "-c", "import sys, importlib.util as u, torch, transformers, peft, datasets, numpy, trl; "
                      "print('unsloth at', u.find_spec('unsloth').origin, 'flash_attn at', u.find_spec('flash_attn').origin); "
                      "print(sys.version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__, "
                      "'peft', peft.__version__, 'numpy', numpy.__version__, 'from', torch.__file__)"],
                     capture_output=True, text=True, env=clean, timeout=900)
print(chk.stdout, chk.stderr[-3000:], flush=True)
uns = subprocess.run([PY, "-c", "import unsloth"], capture_output=True, text=True, env=clean, timeout=900)
print("unsloth import on a CPU box (a 'no GPU' error is expected here):", (uns.stdout + uns.stderr)[-1200:], flush=True)
ok = chk.returncode == 0 and SP_DST in chk.stdout
out = "/kaggle/working/nvarc-py311-runtime.tar.gz"
t = time.time()
subprocess.run(["tar", "-czf", out, "-C", ROOT, "."], check=True)
json.dump({"python": sys.version, "standalone": name, "packages": manifest, "files": copied, "import_ok": ok,
           "import": chk.stdout[-600:], "bytes": os.path.getsize(out)}, open("/kaggle/working/nvarc_runtime.json", "w"),
          indent=1)
print(f"tarball {os.path.getsize(out) / 1e9:.2f} GB in {time.time() - t:.0f}s; import_ok {ok}", flush=True)
shutil.rmtree(ROOT, ignore_errors=True)
assert ok, "the bundle does not import torch & co. from its own tree"
print("NVARC_RUNTIME_OK")
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True)
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    out = Path("/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/hybrid") / f"nvarc-runtime-{a.owner}"
    out.mkdir(parents=True, exist_ok=True)
    src = CELL.replace("__PBS__", repr(PBS_PY)).replace("__REL__", PBS_RELEASE)
    compile(src, "cell", "exec")
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (out / "arc2-nvarc-runtime.ipynb").write_text(json.dumps(nb, indent=1))
    meta = {"id": f"{a.owner}/arc2-nvarc-runtime", "title": "arc2-nvarc-runtime", "code_file": "arc2-nvarc-runtime.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
            "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
            "kernel_sources": ["sorokin/pip-install-unsloth-flash-patch"], "model_sources": [],
            "docker_image": NVARC_IMAGE}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print("built", out)
    if a.push:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(out)], check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
