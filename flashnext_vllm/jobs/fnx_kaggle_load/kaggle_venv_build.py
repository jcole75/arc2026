#!/usr/bin/env python3
"""Kaggle CPU notebook (internet on): build the offline vLLM 0.30 venv and save it as tar parts in its output.

The venv is built where every Flash-Next run uses it (/tmp/arc2/venv, as jobs/fnx_boot/fnx_boot.py) with the same
packages as fnx_boot.phase_env (vllm==0.30.0, huggingface_hub, hf_transfer, wrapt), files copied rather than
hardlinked, then split into PARTS tars of about equal size so a run extracts them in parallel (gcsfuse gives
~70 MB/s per stream). Our plugin wheels are not in it: kaggle_fast.py unzips them into site-packages at run time,
so a plugin change needs no venv rebuild. Competition reruns have no internet; this output is their wheelhouse.
Output: /kaggle/working/venv/venv-NN-of-MM.tar, venv_manifest.json (sizes, pip freeze, versions, timings).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
VENV = Path("/tmp/arc2/venv")
OUT = Path("/kaggle/working/venv")
PARTS = int(os.environ.get("FNX_VENV_PARTS", "32"))
# humming-kernels[cu13]: NVRTC + builtins for Humming's JIT (--moe-backend humming); vllm alone lacks libnvrtc-builtins (10-21)
PKGS = ["vllm==0.30.0", "huggingface_hub", "hf_transfer", "wrapt", "humming-kernels[cu13]"]


def run(cmd, **kw):
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    print(f"[{time.time() - T0:7.1f}s] rc={r.returncode} {time.time() - t:6.1f}s {' '.join(map(str, cmd))[:160]}", flush=True)
    if r.returncode:
        print(r.stdout[-4000:], r.stderr[-4000:], flush=True)
        raise SystemExit(f"failed: {cmd[:4]}")
    return r.stdout


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, UV_CACHE_DIR="/tmp/arc2/cache/uv", UV_LINK_MODE="copy")
    run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    uv = [sys.executable, "-m", "uv"]
    run(uv + ["venv", "--seed", "--python", sys.executable, str(VENV)], env=env)
    run(uv + ["pip", "install", "--python", str(VENV / "bin/python"), "--link-mode", "copy", *PKGS], env=env)
    freeze = run([str(VENV / "bin/python"), "-m", "pip", "freeze"])
    probe = run([str(VENV / "bin/python"), "-c", "import torch, vllm, triton; print(torch.__version__, torch.version.cuda, "
                 "vllm.__version__, triton.__version__)"])
    files, dirs_all = [], [os.path.relpath(VENV, "/")]
    for root, dirs, names in os.walk(VENV):
        dirs_all += [os.path.relpath(os.path.join(root, d), "/") for d in dirs if not os.path.islink(os.path.join(root, d))]
        for n in names + [d for d in dirs if os.path.islink(os.path.join(root, d))]:
            p = os.path.join(root, n)
            files.append((os.lstat(p).st_size, os.path.relpath(p, "/")))
    files.sort(reverse=True)
    groups = [[0, []] for _ in range(PARTS)]
    for size, rel in files:  # largest first into the lightest part
        g = min(groups, key=lambda x: x[0])
        g[0] += size
        g[1].append(rel)
    groups[0][1] = dirs_all + groups[0][1]  # directory entries (modes, empty dirs) ride in part 0
    parts = {}
    procs = []
    for i, (size, rels) in enumerate(groups):
        lst = Path(f"/tmp/arc2/venv-part-{i:02d}.lst")
        lst.write_text("\n".join(rels) + "\n")
        name = f"venv-{i:02d}-of-{PARTS:02d}.tar"
        procs.append((name, size, subprocess.Popen(["tar", "-cf", str(OUT / name), "-C", "/", "--no-recursion", "--hard-dereference",
                                                    "-T", str(lst)])))
    for name, size, p in procs:
        if p.wait():
            raise SystemExit(f"tar failed: {name}")
        parts[name] = {"files_bytes": size, "tar_bytes": (OUT / name).stat().st_size}
    manifest = {"venv": str(VENV), "packages": PKGS, "python": sys.version, "probe": probe.strip(),
                "files": len(files), "bytes": sum(s for s, _ in files), "parts": parts,
                "freeze": freeze.splitlines(), "seconds": round(time.time() - T0, 1)}
    (OUT / "venv_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("freeze", "parts")}), flush=True)


if __name__ == "__main__":
    main()
