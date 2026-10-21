#!/usr/bin/env python3
"""Assemble the flat upload folder for the int3-experts box job: jobs/fnx_int3/_bundle/ (gitignored).
The lanes bundle (fnx_boot / fnx_lanes helpers, prune and requant tools) plus fnx_int3.py, its run.sh, the INT3
expert requant and the keep-340 per-layer mask. Repo files are taken from the committed tree (git HEAD), not the
working tree, so other sessions' uncommitted edits in the shared checkout never reach the box; commit first."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("lanes_bundle", ROOT / "jobs/fnx_lanes/make_bundle.py")
lanes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lanes)
FILES = dict(lanes.FILES, **{"fnx_int3.py": ROOT / "jobs/fnx_int3/fnx_int3.py",
                             "run.sh": ROOT / "jobs/fnx_int3/run.sh",
                             "requant_experts.py": ROOT / "arc2vllm/requant_experts.py",
                             "keep340_tau.json": ROOT / "masks/cap/keep340_tau.json"})


def committed(src: Path) -> bytes:
    try:
        rel = src.resolve().relative_to(ROOT).as_posix()
    except ValueError:  # outside the repo (public ARC data)
        return src.read_bytes()
    return subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"], check=True, capture_output=True).stdout


def main():
    out = ROOT / "jobs/fnx_int3/_bundle"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = committed(src)
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")  # bash on the box needs LF
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    with tempfile.TemporaryDirectory() as td:  # the plugin wheel from the committed tree too
        arch = Path(td) / "plugins.tar"
        subprocess.run(["git", "-C", str(ROOT), "archive", "-o", str(arch), "HEAD", "fnx/plugins"], check=True)
        with tarfile.open(arch) as tf:
            tf.extractall(td)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out),
                        str(Path(td) / "fnx/plugins")], check=True)
    for whl in out.glob("arc2_fnx_plugins-*.whl"):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    manifest["git_head"] = head
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest) - 1, "files at", head,
          sum((out / n).stat().st_size for n in manifest if n != "git_head") // 1024, "KiB")


if __name__ == "__main__":
    main()
