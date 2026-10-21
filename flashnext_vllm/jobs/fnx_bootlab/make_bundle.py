#!/usr/bin/env python3
"""Assemble the flat upload folder for the Flash-Next boot-lab box job: jobs/fnx_bootlab/_bundle/ (gitignored).
The lanes bundle (fnx_lanes.py is imported for its configs) plus fnx_bootlab.py and its run.sh."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("lanes_bundle", ROOT / "jobs/fnx_lanes/make_bundle.py")
lanes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lanes)
FILES = dict(lanes.FILES, **{"fnx_bootlab.py": ROOT / "jobs/fnx_bootlab/fnx_bootlab.py",
                             "run.sh": ROOT / "jobs/fnx_bootlab/run.sh"})


def main():
    out = ROOT / "jobs/fnx_bootlab/_bundle"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")  # bash on the box needs LF
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(ROOT / "fnx/plugins")],
                   check=True)
    for whl in out.glob("arc2_fnx_plugins-*.whl"):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB")


if __name__ == "__main__":
    main()
