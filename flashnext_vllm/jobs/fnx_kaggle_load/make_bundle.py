#!/usr/bin/env python3
"""Assemble the flat upload folder for the overlay box job: jobs/fnx_kaggle_load/_build/box/ (gitignored).
The lanes bundle (configs, prune / requant tools, the fnx plugin wheel) plus build_overlay.py, box_overlay.py,
fnx_bootlab.py (log phase parser), Jack's keep-384 mask and the arc2_fnx_load wheel (the fnx_overlay loader)."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "jobs/fnx_kaggle_load"
spec = importlib.util.spec_from_file_location("lanes_bundle", ROOT / "jobs/fnx_lanes/make_bundle.py")
lanes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lanes)
FILES = dict(lanes.FILES, **{"box_overlay.py": HERE / "box_overlay.py", "build_overlay.py": HERE / "build_overlay.py",
                             "fnx_bootlab.py": ROOT / "jobs/fnx_bootlab/fnx_bootlab.py",
                             "keep384_jack.json": ROOT / "masks/keep384_jack.json", "run.sh": HERE / "run_overlay.sh"})


def wheels(out: Path) -> list:
    for pkg in (ROOT / "fnx/plugins", HERE / "plugin"):
        subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(pkg)], check=True)
    return sorted(out.glob("arc2_fnx_*.whl"))


def main():
    out = HERE / "_build/box"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")  # bash on the box needs LF
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    for whl in wheels(out):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB")


if __name__ == "__main__":
    main()
