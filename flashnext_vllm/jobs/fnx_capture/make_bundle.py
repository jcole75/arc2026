#!/usr/bin/env python3
"""Assemble the flat upload folder for the Flash-Next routing-capture box job: jobs/fnx_capture/_bundle/ (gitignored)."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JACK = Path(r"D:\codex-work\arc2026")
ARC_DATA = JACK / "data"  # public ARC-AGI-2 JSON, as shipped in Jack's repo
FILES = {
    "fnx_capture.py": ROOT / "jobs/fnx_capture/fnx_capture.py",
    "run.sh": ROOT / "jobs/fnx_capture/run.sh",
    "fnx_boot.py": ROOT / "jobs/fnx_boot/fnx_boot.py",  # env / download / server helpers
    "vllm_metrics.py": ROOT / "arc2vllm/vllm_metrics.py",
    "depth_load.py": ROOT / "arc2vllm/depth_load.py",
    "make_uneven_masks.py": ROOT / "arc2vllm/make_uneven_masks.py",
    "direct_arm.py": ROOT / "third_party/arc2026/direct_arm.py",  # Jack's client, unchanged
    "arcprize_system_prompt.txt": ROOT / "third_party/arc2026/arcprize_system_prompt.txt",
    "capture_panel_arc2_v1.json": ROOT / "fnx/capture/capture_panel_arc2_v1.json",  # our own panel
    "arc-agi-2_training_challenges.json": ARC_DATA / "arc-agi-2_training_challenges.json",
}


def main():
    out = ROOT / "jobs/fnx_capture/_bundle"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")  # bash on the box needs LF
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    # the plugin package as a pure-python wheel (the box folder is flat); inert unless its ARC2_FNX_* env is set
    subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(ROOT / "fnx/plugins")],
                   check=True)
    for whl in out.glob("arc2_fnx_plugins-*.whl"):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB")


if __name__ == "__main__":
    main()
