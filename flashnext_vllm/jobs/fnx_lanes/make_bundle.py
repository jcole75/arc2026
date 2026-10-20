#!/usr/bin/env python3
"""Assemble the flat upload folder for the Flash-Next max-lanes box job: jobs/fnx_lanes/_bundle/ (gitignored)."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARC_DATA = Path(r"D:\codex-work\arc2026\data")  # public ARC-AGI-2 JSON, as shipped in Jack's repo
FILES = {
    "fnx_lanes.py": ROOT / "jobs/fnx_lanes/fnx_lanes.py",
    "run.sh": ROOT / "jobs/fnx_lanes/run.sh",
    "fnx_boot.py": ROOT / "jobs/fnx_boot/fnx_boot.py",  # env / download / server / replay helpers
    "vllm_metrics.py": ROOT / "arc2vllm/vllm_metrics.py",
    "depth_load.py": ROOT / "arc2vllm/depth_load.py",
    "profile_families.py": ROOT / "arc2vllm/profile_families.py",
    "prune_experts.py": ROOT / "arc2vllm/prune_experts.py",
    "requant_dense.py": ROOT / "arc2vllm/requant_dense.py",
    "safetensors_raw.py": ROOT / "arc2vllm/safetensors_raw.py",
    "keep384_speedonly.json": ROOT / "masks/keep384_speedonly.json",
    "keep104_speedonly.json": ROOT / "masks/keep104_speedonly.json",
    "keep100_speedonly.json": ROOT / "masks/keep100_speedonly.json",
    "keep152_speed.json": ROOT / "masks/keep152_speed.json",
    "keep200_speed.json": ROOT / "masks/keep200_speed.json",
    "keep340_speed.json": ROOT / "masks/keep340_speed.json",
    "keep256_arc2.json": ROOT / "masks/keep256_arc2.json",
    "check_qsa_fp8.py": ROOT / "fnx/plugins/check_qsa_fp8.py",
    "arc-agi-2_training_challenges.json": ARC_DATA / "arc-agi-2_training_challenges.json",
}


def main():
    out = ROOT / "jobs/fnx_lanes/_bundle"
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
