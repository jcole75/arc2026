#!/usr/bin/env python3
"""Assemble the flat upload folder for the 27B speed box job: jobs/q27_speed/_bundle/ (gitignored)."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # flashnext_vllm/
REPO = ROOT.parent                          # jcole75/arc2026
FILES = {
    "q27_speed.py": ROOT / "jobs/q27_speed/q27_speed.py",
    "run.sh": ROOT / "jobs/q27_speed/run.sh",
    "fnx_boot.py": ROOT / "jobs/fnx_boot/fnx_boot.py",
    "vllm_metrics.py": ROOT / "arc2vllm/vllm_metrics.py",
    "depth_load.py": ROOT / "arc2vllm/depth_load.py",
    "direct_arm.py": REPO / "scripts/direct_arm.py",
    "arcprize_system_prompt.txt": REPO / "scripts/arcprize_system_prompt.txt",
    "arc-agi-2_evaluation_challenges.json": REPO / "data/arc-agi-2_evaluation_challenges.json",
    "targets30.json": ROOT / "jobs/fnx_acc/targets30.json",
}


def main():
    out = ROOT / "jobs/q27_speed/_bundle"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    # the env-gated plugin wheel (fnx_boot.phase_env installs it): ARC2_FNX_FORCE_CAR for the +fcar arm
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(ROOT / "fnx/plugins")],
                   check=True)
    # the client with the entry's KV-aware admission (patch_direct_admission, as build_notebook applies it inline)
    sys.path.insert(0, str(REPO / "scripts"))
    import patch_direct_admission
    (out / "direct_arm.py").write_text(patch_direct_admission.patch((out / "direct_arm.py").read_text()))
    manifest["direct_arm.py"] = hashlib.sha256((out / "direct_arm.py").read_bytes()).hexdigest()
    # Q27_WHEEL=<path>: ship that exact plugin wheel (the entry's dataset copy) instead of a fresh build
    import os
    if os.environ.get("Q27_WHEEL"):
        for whl in out.glob("arc2_fnx_plugins-*.whl"):
            whl.unlink()
        shutil.copy(os.environ["Q27_WHEEL"], out)
    for whl in out.glob("arc2_fnx_plugins-*.whl"):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB")


if __name__ == "__main__":
    main()
