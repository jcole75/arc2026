#!/usr/bin/env python3
"""Assemble the flat upload folder for the DP2 x TP2 box job: jobs/fnx_dp2/_bundle/ (gitignored)."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# public ARC-AGI-2 JSON: the repo's own data/ when this runs from arc2026/flashnext_vllm, else Son's clone of it
ARC_DATA = next((p for p in (ROOT.parent / "data", Path(r"D:\codex-work\arc2026\data"))
                 if (p / "arc-agi-2_training_challenges.json").exists()), ROOT.parent / "data")
FILES = {
    "fnx_dp2.py": ROOT / "jobs/fnx_dp2/fnx_dp2.py",
    "dptp_selfcheck.py": ROOT / "jobs/fnx_dp2/dptp_selfcheck.py",
    "run.sh": ROOT / "jobs/fnx_dp2/run.sh",
    "fnx_boot.py": ROOT / "jobs/fnx_boot/fnx_boot.py",  # env / download / server / replay / level helpers
    "vllm_metrics.py": ROOT / "arc2vllm/vllm_metrics.py",
    "depth_load.py": ROOT / "arc2vllm/depth_load.py",
    "profile_families.py": ROOT / "arc2vllm/profile_families.py",
    "prune_experts.py": ROOT / "arc2vllm/prune_experts.py",
    "requant_dense.py": ROOT / "arc2vllm/requant_dense.py",
    "safetensors_raw.py": ROOT / "arc2vllm/safetensors_raw.py",
    "keep384_speedonly.json": ROOT / "masks/keep384_speedonly.json",
    "keep340_tau.json": ROOT / "masks/cap/keep340_tau.json",  # uneven per-layer keep-340 (ARC-2 capture, equal-tau)
    "arc-agi-2_training_challenges.json": ARC_DATA / "arc-agi-2_training_challenges.json",
}


def wheel(src: Path, out: Path, extra=()):
    """Pure-python wheel built from a temp copy of the git-tracked files (plus `extra`), so neither build/ and
    egg-info nor other sessions' untracked work end up in it."""
    tracked = subprocess.run(["git", "ls-files", "-z", "--", "."], cwd=src, capture_output=True, check=True).stdout
    names = [n for n in tracked.decode().split("\0") if n] + list(extra)
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / src.name
        for n in names:
            (dst / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / n, dst / n)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(dst)], check=True)


def main():
    out = ROOT / "jobs/fnx_dp2/_bundle"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")  # bash on the box needs LF
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    # the plugin package (with dp_tp_moe) and the entry-point wheel that registers dp_tp_moe; both inert unless
    # their ARC2_FNX_* env is set
    wheel(ROOT / "fnx/plugins", out, extra=["arc2_fnx_plugins/dp_tp_moe.py", "arc2_fnx_plugins/oom_margin.py"])
    wheel(ROOT / "jobs/fnx_dp2/dptp_entry", out, extra=["pyproject.toml"])
    for whl in sorted(out.glob("*.whl")):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    import zipfile
    plug = next(out.glob("arc2_fnx_plugins-*.whl"))
    names = zipfile.ZipFile(plug).namelist()
    for mod in ("dp_tp_moe.py", "oom_margin.py", "preempt_log.py"):
        if f"arc2_fnx_plugins/{mod}" not in names:
            raise SystemExit(f"plugin wheel lacks {mod}")
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB")


if __name__ == "__main__":
    main()
