#!/usr/bin/env python3
"""Assemble the flat upload folder for the fnx_acc box job: flashnext_vllm/jobs/fnx_acc/_job/ (gitignored).

fnx_dp2's bundle (env/download/prep/serve helpers + plugin wheels, built like jobs/fnx_dp2/make_bundle.py) plus the
direct client, the ARC Prize prompt, the eval120 challenges and solutions, and the 30-output panel."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # flashnext_vllm/
REPO = ROOT.parent
FILES = {
    # idea farm box batch (Lattice 10-28): r64 farm harness, Son's keep256_reap mask, arms and task splits
    "direct_arm_r64farm.py": HERE / "farm/direct_arm_r64farm.py", "direct_arm_r64farm_pre1028fix.py": HERE / "farm/direct_arm_r64farm_pre1028fix.py", "arc2_loop.py": REPO / "scripts/arc2_loop.py", "h_r64_base.txt": HERE / "farm/h_r64_base.txt",
    "keep256_reap.json": HERE / "farm/keep256_reap.json", "h_variants_farm_v1.json": HERE / "farm/h_variants_farm_v1.json", "h_variants_farm_v2.json": HERE / "farm/h_variants_farm_v2.json",
    "h_farm_b1_targets.json": HERE / "farm/h_farm_b1_targets.json",
    "h_farm_b2_targets.json": HERE / "farm/h_farm_b2_targets.json",
    "h_farm_b3_targets.json": HERE / "farm/h_farm_b3_targets.json",
    "h_farm_b4_targets.json": HERE / "farm/h_farm_b4_targets.json",
    "fnx_acc.py": HERE / "fnx_acc.py", "run.sh": HERE / "run.sh", "targets30.json": HERE / "targets30.json",
    "fnx_dp2.py": ROOT / "jobs/fnx_dp2/fnx_dp2.py", "dptp_selfcheck.py": ROOT / "jobs/fnx_dp2/dptp_selfcheck.py",
    "fnx_boot.py": ROOT / "jobs/fnx_boot/fnx_boot.py", "vllm_metrics.py": ROOT / "arc2vllm/vllm_metrics.py",
    "depth_load.py": ROOT / "arc2vllm/depth_load.py", "profile_families.py": ROOT / "arc2vllm/profile_families.py",
    "prune_experts.py": ROOT / "arc2vllm/prune_experts.py", "requant_dense.py": ROOT / "arc2vllm/requant_dense.py",
    "requant_experts.py": ROOT / "arc2vllm/requant_experts.py", "safetensors_raw.py": ROOT / "arc2vllm/safetensors_raw.py",
    "rl_check.py": HERE / "rl_check.py",
    "gcs_cache.py": ROOT / "arc2vllm/gcs_cache.py", "apply_dense_overlay.py": ROOT / "arc2vllm/apply_dense_overlay.py", "merge_lora_overlay.py": ROOT / "arc2vllm/merge_lora_overlay.py", "ple_bf16_swap.py": ROOT / "arc2vllm/ple_bf16_swap.py",
    "keep384_speedonly.json": ROOT / "masks/keep384_speedonly.json", "keep384_jack.json": ROOT / "masks/keep384_jack.json",
    "keep340_tau.json": ROOT / "masks/cap/keep340_tau.json",
    "keep320_arc2.json": ROOT / "masks/keep320_arc2.json",
    # 10-23 ladder winners (fnxladder-002: REAP x frequency, equal-tau counts; held KL 0.00258 / 0.00450 vs keep384_jack 0.00331)
    "keep384_reapsum_tau.json": ROOT / "masks/reap_arc2/keep384_reapsum_tau.json",
    "keep320_reapsum_tau.json": ROOT / "masks/reap_arc2/keep320_reapsum_tau.json",
    "keep256_reapsum_tau.json": ROOT / "masks/reap_arc2/keep256_reapsum_tau.json",  # Jack 10-23: REAP-256 panel
    "keep192_reapsum_tau.json": ROOT / "masks/reap_arc2_deep/keep192_reapsum_tau.json",  # keep192 RL holdout gates
    "arc-agi-2_training_challenges.json": REPO / "data/arc-agi-2_training_challenges.json",
    "direct_arm.py": REPO / "scripts/direct_arm.py", "arcprize_system_prompt.txt": REPO / "scripts/arcprize_system_prompt.txt",
    "eval120_challenges.json": REPO / "data/arc-agi-2_evaluation_challenges.json",
    "eval_solutions.json": REPO / "data/arc-agi-2_evaluation_solutions.json",
}


def wheel(src: Path, out: Path, extra=()):
    tracked = subprocess.run(["git", "ls-files", "-z", "--", "."], cwd=src, capture_output=True, check=True).stdout
    names = [n for n in tracked.decode().split("\0") if n] + list(extra)
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / src.name
        for n in names:
            (dst / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / n, dst / n)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(dst)], check=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sign", default="", help="comma list of GCS-cached model dirs to ship 12-h signed URLs for (gcs_signed_urls.json)")
    ap.add_argument("--routers", action="append", default=[], help="NAME=PATH: an extra file to ship, e.g. KD routers (FNX_ACC_ROUTERS=NAME) or SFT merged-dense (FNX_ACC_DENSE_OVERLAY=NAME)")
    ap.add_argument("--file", action="append", default=[], help="NAME=PATH: any extra job file (e.g. a screening pool for FNX_ACC_CHALLENGES)")
    a = ap.parse_args()
    for spec in a.routers + a.file:
        name, _, path = spec.partition("=")
        FILES[name] = Path(path)
    for f in sorted((HERE.parent / "fnx_acc_k340" / "harness").glob("*")):  # harness search (10-24): flat h_<name> files
        FILES["h_" + f.name] = f
    for f in sorted((HERE / "farm").glob("h_*.json")):  # idea-farm arms and task splits, shipped under their own names
        FILES.setdefault(f.name, f)
    out = HERE / "_job"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    wheel(ROOT / "fnx/plugins", out, extra=["arc2_fnx_plugins/dp_tp_moe.py", "arc2_fnx_plugins/oom_margin.py"])
    wheel(ROOT / "jobs/fnx_dp2/dptp_entry", out, extra=["pyproject.toml"])
    wheel(ROOT / "jobs/fnx_s48_kaggle/plugin", out)   # arc2_fnx_load (Son's PLE exact-size pinning); fnx_boot installs it only with FNX_BOOT_FNX_LOAD=1
    (out / "src/scripts/router_kd").mkdir(parents=True)   # router_kd for rl_check.py's HF side (imports scripts.router_kd)
    (out / "src/scripts/__init__.py").write_text("")
    for f in sorted((ROOT / "router_kd").glob("*.py")):
        (out / "src/scripts/router_kd" / f.name).write_bytes(f.read_bytes())
    for whl in sorted(out.glob("*.whl")):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    plug = next(out.glob("arc2_fnx_plugins-*.whl"))
    names = zipfile.ZipFile(plug).namelist()
    for mod in ("dp_tp_moe.py", "oom_margin.py", "preempt_log.py"):
        if f"arc2_fnx_plugins/{mod}" not in names:
            raise SystemExit(f"plugin wheel lacks {mod}")
    if a.sign:
        subprocess.run([sys.executable, str(ROOT / "arc2vllm/sign_manifest.py"), str(out / "gcs_signed_urls.json"),
                        *a.sign.split(",")], check=True)
        manifest["gcs_signed_urls.json"] = hashlib.sha256((out / "gcs_signed_urls.json").read_bytes()).hexdigest()
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB")


if __name__ == "__main__":
    main()
