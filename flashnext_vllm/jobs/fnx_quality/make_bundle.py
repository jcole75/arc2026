#!/usr/bin/env python3
"""Assemble the flat upload folder for the Flash-Next quality job: jobs/fnx_quality/_bundle/ (gitignored).

The lanes bundle (fnx_lanes / fnx_boot helpers, pruner, requant, kernel check) plus fnx_quality.py, tf_corpus.py,
Jack's direct_arm client and system prompt (unchanged), the public ARC-AGI-2 eval challenges (no solutions), the
first 30 dev40 targets, the held-out reasoning traces packed into one file, and the masks given.
Usage: make_bundle.py --traces CAPTURE_DIR/client_heldout/traces --masks MASK.json [MASK.json ...]
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JACK = Path(r"D:\codex-work\arc2026")
spec = importlib.util.spec_from_file_location("lanes_bundle", ROOT / "jobs/fnx_lanes/make_bundle.py")
lanes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lanes)
FILES = dict(lanes.FILES, **{
    "fnx_quality.py": ROOT / "jobs/fnx_quality/fnx_quality.py",
    "tf_corpus.py": ROOT / "jobs/fnx_quality/tf_corpus.py",
    "run.sh": ROOT / "jobs/fnx_quality/run.sh",
    "direct_arm.py": ROOT / "third_party/arc2026/direct_arm.py",  # Jack's client, unchanged
    "arcprize_system_prompt.txt": ROOT / "third_party/arc2026/arcprize_system_prompt.txt",
    "arc-agi-2_evaluation_challenges.json": JACK / "data/arc-agi-2_evaluation_challenges.json",  # no solutions
})
DEV40 = JACK / "data/dev_slices/dev40_eval120_armE_20261013.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--masks", type=Path, nargs="*", default=[])
    a = ap.parse_args()
    out = ROOT / "jobs/fnx_quality/_bundle"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    files = dict(FILES, **{m.name: m for m in a.masks})
    for name, src in files.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")  # bash on the box needs LF
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    # Jack's KV-aware adaptive admission (arc2026 scripts/patch_direct_admission.py) on our copy of his client:
    # inert unless --admission-kv-high is passed
    patch = JACK / "scripts/patch_direct_admission.py"
    subprocess.run([sys.executable, str(patch), str(FILES["direct_arm.py"]), str(out / "direct_arm.py")], check=True)
    manifest["direct_arm.py"] = hashlib.sha256((out / "direct_arm.py").read_bytes()).hexdigest()
    (out / "ADMISSION_PATCH.txt").write_text(f"direct_arm.py patched with {patch.name} "
                                              f"sha256 {hashlib.sha256(patch.read_bytes()).hexdigest()}\n")
    manifest["ADMISSION_PATCH.txt"] = hashlib.sha256((out / "ADMISSION_PATCH.txt").read_bytes()).hexdigest()
    traces = [json.load(gzip.open(p)) for p in sorted(a.traces.glob("*.json.gz"))]
    blob = gzip.compress(json.dumps(traces).encode())
    (out / "traces_heldout.json.gz").write_bytes(blob)
    manifest["traces_heldout.json.gz"] = hashlib.sha256(blob).hexdigest()
    dev30 = json.loads(DEV40.read_text())[:30]
    (out / "dev30_eval120_armE.json").write_text(json.dumps(dev30) + "\n")
    manifest["dev30_eval120_armE.json"] = hashlib.sha256((out / "dev30_eval120_armE.json").read_bytes()).hexdigest()
    subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(ROOT / "fnx/plugins")],
                   check=True)
    for whl in out.glob("arc2_fnx_plugins-*.whl"):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB,", len(traces),
          "traces,", len(dev30), "targets")


if __name__ == "__main__":
    main()
