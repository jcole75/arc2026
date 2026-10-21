#!/usr/bin/env python3
"""Assemble the flat upload folder for the Flash-Next speed-lab box job: jobs/fnx_speed/_bundle/ (gitignored).
The lanes bundle (fnx_lanes.py is imported for its configs) plus fnx_speed.py and its run.sh, the BF16-drafter
converter, Jack's keep-384 mask, and (--history DIR) saved client traces of ARC-2 *training* tasks packed as
history_traces.json.gz for the chat workload (never evaluation-task traces)."""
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
spec = importlib.util.spec_from_file_location("lanes_bundle", ROOT / "jobs/fnx_lanes/make_bundle.py")
lanes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lanes)
FILES = dict(lanes.FILES, **{"fnx_speed.py": ROOT / "jobs/fnx_speed/fnx_speed.py",
                             "run.sh": ROOT / "jobs/fnx_speed/run.sh",
                             "make_bf16_drafter.py": ROOT / "arc2vllm/make_bf16_drafter.py",
                             "keep384_jack.json": ROOT / "masks/keep384_jack.json"})


def pack_history(src: Path, out: Path) -> int:
    """One .json.gz list from a directory of per-trace .json.gz files; refuses evaluation tasks."""
    ev = json.loads((lanes.ARC_DATA / "arc-agi-2_evaluation_challenges.json").read_text())
    recs = [json.load(gzip.open(f)) for f in sorted(src.glob("*.json.gz"))]
    bad = sorted({r["task"] for r in recs if r["task"] in ev})
    if bad:
        sys.exit(f"history traces include evaluation tasks: {bad[:5]}")
    with gzip.open(out, "wt") as fh:
        json.dump(recs, fh)
    return len(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", type=Path, default=None, help="directory of saved training-task client traces")
    a = ap.parse_args()
    out = ROOT / "jobs/fnx_speed/_bundle"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")  # bash on the box needs LF
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    if a.history:
        n = pack_history(a.history, out / "history_traces.json.gz")
        manifest["history_traces.json.gz"] = hashlib.sha256((out / "history_traces.json.gz").read_bytes()).hexdigest()
        print("history traces", n)
    subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(ROOT / "fnx/plugins")],
                   check=True)
    for whl in out.glob("arc2_fnx_plugins-*.whl"):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB")


if __name__ == "__main__":
    main()
