#!/usr/bin/env python3
"""Assemble the upload folder of the fnx_ladder box job: flashnext_vllm/jobs/fnx_ladder/_job/ (gitignored).

    make_job.py --examples EXDIR --masks MASKDIR        (EXDIR from router_kd/arc2_examples.py; MASKDIR from make_reap_masks.py)
Layout: run.sh, src/scripts/{__init__.py, router_kd/*.py}, examples/{examples.jsonl, selection.json, ...}, masks/{keep384_jack, keep*_*_*}.json.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # flashnext_vllm/


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", type=Path, required=True)
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, default=None, help="teacher cache dir to ship (MODE=kd)")
    a = ap.parse_args()
    out = HERE / "_job"
    shutil.rmtree(out, ignore_errors=True)
    (out / "src/scripts/router_kd").mkdir(parents=True)
    (out / "src/scripts/__init__.py").write_text("")
    for f in sorted((ROOT / "router_kd").glob("*.py")):
        shutil.copy2(f, out / "src/scripts/router_kd" / f.name)
    (out / "examples").mkdir()
    for n in ("examples.jsonl", "selection.json", "index.jsonl", "summary.json"):
        shutil.copy2(a.examples / n, out / "examples" / n)
    (out / "masks").mkdir()
    shutil.copy2(ROOT / "masks/keep384_jack.json", out / "masks/keep384_jack.json")
    for f in sorted(a.masks.glob("keep*_*_*.json")):
        shutil.copy2(f, out / "masks" / f.name)
    if a.teacher:
        shutil.copytree(a.teacher, out / "teacher")
    (out / "run.sh").write_bytes((HERE / "run.sh").read_bytes().replace(b"\r\n", b"\n"))
    manifest = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB")


if __name__ == "__main__":
    main()
