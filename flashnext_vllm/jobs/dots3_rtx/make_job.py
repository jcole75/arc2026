#!/usr/bin/env python3
"""Assemble the flat upload folder for the dots3_rtx box job: _job/ (gitignored). --sign NAME ships 12-h signed URLs."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
FILES = {"run.sh": HERE / "run.sh", "gcs_cache.py": REPO / "flashnext_vllm/arc2vllm/gcs_cache.py",
         "direct_arm.py": REPO / "scripts/direct_arm.py", "arcprize_system_prompt.txt": REPO / "scripts/arcprize_system_prompt.txt",
         "eval_challenges.json": REPO / "data/arc-agi-2_evaluation_challenges.json",
         "eval_solutions.json": REPO / "data/arc-agi-2_evaluation_solutions.json",
         "panel_v60.json": REPO / "flashnext_vllm/jobs/fnx_acc_k340/harness/panel_v60.json"}
ap = argparse.ArgumentParser(); ap.add_argument("--sign", default="dots3-keep96-int4"); a = ap.parse_args()
out = HERE / "_job"; shutil.rmtree(out, ignore_errors=True); out.mkdir()
for n, s in FILES.items():
    (out / n).write_bytes(s.read_bytes())
shutil.copytree(HERE / "plugin", out / "plugin", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "build"))
if a.sign:
    subprocess.run([sys.executable, str(REPO / "flashnext_vllm/arc2vllm/sign_manifest.py"), str(out / "gcs_signed_urls.json"),
                    *a.sign.split(",")], check=True)
print(out, sorted(p.name for p in out.iterdir()))
