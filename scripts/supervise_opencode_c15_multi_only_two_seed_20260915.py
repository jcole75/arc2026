#!/usr/bin/env python3
"""Wait for the seed-19 report, then seal the declared two-seed summary."""
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
READY = ROOT / 'docs/experiments/opencode_c15_multi_only_validation_seed19_result_20260915.json'
OUT = ROOT / 'docs/experiments/opencode_c15_multi_only_two_seed_result_20260915.json'
REPORT = ROOT / 'scripts/report_opencode_c15_multi_only_two_seed_20260915.py'
while not READY.exists() and not OUT.exists():
    time.sleep(20)
if not OUT.exists():
    subprocess.run([str(ROOT / '.venv/bin/python'), str(REPORT)], cwd=ROOT, check=True)
