#!/usr/bin/env python3
"""Direct-first notebook with the model's default fp32 SSM state (drop --mamba-ssm-cache-dtype float16).

Holdout30 A/B on the GH200 (2026-10-06): fp16 state made paired attempts 9% longer (ratio 1.092, 95% CI 1.033-1.152;
fp32-vs-fp32 control 1.02) and solved 20/50 vs 24 and 21 for fp32, so its ~10% extra KV pool does not pay.
"""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-first-v030-20261006.ipynb"
OUT = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-first-fp32ssm-v030-20261006.ipynb"
nb = json.loads(BASE.read_text())
cell = [c for c in nb["cells"] if "SETTINGS = {'model_dataset'" in "".join(c["source"])]
assert len(cell) == 1
text = "".join(cell[0]["source"])
old = "'server_extra_args': ['--mamba-ssm-cache-dtype', 'float16']"
assert text.count(old) == 1, "fp16 SSM arg not found"
text = text.replace(old, "'server_extra_args': []")
text = text.replace("'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_first'",
                    "'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_first_fp32ssm'")
cell[0]["source"] = text.splitlines(keepends=True)
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print(json.dumps({"output": str(OUT), "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}))
