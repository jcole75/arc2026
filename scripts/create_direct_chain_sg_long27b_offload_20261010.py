#!/usr/bin/env python3
"""Long-27B notebook + vLLM's native host-RAM KV tier (ARC-3's "hicache" idea, measured on the 10-10 Kaggle bench).

Kaggle L4x4 bench, production flags, 32 xhigh requests in flight, 150 min each: full attention hits 100% KV at ~20 min
and then preempts/recomputes for the rest of the run (575 preemptions, 2.38M tokens generated); with
--kv-offloading-size 32 (GB of host RAM; Kaggle has 188 GB) --kv-offloading-backend native, preempted requests reload
from RAM instead of recomputing: 156 preemptions, 2.95M tokens (+24%), same model and flags otherwise.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-v030-20261010.ipynb"
OUT = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-v030-20261010.ipynb"
src = lambda c: "".join(c["source"])
nb = json.loads(BASE.read_text())
hits = [c for c in nb["cells"] if "SETTINGS = {'model_dataset'" in src(c)]
assert len(hits) == 1
t = src(hits[0])
for old, new in (("'server_extra_args': []", "'server_extra_args': ['--kv-offloading-size', '32', '--kv-offloading-backend', 'native']"),
                 ("'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_chain_sg_long27b'",
                  "'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_chain_sg_long27b_offload'")):
    assert t.count(old) == 1, old
    t = t.replace(old, new)
hits[0]["source"] = t.splitlines(keepends=True)
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print(json.dumps({"output": str(OUT), "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}))
