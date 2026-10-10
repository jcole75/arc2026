#!/usr/bin/env python3
"""Long-27B + host KV tier notebook with the stream ceiling lowered from 32 to 16 (candidate for 2026-10-11).

Why: the 10-10 Kaggle L4x4 bench showed the production config (32 in flight) filling the real KV pool (~0.95M tokens)
at ~20 min and then preempting/recomputing for the rest of the run (160-240 tok/s instead of ~500; 575 preemptions in
150 min). vLLM admits to max-num-seqs at shallow depth without reserving for decode growth, so the ceiling must be the
number of deep streams that fit. GH200 arm (e) (full attention, 43 GB KV pool, about Kaggle's 47 GB) ran 16 streams at
60-100k depth with zero preemptions. The host tier stays as insurance against residual preemption.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-v030-20261010.ipynb"
OUT = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-n16-v030-20261010.ipynb"
src = lambda c: "".join(c["source"])
nb = json.loads(BASE.read_text())
hits = [c for c in nb["cells"] if "SETTINGS = {'model_dataset'" in src(c)]
assert len(hits) == 1
t = src(hits[0])
for old, new in (("'max_num_seqs': 32", "'max_num_seqs': 16"),
                 ("'direct_concurrency': 32", "'direct_concurrency': 16"),
                 ("'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_chain_sg_long27b_offload'",
                  "'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_chain_sg_long27b_offload_n16'")):
    assert t.count(old) == 1, old
    t = t.replace(old, new)
hits[0]["source"] = t.splitlines(keepends=True)
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print(json.dumps({"output": str(OUT), "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}))
