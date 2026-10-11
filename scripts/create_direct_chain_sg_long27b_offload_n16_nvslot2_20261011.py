#!/usr/bin/env python3
"""n16 notebook with the slot-2 fix (2026-10-11): the 10-09 second-guess entry scored 34.03 vs 36.94/38.61 because the
follow-up grid displaced NVARC's top answer from slot 2 on every output the 27B answered. New order:
[27B first answer, NVARC top answer (if distinct), 27B follow-up, NVARC second answer], first two distinct grids.
The follow-up now fills only holes and duplicates. The provenance guard (every grid is NVARC's or the 27B's) is unchanged.
"""
import argparse, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--base", default=str(ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-n16-v030-20261010.ipynb"))
ap.add_argument("--out", default=str(ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-n16-nvslot2-v030-20261011.ipynb"))
ap.add_argument("--run-id-from", default="nvarc_opencode_l4_readable_20260922_orig4b_direct_chain_sg_long27b_offload_n16")
a = ap.parse_args(); BASE = Path(a.base); OUT = Path(a.out)
src = lambda c: "".join(c["source"])
nb = json.loads(BASE.read_text())

def one(pred):
    hits = [c for c in nb["cells"] if pred(src(c))]
    assert len(hits) == 1, len(hits)
    return hits[0]

def sub(cell, pairs):
    t = src(cell)
    for old, new in pairs:
        assert t.count(old) == 1, old
        t = t.replace(old, new)
    cell["source"] = t.splitlines(keepends=True)

sub(one(lambda s: "def _merge_direct(" in s),
    [('''            order = []
            for grid in answers + nvarc:
                if grid not in order:
                    order.append(grid)''',
      '''            # 2026-10-11: NVARC's top answer keeps slot 2; the 27B follow-up (answers[1:]) fills only holes and
            # duplicates (the 10-09 entry let the follow-up displace NVARC and scored 34.03 vs 36.94/38.61).
            order = []
            for grid in answers[:1] + nvarc[:1] + answers[1:] + nvarc[1:]:
                if grid not in order:
                    order.append(grid)''')])
sub(one(lambda s: "SETTINGS = {'model_dataset'" in s),
    [(f"'run_id': '{a.run_id_from}'", f"'run_id': '{a.run_id_from}_nvslot2'")])
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print(json.dumps({"output": str(OUT), "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}))
