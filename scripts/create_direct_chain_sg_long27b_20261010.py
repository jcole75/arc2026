#!/usr/bin/env python3
"""Long-27B variant of the second-guess notebook (2026-10-09 submission): NVARC fast pass, 27B for the rest of the clock.

Why (2026-10-09): every team that jumped to 55-68 after ARC Prize's Qwen3.8-27B result (10-01) runs the full ~11.5 h,
apparently giving the 27B the whole window; our runs give NVARC ~5 h first, so the 27B reaches only ~140-160 of the
hidden outputs. Same NVARC knobs as the 10-04 fast-pass notebook (built, never run): MAX_SECONDS_PER_KEY 1200 -> 180,
TRAIN_AUG_PERMUTE_N 4 -> 1. The direct phase already runs to the clock deadline, so the freed time goes to the 27B.
Everything else as 10-09: chain + second-guess follow-up, prefix caching on, 100k cap, direct-first merge.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-v030-20261009.ipynb"
OUT = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-v030-20261010.ipynb"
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

sub(one(lambda s: s.startswith("%%writefile settings.py")),
    [("MAX_SECONDS_PER_KEY = 1200", "MAX_SECONDS_PER_KEY = 180  # long-27B: NVARC fast pass (10-04 fast-pass knobs)"),
     ("TRAIN_AUG_PERMUTE_N = 4", "TRAIN_AUG_PERMUTE_N = 1  # long-27B: NVARC fast pass")])
sub(one(lambda s: "SETTINGS = {'model_dataset'" in s),
    [("'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_chain_sg'",
      "'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_chain_sg_long27b'")])
# the primary cell compares the resolved NVARC settings with a "repair specification" dict: update it to the fast-pass
# values (the 10-04 fast-pass notebook's expected dict: 180 s per key, permute 1, TRAIN_AUG_COUNT 8 = 8 * permute)
sub(one(lambda s: "expected_primary_settings = {" in s),
    [("'MAX_SECONDS_PER_KEY': 1200, 'MAX_SECONDS_PER_GROUP': None", "'MAX_SECONDS_PER_KEY': 180, 'MAX_SECONDS_PER_GROUP': None"),
     ("'TRAIN_AUG_PERMUTE_N': 4, 'TRAIN_AUG_EXACT_COUNT': None, 'TRAIN_AUG_COUNT': 32",
      "'TRAIN_AUG_PERMUTE_N': 1, 'TRAIN_AUG_EXACT_COUNT': None, 'TRAIN_AUG_COUNT': 8")])
# settings.py is checked against expected_runtime_hashes: swap in the hash of the edited body
st_body = src(one(lambda s: s.startswith("%%writefile settings.py"))).split("\n", 1)[1]
new_hash = hashlib.sha256(st_body.encode()).hexdigest()
OLD_HASH = "74ff86e0e2e1687d6afece1bf4da102a272e66fb7ad32901238f87a4ddfc8c80"
sub(one(lambda s: "expected_runtime_hashes = {" in s and OLD_HASH in s),
    [(f"'settings.py': ['{OLD_HASH}']", f"'settings.py': ['{new_hash}']")])
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print(json.dumps({"output": str(OUT), "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}))
