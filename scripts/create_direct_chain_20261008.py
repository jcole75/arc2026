#!/usr/bin/env python3
"""Chain + cap + prefix-caching variant of the fp32-SSM notebook (36.94).

- Chained multi-input prompts (`direct_arm.py --chain-tests`): test 1 as usual, later test inputs of the same task asked in
  the same conversation with earlier reasoning kept. holdout30: 20 vs 21 pass@2 with 29% fewer tokens (~+14% solves per
  token); 120-task confirmation runs alongside the canary.
- Prefix caching ON (chained follow-ups re-read ~90k tokens of history; caching costs ~3.5% of the KV pool).
- 100k completion cap (102,400): under Kaggle sampling no correct answer exceeded 99k on 172 outputs; a 96k cap saved 5%
  of tokens and lost 1/172.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-first-fp32ssm-v030-20261006.ipynb"
OUT = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-v030-20261008.ipynb"
src = lambda c: "".join(c["source"])
nb = json.loads(BASE.read_text())

def one(pred):
    hits = [c for c in nb["cells"] if pred(src(c))]
    assert len(hits) == 1, len(hits)
    return hits[0]

# 1. client
w = one(lambda s: s.split("\n", 1)[0].startswith("%%writefile") and s.split("\n", 1)[0].endswith("scripts/direct_arm.py"))
header = src(w).split("\n", 1)[0]
body = (ROOT / "scripts/direct_arm.py").read_text()
w["source"] = (header + "\n" + body).splitlines(keepends=True)
new_hash = hashlib.sha256(src(w).split("\n", 1)[1].encode()).hexdigest()
man = one(lambda s: "'scripts/direct_arm.py': '" in s)
t = src(man); i = t.index("'scripts/direct_arm.py': '") + len("'scripts/direct_arm.py': '")
man["source"] = (t[:i] + new_hash + t[i + 64:]).splitlines(keepends=True)
# 2. settings
st = one(lambda s: "SETTINGS = {'model_dataset'" in s); t = src(st)
for old, new in (("'prefix_caching': False", "'prefix_caching': True"),
                 ("'direct_max_tokens': 245760", "'direct_max_tokens': 102400"),
                 ("'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_first_fp32ssm'",
                  "'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_chain'"),
                 ("'direct_slot_policy': 'direct_first'}", "'direct_slot_policy': 'direct_first', 'direct_chain_tests': True}")):
    assert t.count(old) == 1, old
    t = t.replace(old, new)
st["source"] = t.splitlines(keepends=True)
# 3. run cell passes the chain flags
run = one(lambda s: "def _merge_direct(" in s); t = src(run)
old = '''        *([] if HIDDEN_RERUN else ["--no-think"]),
    ]'''
assert t.count(old) == 1
t = t.replace(old, '''        *([] if HIDDEN_RERUN else ["--no-think"]),
        *(["--chain-tests", "--context-tokens", str(SETTINGS["server_context_tokens"])] if SETTINGS.get("direct_chain_tests") else []),
    ]''')
run["source"] = t.splitlines(keepends=True)
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print(json.dumps({"output": str(OUT), "direct_arm_sha256": new_hash, "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}))
