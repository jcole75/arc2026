#!/usr/bin/env python3
"""Second-guess variant of the chain notebook (2026-10-08, 36.94).

- `direct_arm.py --second-guess`: after each answered output (finish=stop), one follow-up in the same conversation asks
  for a different interpretation and grid (16k cap); it fills attempt_2, and the direct-first merge ranks it ahead of
  NVARC. eval120 replay of the chain conversations on the vLLM 0.30 build: 10 new solves of 97 wrong first answers for
  1.30M follow-up tokens (130k per new solve, task-bootstrap 95% CI 80-275k) vs 264k per solve for first attempts on
  the largest third of tasks (the ones Kaggle does not reach) and ~690k for an independent second draw.
- Everything else as the chain notebook: prefix caching on (the follow-up re-reads the cached conversation), 100k cap.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-v030-20261008.ipynb"
OUT = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-v030-20261009.ipynb"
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
for old, new in (("'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_chain'",
                  "'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_chain_sg'"),
                 ("'direct_chain_tests': True}", "'direct_chain_tests': True, 'direct_second_guess': True}"),
                 # the second-draw round never started on Kaggle (first attempts use the clock); the follow-up fills attempt_2
                 ("'direct_attempts': 2", "'direct_attempts': 1")):
    assert t.count(old) == 1, old
    t = t.replace(old, new)
st["source"] = t.splitlines(keepends=True)
# 3. run cell passes the second-guess flag
run = one(lambda s: "def _merge_direct(" in s); t = src(run)
old = '''        *(["--chain-tests", "--context-tokens", str(SETTINGS["server_context_tokens"])] if SETTINGS.get("direct_chain_tests") else []),
'''
assert t.count(old) == 1
t = t.replace(old, old + '''        *(["--second-guess"] if SETTINGS.get("direct_second_guess") else []),
''')
run["source"] = t.splitlines(keepends=True)
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print(json.dumps({"output": str(OUT), "direct_arm_sha256": new_hash, "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}))
