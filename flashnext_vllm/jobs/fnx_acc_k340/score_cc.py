#!/usr/bin/env python3
"""Score a continue-capped download: which resumed outputs now answer correctly, and the first pass's new total.

  python jobs/fnx_acc_k340/score_cc.py <cc download>/cc_<arm>/records.jsonl <first-pass client dir>
"""
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("ARC2026_DIR") or (_ROOT.parent if (_ROOT.parent / "data").is_dir()
                                              else r"D:\codex-work\arc2026")) / "data"


def main():
    cc, first = Path(sys.argv[1]), Path(sys.argv[2])
    sol = json.loads((DATA / "arc-agi-2_evaluation_solutions.json").read_text())
    rows = [json.loads(l) for l in cc.read_text().splitlines() if l.strip()]
    last = {}
    for l in (first / "records.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if r.get("attempt", 1) == 1 and not r.get("second_guess"):
                last[(r["task"], r["test_index"])] = r
    base = sum(1 for (t, i), r in last.items() if r.get("grid") == sol[t][i])
    new = 0
    for r in rows:
        ok = r.get("grid") == sol[r["task"]][r["test_index"]]
        new += ok
        print(f"{r['task']}_{r['test_index']}: {'SOLVED' if ok else ('wrong' if r.get('parsed') else 'none')}  "
              f"{r.get('finish')}  +{r.get('continued_tokens')} tokens (first pass {r.get('first_pass_tokens')})")
    print(f"resumed {len(rows)}, answered {sum(1 for r in rows if r.get('parsed'))}, newly solved {new}; "
          f"first pass {base}/{len(last)} -> {base + new}/{len(last)}; "
          f"extra tokens {sum(r.get('continued_tokens') or 0 for r in rows):,}")


if __name__ == "__main__":
    main()
