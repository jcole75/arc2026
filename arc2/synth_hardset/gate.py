"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: The family gate. Runs each family's solve() on the real public-eval puzzle it is modelled on
  and checks every train and test pair. build.py refuses to generate from a family that fails, and
  the result goes into every manifest. Run directly to print the table:
      python3 -m arc2.synth_hardset.gate
SRP/DRY check: Pass - reuses common.load_eval_task and the ENABLED registry; no other gate exists.
"""
from __future__ import annotations

import json
import sys

from .common import Family, load_eval_task
from .families import ENABLED


def gate_family(fam: Family) -> dict:
    task = load_eval_task(fam.real_id)
    results = []
    for split in ("train", "test"):
        for i, pair in enumerate(task[split]):
            try:
                ok = fam.solve(task, pair["input"]) == pair["output"]
                err = None
            except Exception as exc:  # a crash is a gate failure, recorded with its message
                ok, err = False, f"{type(exc).__name__}: {exc}"
            results.append({"pair": f"{split}[{i}]", "ok": ok, **({"error": err} if err else {})})
    return {"family": fam.name, "real_id": fam.real_id, "solver_version": fam.version,
            "passed": all(r["ok"] for r in results), "pairs": results}


def gate_all(names=None) -> dict[str, dict]:
    fams = ENABLED if names is None else {n: ENABLED[n] for n in names}
    return {n: gate_family(f) for n, f in fams.items()}


if __name__ == "__main__":
    report = gate_all()
    for name, r in report.items():
        marks = " ".join(("ok" if p["ok"] else "FAIL") for p in r["pairs"])
        print(f"{name:14s} {r['real_id']}  {'PASS' if r['passed'] else 'FAIL'}  {marks}")
    if "--json" in sys.argv:
        print(json.dumps(report, indent=2))
    sys.exit(0 if all(r["passed"] for r in report.values()) else 1)
