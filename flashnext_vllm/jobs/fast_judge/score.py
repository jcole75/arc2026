#!/usr/bin/env python3
"""Local scorer: the columns and completion-order budget curve of x3_audit_loop.sh."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

HEADER = "| arm | job | submission_2att | score_x3 | first_two_grids | first_pass | 2.5M | 3M | 4M | 5M | 6M | tokens M | cap rate | finished (CT) |"
BUDGETS = [2.5, 3.0, 4.0, 5.0, 6.0]


def score(records, submission, solutions, targets):
    targets = [tuple(t) for t in targets]
    allowed = set(targets)
    slots, by = defaultdict(list), defaultdict(list)
    cumulative, curve, bi = 0.0, [], 0

    def two():
        return sum(solutions[t][j] in grids[:2] for (t, j), grids in slots.items())

    for r in records:
        k = r["task"], r["test_index"]
        if k not in allowed:
            raise ValueError(f"record outside frozen holdout: {k}")
        cumulative += (r.get("usage") or {}).get("completion_tokens", 0) / 1e6
        while bi < len(BUDGETS) and cumulative > BUDGETS[bi]:
            curve.append(two())
            bi += 1
        g = r.get("grid")
        if g is not None and g not in slots[k]:
            slots[k].append(g)
        by[k].append(r)
    while bi < len(BUDGETS):
        curve.append(two())
        bi += 1
    first = any_correct = 0
    for (t, j), rs in by.items():
        rs.sort(key=lambda r: (r["attempt"], r.get("chain_step", 0)))
        first += rs[0].get("grid") == solutions[t][j]
        any_correct += any(r.get("grid") == solutions[t][j] for r in rs)
    sub = None if submission is None else sum(
        t in submission and j < len(submission[t]) and solutions[t][j] in
        (submission[t][j].get("attempt_1"), submission[t][j].get("attempt_2")) for t, j in targets)
    return {"submission_2att": sub, "score_x3": any_correct, "first_two_grids": two(), "first_pass": first,
            "curve": dict(zip(map(str, BUDGETS), curve)), "tokens_m": cumulative,
            "cap_rate": sum(r.get("finish") == "length" for r in records) / max(1, len(records)),
            "records": len(records), "outputs_seen": len(by), "outputs_total": len(targets)}


def markdown(result, arm, job, when):
    values = [arm, job, result["submission_2att"], result["score_x3"], result["first_two_grids"],
              result["first_pass"], *result["curve"].values(), f'{result["tokens_m"]:.2f}',
              f'{result["cap_rate"]:.3f}', when]
    return "| " + " | ".join(map(str, values)) + " |"


def main():
    repo = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path, help="downloaded box output directory")
    ap.add_argument("--job", required=True)
    ap.add_argument("--solutions", type=Path, default=repo / "data/arc-agi-2_evaluation_solutions.json")
    ap.add_argument("--targets", type=Path, default=repo / "flashnext_vllm/jobs/fnx_acc_k340/harness/targets_holdout28.json")
    a = ap.parse_args()
    folder = a.out / "fast_judge"
    summary = json.loads((folder / "summary.json").read_text())
    direct = folder / "direct/v_A"
    records = [json.loads(l) for l in (direct / "records.jsonl").read_text().splitlines() if l.strip()]
    sp = direct / "submission.json"
    result = score(records, json.loads(sp.read_text()) if sp.exists() else None,
                   json.loads(a.solutions.read_text()), json.loads(a.targets.read_text()))
    result.update(job=a.job, complete=summary["complete"], runtime=summary)
    if not summary["complete"]:
        raise SystemExit("Partial audit: inspect summary.json; do not report its scores as a completed arm")
    if result["outputs_seen"] != 47 or result["submission_2att"] is None:
        raise SystemExit("Audit is missing outputs or submission.json")
    arm = "base" if summary["config"]["step"] is None else f'step{summary["config"]["step"]}'
    when = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M")
    row = markdown(result, arm, a.job, when)
    (a.out / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    (a.out / "score.md").write_text(HEADER + "\n|" + "---|" * 14 + "\n" + row + "\n")
    print(row)


if __name__ == "__main__":
    main()
