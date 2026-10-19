#!/usr/bin/env python3
"""Simulate NVARC-primary + DRM-secondary merges on holdout30 with limited DRM coverage.

Label-blind task priority (as the Kaggle ensemble would compute it from NVARC receipts):
  1) tasks with an empty NVARC attempt_1, 2) empty attempt_2, 3) lowest-KGMon admitted
  queries (ascending score), 4) all remaining tasks in panel order.
DRM predictions exist only for the first `coverage` fraction of tasks in that order.

Policies:
  fill      - DRM fills only empty NVARC slots (the 30.14 "safe" ensemble).
  one_each  - keep NVARC attempt_1 (DRM's if empty); attempt_2 = DRM top-1 if it differs
              from attempt_1, else DRM top-2, else NVARC attempt_2.
Scores are reported per output and per task (each task worth 1, split over its outputs).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOL = ROOT / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
PH = [[0]]


def load(p):
    return json.loads(Path(p).read_text())


def priority(nvarc_dir, task_ids):
    slots = load(Path(nvarc_dir) / "nvarc_slot_report.json")["slots"]
    adm = load(Path(nvarc_dir) / "nvarc_kgmon_admission.json")
    order = []
    for kind in ("attempt_1", "attempt_2"):
        for t in task_ids:
            if t not in order and any(kind in row.get("empty", []) for row in slots.get(t, [])):
                order.append(t)
    for row in adm.get("selected_order", []):
        if row["task_id"] not in order:
            order.append(row["task_id"])
    order += [t for t in task_ids if t not in order]
    return order


def score(sub, sols):
    outs = macro = 0.0
    for t, rows in sols.items():
        hits = [sol in (sub[t][j]["attempt_1"], sub[t][j]["attempt_2"]) for j, sol in enumerate(rows)]
        outs += sum(hits)
        macro += sum(hits) / len(rows)
    return int(outs), round(macro, 2)


def merge(nv, drm, covered, policy):
    out = {}
    for t, rows in nv.items():
        new = []
        for j, a in enumerate(rows):
            a1, a2 = a.get("attempt_1") or PH, a.get("attempt_2") or PH
            if t in covered and t in drm and j < len(drm[t]):
                d1, d2 = drm[t][j].get("attempt_1") or PH, drm[t][j].get("attempt_2") or PH
                if policy == "fill":
                    if a1 == PH:
                        a1, a2 = d1, (a2 if a2 != PH else d2)
                    elif a2 == PH:
                        a2 = d1 if d1 != a1 else d2
                elif policy == "one_each":
                    if a1 == PH:
                        a1 = d1
                    if d1 != PH and d1 != a1:
                        a2 = d1
                    elif d2 != PH and d2 != a1:
                        a2 = d2
            new.append({"attempt_1": a1, "attempt_2": a2})
        out[t] = new
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvarc-dir", required=True, help="dir with submission.json + slot/admission receipts")
    ap.add_argument("--drm", default=str(ROOT / "work/ensemble_selection_20260928/saved_sources/drm1280_predictions_top2.json"))
    args = ap.parse_args()
    sols = load(SOL)
    nv = load(Path(args.nvarc_dir) / "submission.json")
    drm = load(args.drm)
    tasks = sorted(sols)
    order = priority(args.nvarc_dir, tasks)
    print("NVARC alone:", score(nv, sols), "| DRM alone:", score(drm, sols))
    for frac in (0.0, 0.3, 0.5, 0.7, 1.0):
        covered = set(order[: round(frac * len(order))])
        res = {p: score(merge(nv, drm, covered, p), sols) for p in ("fill", "one_each")}
        print(f"DRM coverage {frac:>4.0%} ({len(covered):2d} tasks): fill {res['fill']}  one_each {res['one_each']}")


if __name__ == "__main__":
    main()
