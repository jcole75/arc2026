#!/usr/bin/env python3
"""Host-side scorer for a frozen NVARC plus adaptive LLaDA residual run."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def score(submission: dict[str, Any], solutions: dict[str, Any]) -> dict[str, Any]:
    top1_points = 0.0
    top2_points = 0.0
    hits1 = 0
    hits2 = 0
    exact1: list[str] = []
    exact2: list[str] = []
    tasks = []
    for task_id, gold_rows in solutions.items():
        predicted = submission[task_id]
        if len(predicted) != len(gold_rows):
            raise ValueError(f"query count mismatch: {task_id}")
        row_hits1 = []
        row_hits2 = []
        for row, gold in zip(predicted, gold_rows, strict=True):
            hit1 = row["attempt_1"] == gold
            hit2 = hit1 or row["attempt_2"] == gold
            row_hits1.append(hit1)
            row_hits2.append(hit2)
        points1 = sum(row_hits1) / len(row_hits1)
        points2 = sum(row_hits2) / len(row_hits2)
        top1_points += points1
        top2_points += points2
        hits1 += sum(row_hits1)
        hits2 += sum(row_hits2)
        if all(row_hits1):
            exact1.append(task_id)
        if all(row_hits2):
            exact2.append(task_id)
        tasks.append(
            {
                "task_id": task_id,
                "query_count": len(gold_rows),
                "query_hits_top1": sum(row_hits1),
                "query_hits_top2": sum(row_hits2),
                "official_top1_points": points1,
                "official_top2_points": points2,
            }
        )
    return {
        "official_top1_points": top1_points,
        "official_top2_points": top2_points,
        "exact_top1_task_ids": exact1,
        "exact_top2_task_ids": exact2,
        "query_hits_top1": hits1,
        "query_hits_top2": hits2,
        "query_count": sum(len(rows) for rows in solutions.values()),
        "tasks": tasks,
    }


def query_hits(submission: dict[str, Any], solutions: dict[str, Any]) -> set[str]:
    result = set()
    for task_id, gold_rows in solutions.items():
        for index, gold in enumerate(gold_rows):
            row = submission[task_id][index]
            if row["attempt_1"] == gold or row["attempt_2"] == gold:
                result.add(f"{task_id}_{index}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plan = load(args.plan)
    if sha256(Path(__file__).resolve()) != plan["runtime"]["scorer_sha256"]:
        raise SystemExit("scorer hash drift")
    run = load(args.run_root / "run.json")
    protocol = load(args.run_root / "protocol.json")
    if not (args.run_root / "COMPLETE").is_file() or run.get("status") != "complete":
        raise SystemExit("generation is not complete")
    if protocol.get("plan_sha256") != sha256(args.plan):
        raise SystemExit("generation plan mismatch")
    if (
        run.get("query_labels_used_for_training") is not False
        or run.get("test_outputs_used_for_generation") is not False
    ):
        raise SystemExit("label-safety receipt failed")
    if sha256(args.solutions) != plan["panel"]["solutions_sha256"]:
        raise SystemExit("solutions identity drift")

    baseline_path = Path(plan["nvarc"]["submission_path"])
    eligibility_path = Path(plan["nvarc"]["eligible_slots_path"])
    if sha256(baseline_path) != plan["nvarc"]["submission_sha256"]:
        raise SystemExit("NVARC submission identity drift")
    if sha256(eligibility_path) != plan["nvarc"]["eligible_slots_sha256"]:
        raise SystemExit("NVARC eligibility identity drift")
    baseline = load(baseline_path)
    merged = copy.deepcopy(baseline)
    eligible = load(eligibility_path)
    candidates = load(args.run_root / "final_predictions.json")
    residual_slots = plan["panel"]["residual_slots"]
    for task_id, indices in residual_slots.items():
        for index in indices:
            key = f"{task_id}_{index}"
            flags = eligible[task_id][index]
            if flags != {"attempt_1": True, "attempt_2": True}:
                raise SystemExit(f"residual slot is not canonically empty: {key}")
            if key not in candidates:
                raise SystemExit(f"missing adaptive candidate: {key}")
            merged[task_id][index] = copy.deepcopy(candidates[key])

    solutions = load(args.solutions)
    baseline_score = score(baseline, solutions)
    merged_score = score(merged, solutions)
    baseline_hits = query_hits(baseline, solutions)
    merged_hits = query_hits(merged, solutions)
    gained = sorted(merged_hits - baseline_hits)
    lost = sorted(baseline_hits - merged_hits)
    delta = merged_score["official_top2_points"] - baseline_score["official_top2_points"]
    exact_gain = len(merged_score["exact_top2_task_ids"]) - len(baseline_score["exact_top2_task_ids"])
    deployable = float(run["wall_seconds"]) <= float(plan["promotion"]["maximum_local_wall_seconds"])
    advance = (
        not lost and deployable and (delta >= float(plan["promotion"]["minimum_official_gain"]) or exact_gain >= 1)
    )
    decision = "ADVANCE_TO_FRESH_REPLICATION" if advance else "REJECT_STEP0_ADAPTIVE_AIRV_RESIDUAL"
    report = {
        "status": "AUDITED",
        "panel_role": plan["panel"]["role"],
        "unbiased_holdout_estimate": False,
        "label_safe": True,
        "baseline": baseline_score,
        "merged": merged_score,
        "delta_official_top2_points": delta,
        "delta_exact_top2_tasks": exact_gain,
        "gained_query_keys": gained,
        "lost_query_keys": lost,
        "runtime": run,
        "deployable_runtime": deployable,
        "decision": decision,
        "promotion_approved": False,
        "fresh_replication_required": advance,
        "hashes": {
            "plan_sha256": sha256(args.plan),
            "run_json_sha256": sha256(args.run_root / "run.json"),
            "final_predictions_sha256": sha256(args.run_root / "final_predictions.json"),
            "nvarc_submission_sha256": sha256(baseline_path),
            "eligible_slots_sha256": sha256(eligibility_path),
            "solutions_sha256": sha256(args.solutions),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output_dir / "merged_submission.json", merged)
    atomic_json(args.output_dir / "AUDIT.json", report)
    files = sorted(
        path
        for path in args.output_dir.rglob("*")
        if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}
    )
    (args.output_dir / "SHA256SUMS").write_text(
        "\n".join(f"{sha256(path)}  {path.relative_to(args.output_dir)}" for path in files) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "AUDIT_COMPLETE").write_text(sha256(args.output_dir / "AUDIT.json") + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision, "delta": delta, "gained": gained, "lost": lost}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
