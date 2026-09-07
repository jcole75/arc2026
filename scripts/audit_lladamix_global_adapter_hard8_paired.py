#!/usr/bin/env python3
"""Independently audit the terminal LLaDA step0-versus-step50 paired hard8 gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(root: Path) -> None:
    for raw in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, relative = raw.split("  ", 1)
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"manifest mismatch: {relative}")


def score(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[list[list[int]]]],
    task_ids: list[str],
) -> dict[str, Any]:
    rows = []
    for task_id in task_ids:
        predictions = submission[task_id]
        answers = solutions[task_id]
        if len(predictions) != len(answers):
            raise ValueError(f"query-count mismatch: {task_id}")
        top1 = []
        top2 = []
        for prediction, answer in zip(predictions, answers, strict=True):
            first = prediction.get("attempt_1") == answer
            second = first or prediction.get("attempt_2") == answer
            top1.append(first)
            top2.append(second)
        rows.append(
            {
                "task_id": task_id,
                "query_count": len(answers),
                "query_hits_top1": sum(top1),
                "query_hits_top2": sum(top2),
                "official_top1_points": sum(top1) / len(top1),
                "official_top2_points": sum(top2) / len(top2),
                "exact_top1": all(top1),
                "exact_top2": all(top2),
            }
        )
    return {
        "task_count": len(rows),
        "query_count": sum(row["query_count"] for row in rows),
        "query_hits_top1": sum(row["query_hits_top1"] for row in rows),
        "query_hits_top2": sum(row["query_hits_top2"] for row in rows),
        "official_top1_points": sum(row["official_top1_points"] for row in rows),
        "official_top2_points": sum(row["official_top2_points"] for row in rows),
        "exact_top1_tasks": sum(row["exact_top1"] for row in rows),
        "exact_top2_tasks": sum(row["exact_top2"] for row in rows),
        "tasks": rows,
    }


def query_hits(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[list[list[int]]]],
    task_ids: list[str],
) -> dict[str, bool]:
    return {
        f"{task_id}_{index}": answer
        in (prediction.get("attempt_1"), prediction.get("attempt_2"))
        for task_id in task_ids
        for index, (prediction, answer) in enumerate(
            zip(submission[task_id], solutions[task_id], strict=True)
        )
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not (args.root / "COMPLETE").is_file() or not (args.root / "SHA256SUMS").is_file():
        raise ValueError("source run is not terminal and sealed")
    verify_manifest(args.root)
    plan = load(args.root / "plan.json")
    task_ids = list(plan["panel"]["task_ids"])
    solutions = load(args.solutions)
    submissions = {
        arm: {
            checkpoint: load(args.root / arm / f"submission_step_{checkpoint}.json")
            for checkpoint in (0, 1)
        }
        for arm in ("step0", "step50")
    }
    scores = {
        arm: {
            str(checkpoint): score(submissions[arm][checkpoint], solutions, task_ids)
            for checkpoint in (0, 1)
        }
        for arm in submissions
    }
    comparisons = {}
    baseline = query_hits(submissions["step0"][0], solutions, task_ids)
    for checkpoint in (0, 1):
        treatment = query_hits(submissions["step50"][checkpoint], solutions, task_ids)
        comparisons[str(checkpoint)] = {
            "delta_official_top2_points": (
                scores["step50"][str(checkpoint)]["official_top2_points"]
                - scores["step0"]["0"]["official_top2_points"]
            ),
            "gained_query_keys": sorted(
                key for key in baseline if treatment[key] and not baseline[key]
            ),
            "lost_query_keys": sorted(
                key for key in baseline if baseline[key] and not treatment[key]
            ),
        }
    run_metadata = {
        arm: load(args.root / arm / "run.json") for arm in ("step0", "step50")
    }
    primary = comparisons["0"]
    checks = {
        "positive_checkpoint0_official_top2_delta": primary[
            "delta_official_top2_points"
        ]
        > 0,
        "zero_lost_checkpoint0_queries": not primary["lost_query_keys"],
        "runner_did_not_accept_solutions": all(
            not load(args.root / arm / "protocol.json")[
                "solution_file_argument_supported"
            ]
            for arm in ("step0", "step50")
        ),
        "generation_used_no_test_outputs": all(
            not load(args.root / arm / "protocol.json")["test_outputs_used_for_generation"]
            for arm in ("step0", "step50")
        ),
        "training_used_no_test_outputs": all(
            not load(args.root / arm / "protocol.json")["test_outputs_used_for_training"]
            for arm in ("step0", "step50")
        ),
    }
    report = {
        "format_version": 1,
        "protocol": "independent-lladamix-global-adapter-hard8-paired-audit-v1",
        "source_root": str(args.root),
        "source_manifest_sha256": sha256(args.root / "SHA256SUMS"),
        "solutions_sha256": sha256(args.solutions),
        "scores": scores,
        "comparisons_against_step0_checkpoint0": comparisons,
        "run_metadata": run_metadata,
        "promotion_checks": checks,
        "promotion_approved": all(checks.values()),
        "checkpoint1_is_exploratory": True,
    }
    args.output.mkdir(parents=True)
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    provenance = args.output / "provenance"
    provenance.mkdir()
    shutil.copy2(Path(__file__).resolve(), provenance / Path(__file__).name)
    files = sorted(path for path in args.output.rglob("*") if path.is_file())
    (args.output / "SHA256SUMS").write_text(
        "\n".join(
            f"{sha256(path)}  {path.relative_to(args.output)}" for path in files
        )
        + "\n",
        encoding="utf-8",
    )
    (args.output / "AUDIT_COMPLETE").write_text(
        sha256(args.output / "SHA256SUMS") + "  SHA256SUMS\n", encoding="utf-8"
    )
    print(json.dumps({"scores": scores, "promotion": checks}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
