#!/usr/bin/env python3
"""Independently reverify, compare, and seal a successive-reveal screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from run_arc2_direct_code_screen_v1 import verify_candidate


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def score(rows: list[dict[str, Any]], task_ids: list[str], samples: int) -> dict[str, Any]:
    solve_at_k: dict[str, Any] = {}
    for k in range(1, samples + 1):
        points = 0.0
        exact_tasks = 0
        query_hits = 0
        query_count = 0
        demo_fit_tasks = 0
        for task_id in task_ids:
            chosen = sorted(
                (row for row in rows if row["task_id"] == task_id),
                key=lambda row: int(row["sample_index"]),
            )[:k]
            verifications = [row["independent_verification"] for row in chosen]
            count = len(verifications[0]["test_query_exact"])
            hits = [
                any(bool(result["test_query_exact"][index]) for result in verifications)
                for index in range(count)
            ]
            task_hits = sum(hits)
            points += task_hits / count
            exact_tasks += int(task_hits == count)
            query_hits += task_hits
            query_count += count
            demo_fit_tasks += int(any(bool(result["demo_exact"]) for result in verifications))
        solve_at_k[str(k)] = {
            "official_task_macro_points": points,
            "exact_tasks": exact_tasks,
            "query_hits": query_hits,
            "query_count": query_count,
            "demo_fit_tasks": demo_fit_tasks,
        }
    return {"solve_at_k": solve_at_k}


def main() -> int:  # noqa: PLR0912
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--verifier-python", type=Path, required=True)
    parser.add_argument("--executor-runtime-manifest", type=Path, required=True)
    parser.add_argument("--expected-runtime-manifest-sha256", required=True)
    parser.add_argument("--expected-verifier-sha256", required=True)
    parser.add_argument("--expected-sandbox-sha256", required=True)
    parser.add_argument("--candidate-timeout", type=float, default=2)
    parser.add_argument("--candidate-memory-mb", type=int, default=2048)
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "COMPLETE").is_file() or not (root / "GENERATION_COMPLETE").is_file():
        raise FileNotFoundError("screen is not terminal")
    if (root / "AUDIT_COMPLETE").exists():
        raise FileExistsError(root / "AUDIT_COMPLETE")
    plan = load(root / "plan.json")
    summary = load(root / "summary.json")
    if plan.get("solution_path_not_opened") is not True:
        raise RuntimeError("generation plan does not bind label-safe access")
    generation = load(root / "GENERATION_COMPLETE")
    if generation.get("solutions_opened_during_generation") is not False:
        raise RuntimeError("generation receipt is not label safe")
    if (root / "GENERATION_COMPLETE").stat().st_mtime > (root / "scored_attempts.jsonl").stat().st_mtime:
        raise RuntimeError("scored attempts predate generation completion")

    task_ids = list(plan["task_ids"])
    samples = int(plan["samples_per_task"])
    expected_rows = len(task_ids) * samples * 2
    generation_rows = [json.loads(line) for line in (root / "generation_attempts.jsonl").read_text().splitlines()]
    rows = [json.loads(line) for line in (root / "scored_attempts.jsonl").read_text().splitlines()]
    if len(generation_rows) != expected_rows or len(rows) != expected_rows:
        raise RuntimeError("attempt coverage mismatch")
    expected_keys = {
        (arm, task_id, sample)
        for arm in ("full", "successive")
        for task_id in task_ids
        for sample in range(samples)
    }
    observed = {(row["arm"], row["task_id"], int(row["sample_index"])) for row in rows}
    if observed != expected_keys:
        raise RuntimeError("arm/task/sample key mismatch")

    challenges = load(args.challenges)
    solutions = load(args.solutions)
    verifier_args = [
        "--executor-runtime-manifest",
        str(args.executor_runtime_manifest),
        "--expected-runtime-manifest-sha256",
        args.expected_runtime_manifest_sha256,
        "--expected-verifier-sha256",
        args.expected_verifier_sha256,
        "--expected-sandbox-sha256",
        args.expected_sandbox_sha256,
        "--timeout",
        str(args.candidate_timeout),
        "--memory-mb",
        str(args.candidate_memory_mb),
    ]
    independently_verified: list[dict[str, Any]] = []
    for row in rows:
        task_id = row["task_id"]
        challenge = challenges[task_id]
        test = [
            {"input": visible["input"], "output": target}
            for visible, target in zip(challenge["test"], solutions[task_id], strict=True)
        ]
        verification = verify_candidate(
            args.verifier_python,
            args.verifier,
            verifier_args,
            row["final_code"],
            challenge["train"],
            test,
        )
        if verification != row["test_verification"]:
            # Wall time is expected to differ between two executions.
            left = {key: value for key, value in verification.items() if key != "wall_seconds"}
            right = {
                key: value
                for key, value in row["test_verification"].items()
                if key != "wall_seconds"
            }
            if left != right:
                raise RuntimeError(f"independent verifier mismatch: {row['arm']} {task_id}")
        independently_verified.append({**row, "independent_verification": verification})

    arms = {
        arm: score(
            [row for row in independently_verified if row["arm"] == arm],
            task_ids,
            samples,
        )
        for arm in ("full", "successive")
    }
    full = arms["full"]["solve_at_k"][str(samples)]
    successive = arms["successive"]["solve_at_k"][str(samples)]
    summary_projection = {
        arm: summary["arms"][arm]["solve_at_k"] for arm in ("full", "successive")
    }
    if summary_projection != {arm: arms[arm]["solve_at_k"] for arm in arms}:
        raise RuntimeError("summary score mismatch")
    promote = bool(
        successive["official_task_macro_points"] > full["official_task_macro_points"]
        or (
            successive["official_task_macro_points"] == full["official_task_macro_points"]
            and summary["arms"]["successive"]["output_tokens"]
            < summary["arms"]["full"]["output_tokens"]
        )
    )
    audit = {
        "schema_version": "arc2-successive-reveal-audit-v1",
        "status": "AUDITED",
        "panel_role": "development-only mechanism gate",
        "task_ids": task_ids,
        "samples_per_task": samples,
        "generation_used_test_labels": False,
        "training_verification_used_test_labels": False,
        "offline_scoring_used_test_labels": True,
        "independent_scores": arms,
        "efficiency": {
            arm: {
                key: summary["arms"][arm][key]
                for key in (
                    "requests",
                    "output_tokens",
                    "request_seconds_sum",
                    "mean_rounds",
                    "early_stopped_attempts",
                    "probe_predictions",
                    "probe_exact",
                )
            }
            for arm in ("full", "successive")
        },
        "promotion_gate": {
            "approved": promote,
            "rule": "higher official points at K, or equal points with fewer output tokens",
        },
        "sources": {
            "runner_sha256": sha256(Path(__file__).with_name("run_arc2_successive_reveal_screen_v1.py")),
            "audit_sha256": sha256(Path(__file__)),
            "challenges_sha256": sha256(args.challenges),
            "solutions_sha256": sha256(args.solutions),
            "runtime_manifest_sha256": sha256(args.executor_runtime_manifest),
            "verifier_sha256": args.expected_verifier_sha256,
            "sandbox_sha256": args.expected_sandbox_sha256,
        },
    }
    atomic_json(root / "AUDIT.json", audit)
    files = sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}
    )
    (root / "SHA256SUMS").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in files)
    )
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=root, check=True)
    atomic_json(
        root / "AUDIT_COMPLETE",
        {"status": "AUDITED", "sha256sums_sha256": sha256(root / "SHA256SUMS")},
    )
    for path in root.iterdir():
        if path.is_file():
            path.chmod(0o444)
    print(json.dumps(audit["promotion_gate"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
