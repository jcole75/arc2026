#!/usr/bin/env python3
"""Summarize a label-safe leave-one-out support checkpoint trajectory.

This is a zero-update prerequisite for PIPO-style retrospective update
verification.  It consumes only candidate diagnostics generated from official
support outputs and reports original-task-macro accuracy plus deterministic
split-half direction stability.  It does not inspect ARC query labels and does
not authorize closed-loop policy updates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


LOO_SUFFIX = re.compile(r"::support_loo_(\d+)$")


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _original_task(name: str) -> tuple[str, int]:
    match = LOO_SUFFIX.search(name)
    if match is None:
        raise ValueError(f"candidate task lacks support-LOO suffix: {name}")
    return name[: match.start()], int(match.group(1))


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return sum(values) / len(values)


def _split(task_name: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{task_name}".encode("utf-8")).digest()
    return "a" if digest[0] < 128 else "b"


def summarize_arm(
    *,
    name: str,
    trajectory_step: int,
    metrics_path: Path,
    candidates_path: Path,
    split_seed: int,
    expected_pseudoqueries: int,
    expected_source_tasks: int,
) -> dict[str, Any]:
    metrics_payload = _read(metrics_path)
    candidate_payload = _read(candidates_path)
    queries = candidate_payload.get("queries")
    if not isinstance(queries, list) or len(queries) != expected_pseudoqueries:
        raise ValueError(
            f"{name} has {len(queries) if isinstance(queries, list) else None} "
            f"pseudoqueries; expected {expected_pseudoqueries}"
        )
    by_task: dict[str, list[float]] = {}
    seen_pairs: set[tuple[str, int]] = set()
    for query in queries:
        task, held_index = _original_task(str(query["task_name"]))
        key = (task, held_index)
        if key in seen_pairs:
            raise ValueError(f"duplicate support pseudoquery: {key}")
        seen_pairs.add(key)
        rank = query.get("correct_rank")
        exact = float(rank is not None and int(rank) == 1)
        by_task.setdefault(task, []).append(exact)
    if len(by_task) != expected_source_tasks:
        raise ValueError(
            f"{name} has {len(by_task)} source tasks; expected {expected_source_tasks}"
        )
    task_scores = {task: _mean(values) for task, values in by_task.items()}
    split_scores = {
        label: _mean(
            [score for task, score in task_scores.items() if _split(task, split_seed) == label]
        )
        for label in ("a", "b")
    }
    metrics = metrics_payload["metrics"]
    dense = metrics["all"]
    return {
        "name": name,
        "trajectory_step": int(trajectory_step),
        "pseudoquery_count": len(queries),
        "source_task_count": len(by_task),
        "task_macro_exact": _mean(list(task_scores.values())),
        "pseudoquery_exact": _mean(
            [value for values in by_task.values() for value in values]
        ),
        "split_a_task_macro_exact": split_scores["a"],
        "split_b_task_macro_exact": split_scores["b"],
        "cell_accuracy": float(dense["accuracy"]),
        "shape_accuracy": float(dense["shape_accuracy"]),
        "metrics_path": str(metrics_path),
        "metrics_sha256": _sha256(metrics_path),
        "candidates_path": str(candidates_path),
        "candidates_sha256": _sha256(candidates_path),
    }


def _sign(value: float, *, tolerance: float = 1e-12) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def analyze(protocol_path: Path, manifest_path: Path) -> dict[str, Any]:
    protocol = _read(protocol_path)
    manifest = _read(manifest_path)
    if manifest.get("contains_query_labels") is not False:
        raise ValueError("PIPO support audit requires contains_query_labels=false")
    if manifest.get("held_pair_excluded_from_context") is not True:
        raise ValueError("held support pair was not excluded from context")
    if manifest.get("additional_ttt_permitted") is not False:
        raise ValueError("support audit dataset must forbid additional TTT")
    pseudoqueries = int(manifest["pseudo_task_count"])
    source_tasks = int(manifest["source_task_count"])
    split_seed = int(protocol["split_seed"])
    arms = [
        summarize_arm(
            name=str(arm["name"]),
            trajectory_step=int(arm["trajectory_step"]),
            metrics_path=Path(arm["metrics_path"]),
            candidates_path=Path(arm["candidates_path"]),
            split_seed=split_seed,
            expected_pseudoqueries=pseudoqueries,
            expected_source_tasks=source_tasks,
        )
        for arm in protocol["arms"]
    ]
    arms.sort(key=lambda row: row["trajectory_step"])
    if len({row["trajectory_step"] for row in arms}) != len(arms):
        raise ValueError("trajectory steps must be unique")
    transitions = []
    for index, current in enumerate(arms):
        if index == 0:
            continue
        previous = arms[index - 1]
        history = arms[max(0, index - 4) : index]
        delta = current["task_macro_exact"] - previous["task_macro_exact"]
        delta_a = (
            current["split_a_task_macro_exact"]
            - previous["split_a_task_macro_exact"]
        )
        delta_b = (
            current["split_b_task_macro_exact"]
            - previous["split_b_task_macro_exact"]
        )
        baseline = _mean([row["task_macro_exact"] for row in history])
        transitions.append(
            {
                "from_step": previous["trajectory_step"],
                "to_step": current["trajectory_step"],
                "adjacent_task_macro_delta": delta,
                "rolling_window_task_macro_delta": current["task_macro_exact"] - baseline,
                "split_a_delta": delta_a,
                "split_b_delta": delta_b,
                "split_direction_agreement": (
                    _sign(delta_a) == _sign(delta_b) and _sign(delta_a) != 0
                ),
                "split_nonopposing": _sign(delta_a) * _sign(delta_b) >= 0,
            }
        )
    informative = [
        row
        for row in transitions
        if _sign(row["split_a_delta"]) != 0 and _sign(row["split_b_delta"]) != 0
    ]
    agreement = (
        _mean([float(row["split_direction_agreement"]) for row in informative])
        if informative
        else None
    )
    for row in arms:
        for key in (
            "task_macro_exact",
            "pseudoquery_exact",
            "split_a_task_macro_exact",
            "split_b_task_macro_exact",
            "cell_accuracy",
            "shape_accuracy",
        ):
            if not math.isfinite(float(row[key])):
                raise ValueError(f"nonfinite {key} in {row['name']}")
    return {
        "schema_version": 1,
        "status": "complete",
        "purpose": "zero-update PIPO support-trajectory prerequisite",
        "contains_query_labels": False,
        "closed_loop_training_authorized": False,
        "authorization_note": (
            "descriptive support stability only; a prospective policy and gate "
            "must be fixed before closed-loop training"
        ),
        "protocol_path": str(protocol_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "split_seed": split_seed,
        "arms": arms,
        "transitions": transitions,
        "informative_split_transition_count": len(informative),
        "split_direction_agreement_fraction": agreement,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.protocol, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
