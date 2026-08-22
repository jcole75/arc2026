#!/usr/bin/env python3
"""Fail-closed terminal audit for the independent static-Holder replication."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"missing replication artifact: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def audit_terminal(
    run: Path,
    original_run: Path,
    source: Path,
    *,
    source_sha256: str,
) -> dict[str, Any]:
    if not (run / "HOLDER_STATIC_REPLICATION_TERMINAL").is_file():
        raise ValueError("replication terminal marker is absent")
    if (run / "BLOCKED").exists():
        raise ValueError("replication has a BLOCKED marker")
    if _sha256(source) != source_sha256:
        raise ValueError("replication source SHA-256 mismatch")

    preflight = _load(run / "preflight.json")
    assert preflight["status"] == "pass"
    assert preflight["purpose"] == "independent_training_seed_replication"
    assert preflight["original_training_seed"] == 820081
    assert preflight["replication_training_seed"] == 820181
    assert preflight["evaluation_seed"] == 20260808
    assert preflight["tasks"] == 220 and preflight["queries"] == 272
    assert preflight["optimizer_updates"] == 200

    checkpoint = run / "arm/step_50"
    if not checkpoint.is_file():
        raise ValueError("replication checkpoint is absent")
    activity = _load(run / "arm/activity_audit.json")
    assert activity["status"] == "pass" and activity["objective"] == "holder"
    assert Path(activity["checkpoint"]) == checkpoint
    assert Path(activity["source_checkpoint"]) == source
    assert activity["checkpoint_step"] == 50
    assert activity["optimizer_updates"] == 200
    assert activity["changed_non_frozen_tensor_count"] > 0

    lineage = _load(run / "ttt_eval_lineage_audit.json")
    assert lineage["status"] == "pass"
    assert lineage["task_groups"] == {
        "arc15_hard100": {"tasks": 100, "support_pairs": 400, "query_outputs": 100},
        "arc2_full120": {"tasks": 120, "support_pairs": 358, "query_outputs": 172},
    }

    expected = {
        ("original_seed820081", 32): (
            original_run / "evals/static_p2/airv32/step_50/metrics.json",
            original_run / "arms/static_p2/step_50",
        ),
        ("original_seed820081", 128): (
            original_run / "evals/static_p2/airv128/step_50/metrics.json",
            original_run / "arms/static_p2/step_50",
        ),
        ("replication_seed820181", 32): (
            run / "eval_airv32/step_50/metrics.json",
            checkpoint,
        ),
        ("replication_seed820181", 128): (
            run / "eval_airv128/step_50/metrics.json",
            checkpoint,
        ),
    }
    query_keys: dict[tuple[str, int], set[tuple[str, int, str]]] = {}
    for key, (metrics_path, expected_checkpoint) in expected.items():
        if not expected_checkpoint.is_file():
            raise ValueError(f"expected checkpoint is absent: {expected_checkpoint}")
        payload = _load(metrics_path)
        assert payload["step"] == 50 and Path(payload["checkpoint"]) == expected_checkpoint
        metrics = payload["metrics"]
        views = key[1]
        for group in ("ARC", "ARC/arc15_hard100", "ARC/arc2_full120"):
            for cutoff in (1, 2, 5, 10, views):
                assert math.isfinite(float(metrics[f"{group}/pass@{cutoff}"]))
        diagnostics_path = metrics_path.parent / "evaluators/ARC/candidate_diagnostics.json"
        diagnostics = _load(diagnostics_path)
        queries = diagnostics["queries"]
        assert len(queries) == 272
        assert Counter(row["task_group"] for row in queries) == {
            "arc15_hard100": 100,
            "arc2_full120": 172,
        }
        assert len({row["task_name"] for row in queries}) == 220
        query_keys[key] = {
            (str(row["task_name"]), int(row["query_index"]), str(row["task_group"]))
            for row in queries
        }
    first_keys = next(iter(query_keys.values()))
    assert all(keys == first_keys for keys in query_keys.values())

    summary = _load(run / "summary.json")
    assert summary["status"] == "complete"
    assert summary["protocol"] == "independent HolderPO p=+2 training-seed replication"
    assert summary["selection_is_label_informed"] is False
    assert summary["original_training_seed"] == 820081
    assert summary["replication_training_seed"] == 820181
    assert summary["evaluation_seed"] == 20260808
    rows = {(row["name"], int(row["airv"])): row for row in summary["rows"]}
    assert rows.keys() == expected.keys()
    for key, (metrics_path, _checkpoint) in expected.items():
        assert Path(rows[key]["metrics_path"]) == metrics_path
    assert {int(row["airv"]) for row in summary["replication_minus_original"]} == {32, 128}

    paired_hashes = {}
    for views in (32, 128):
        paired_path = run / f"analysis/original_vs_replication_airv{views}.json"
        paired = _load(paired_path)
        assert paired["format_version"] == 2
        assert set(paired["shared_pass_Ks"]) == {1, 2, 5, 10, views}
        inference = paired["paired_task_inference"]
        assert inference["seed"] == 820181 + views
        assert inference["by_pass_k"]["2"]["all"]["bootstrap_samples"] == 100000
        paired_hashes[str(views)] = _sha256(paired_path)

    return {
        "schema_version": 1,
        "status": "pass",
        "protocol": "static Holder terminal provenance and coverage audit",
        "source": str(source),
        "source_sha256": source_sha256,
        "checkpoint": str(checkpoint),
        "tasks": 220,
        "queries": 272,
        "budgets": [32, 128],
        "summary_sha256": _sha256(run / "summary.json"),
        "paired_report_sha256": paired_hashes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--original-run", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_terminal(
        args.run,
        args.original_run,
        args.source,
        source_sha256=args.source_sha256,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
