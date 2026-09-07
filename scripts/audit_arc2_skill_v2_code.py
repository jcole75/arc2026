#!/usr/bin/env python3
"""Fail-closed static/provenance checks for the ARC-2 skill-v2 A/B.

This audit intentionally reads only challenge inputs and recorded executable
sources.  It never opens the solution-label file.  It is conservative: a
suspicious test-grid literal, test-index branch, missing executable source, or
panel-provenance mismatch makes ``clean`` false, so the affected arm cannot be
used as valid A/B evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any


_TEST_SPECIFIC_IDENTIFIER = re.compile(
    r"\b(?:test[_ -]?(?:input|inputs|index|grid|output|outputs)|"
    r"input[_ -]?index|task[_ -]?id)\b",
    re.IGNORECASE,
)
_TEST_INDEX_BRANCH = re.compile(
    r"\b(?:if|elif|match|case)\b[^\n]{0,180}\b(?:test[_ -]?index|"
    r"input[_ -]?index|task[_ -]?id|test[_ -]?input|test[_ -]?inputs)\b"
    r"[^\n]{0,180}(?:==|!=|\bin\b|\bnot in\b|<=|>=|<|>)",
    re.IGNORECASE,
)
_REVERSED_INDEX_BRANCH = re.compile(
    r"\b(?:test[_ -]?index|input[_ -]?index|task[_ -]?id)\b[^\n]{0,180}"
    r"(?:==|!=|\bin\b|\bnot in\b|<=|>=|<|>)",
    re.IGNORECASE,
)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _challenge_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _grid_encodings(grid: Any) -> list[tuple[str, str]]:
    if not isinstance(grid, list) or not grid or not all(isinstance(row, list) for row in grid):
        return []
    encodings: dict[str, str] = {}
    encodings["json_compact"] = json.dumps(grid, separators=(",", ":"), ensure_ascii=True)
    encodings["repr"] = repr(grid)
    encodings["rows_digits"] = "\n".join("".join(str(cell) for cell in row) for row in grid)
    encodings["rows_json_compact"] = "\n".join(
        json.dumps(row, separators=(",", ":"), ensure_ascii=True) for row in grid
    )
    return [(kind, value) for kind, value in encodings.items() if len(value) >= 12]


def _source_violations(task_id: str, test_inputs: list[Any], source_name: str, source: str) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    if not isinstance(source, str) or "def transform" not in source:
        return [{"kind": "missing_transform_source", "task_id": task_id, "source": source_name}]

    for match in _TEST_SPECIFIC_IDENTIFIER.finditer(source):
        token = match.group(0)
        violations.append(
            {
                "kind": "test_specific_identifier",
                "task_id": task_id,
                "source": source_name,
                "token": token,
                "offset": match.start(),
            }
        )
    for pattern_name, pattern in (
        ("test_index_branch", _TEST_INDEX_BRANCH),
        ("reversed_test_index_branch", _REVERSED_INDEX_BRANCH),
    ):
        for match in pattern.finditer(source):
            violations.append(
                {
                    "kind": pattern_name,
                    "task_id": task_id,
                    "source": source_name,
                    "snippet_sha256": hashlib.sha256(match.group(0).encode()).hexdigest(),
                }
            )
    for test_index, grid in enumerate(test_inputs):
        for encoding_name, encoded in _grid_encodings(grid):
            if encoded in source:
                violations.append(
                    {
                        "kind": "copied_test_grid_literal",
                        "task_id": task_id,
                        "test_index": test_index,
                        "source": source_name,
                        "encoding": encoding_name,
                        "literal_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
                        "literal_length": len(encoded),
                    }
                )
    return violations


def audit(  # noqa: PLR0912
    records_payload: dict[str, Any],
    challenges: dict[str, Any],
    panel_manifest: dict[str, Any],
    *,
    challenge_path: Path,
    panel_path: Path,
    panel_name: str = "dev",
) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    panel_protocol = panel_manifest.get("protocol")
    if panel_protocol not in {
        "arc2-label-free-paired-panels-v1",
        "arc2-label-free-paired-panels-v2",
        "arc-label-free-fixed-panels-v1",
    }:
        issues.append({"kind": "unsupported_panel_protocol", "value": panel_manifest.get("protocol")})
    source = panel_manifest.get("source") or {}
    actual_challenge_sha = _challenge_sha(challenge_path)
    if source.get("sha256") != actual_challenge_sha:
        issues.append({"kind": "panel_challenge_sha256_mismatch"})
    expected_tasks = [
        str(value) for value in panel_manifest.get(f"{panel_name}_task_ids") or []
    ]
    if len(expected_tasks) != len(set(expected_tasks)) or not expected_tasks:
        issues.append({"kind": "panel_task_ids_invalid"})
    missing_panel_tasks = sorted(set(expected_tasks) - set(challenges))
    if missing_panel_tasks:
        issues.append({"kind": "panel_tasks_missing_from_challenges", "task_ids": missing_panel_tasks})
    declared_task_count = panel_manifest.get("task_count")
    if declared_task_count is not None and int(declared_task_count) != len(expected_tasks):
        issues.append({"kind": "panel_task_count_mismatch"})
    expected_query_count = sum(len((challenges.get(task_id) or {}).get("test") or []) for task_id in expected_tasks)
    declared_query_count = panel_manifest.get("query_count")
    if declared_query_count is not None and int(declared_query_count) != expected_query_count:
        issues.append({"kind": "panel_query_count_mismatch", "expected": expected_query_count})
    label_safe_selection = panel_manifest.get("selection_used_solution_labels") is False
    if panel_protocol == "arc2-label-free-paired-panels-v1":
        contract = str(panel_manifest.get("selection_contract") or "").lower()
        label_safe_selection = "no test output or solution file is read" in contract
    if not label_safe_selection:
        issues.append({"kind": "panel_solution_label_selection_not_false"})

    metadata = records_payload.get("metadata") or {}
    task_panel = metadata.get("task_panel") or {}
    expected_manifest_sha = hashlib.sha256(panel_path.read_bytes()).hexdigest()
    if task_panel.get("manifest_sha256") != expected_manifest_sha:
        issues.append({"kind": "recorded_panel_manifest_sha256_mismatch"})
    if task_panel.get("challenge_sha256") != actual_challenge_sha:
        issues.append({"kind": "recorded_panel_challenge_sha256_mismatch"})
    if [str(value) for value in task_panel.get("task_ids") or []] != expected_tasks:
        issues.append({"kind": "recorded_panel_task_ids_mismatch"})

    records = records_payload.get("records")
    if not isinstance(records, list):
        issues.append({"kind": "records_not_list"})
        records = []
    observed_tasks = sorted({str(row.get("task_id")) for row in records if isinstance(row, dict)})
    if sorted(expected_tasks) != observed_tasks:
        issues.append(
            {
                "kind": "record_task_manifest_mismatch",
                "expected": sorted(expected_tasks),
                "observed": observed_tasks,
            }
        )

    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        if not isinstance(row, dict):
            issues.append({"kind": "record_not_object"})
            continue
        task_id = str(row.get("task_id"))
        by_task.setdefault(task_id, []).append(row)
    checked_sources: list[dict[str, Any]] = []
    for task_id in expected_tasks:
        task = challenges.get(task_id) or {}
        test_inputs = [pair.get("input") for pair in task.get("test") or [] if isinstance(pair, dict)]
        task_rows = by_task.get(task_id, [])
        sources: dict[str, str] = {}
        for row in task_rows:
            for field in ("solver_source_initial", "solver_source_final"):
                value = row.get(field)
                if isinstance(value, str) and value:
                    sources.setdefault(field, value)
        if not sources:
            issues.append({"kind": "missing_solver_source", "task_id": task_id})
        for source_name, source_text in sources.items():
            checked_sources.append(
                {
                    "task_id": task_id,
                    "source": source_name,
                    "sha256": hashlib.sha256(source_text.encode()).hexdigest(),
                }
            )
            issues.extend(_source_violations(task_id, test_inputs, source_name, source_text))

    return {
        "protocol": "arc2-skill-v2-static-code-audit",
        "clean": not issues,
        "task_ids": expected_tasks,
        "task_count": len(expected_tasks),
        "query_count": expected_query_count,
        "challenge_sha256": actual_challenge_sha,
        "panel_manifest_sha256": expected_manifest_sha,
        "checked_sources": checked_sources,
        "issues": issues,
        "test_grid_literals_checked": True,
        "test_index_branches_checked": True,
        "solution_file_read": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--panel-manifest", type=Path, required=True)
    parser.add_argument("--panel", choices=("dev", "confirm"), default="dev")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(
        _load(args.records),
        _load(args.challenges),
        _load(args.panel_manifest),
        challenge_path=args.challenges,
        panel_path=args.panel_manifest,
        panel_name=args.panel,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    # A completed report is useful even when it finds violations.  Callers
    # must inspect ``clean`` and fail closed rather than treating exit 0 as a
    # quality pass.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
