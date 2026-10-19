#!/usr/bin/env python3
"""Audit returned ARC solver programs for obvious lookup or label leakage.

This is a structural legitimacy check, not a proof that a program generalizes.
It intentionally permits task-derived colors, dimensions, and arithmetic constants.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--host-score", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    return parser.parse_args()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def literal_cell_count(value: Any) -> int:
    if isinstance(value, (list, tuple)):
        return sum(literal_cell_count(item) for item in value)
    if isinstance(value, dict):
        return sum(literal_cell_count(key) + literal_cell_count(item) for key, item in value.items())
    return 1


def board_literals(tree: ast.AST) -> list[Any]:
    values: list[Any] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.List, ast.Tuple, ast.Dict)):
            continue
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            continue
        values.append(value)
    return values


def audit_source(task_id: str, source: str, task: dict[str, Any]) -> dict[str, Any]:
    findings: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return {
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "syntax_valid": False,
            "findings": [f"syntax_error:{error.msg}"],
            "legitimacy_gate_passed": False,
        }

    literals = board_literals(tree)
    official_boards = []
    for pair in task.get("train", []):
        official_boards.extend((pair.get("input"), pair.get("output")))
    exact_board_matches = []
    for board_index, board in enumerate(official_boards):
        if any(value == board for value in literals):
            exact_board_matches.append(board_index)
    if exact_board_matches:
        findings.append("embedded_exact_training_board")

    string_literals = [
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    task_id_embedded = task_id in source or any(task_id in value for value in string_literals)
    if task_id_embedded:
        findings.append("embedded_task_id")

    suspicious_modules = sorted({
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in (node.names if isinstance(node, ast.Import) else [ast.alias(name=node.module or "")])
        if alias.name.split(".")[0] in {
            "json", "os", "pathlib", "pickle", "requests", "socket", "subprocess", "urllib"
        }
    })
    if suspicious_modules:
        findings.append("external_or_lookup_capable_import")

    return {
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "source_chars": len(source),
        "syntax_valid": True,
        "task_id_embedded": task_id_embedded,
        "exact_training_board_literal_indices": exact_board_matches,
        "suspicious_modules": suspicious_modules,
        "largest_literal_cells": max((literal_cell_count(value) for value in literals), default=0),
        "findings": findings,
        "legitimacy_gate_passed": not findings,
    }


def main() -> None:
    args = parse_args()
    records_payload = json.loads(args.records.read_text())
    challenges = json.loads(args.challenges.read_text())
    host_score = json.loads(args.host_score.read_text())
    complete_ids = {
        str(row["task_id"]) for row in host_score.get("task_rows", []) if row.get("complete")
    }
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records_payload.get("records", []):
        task_id = str(record.get("task_id"))
        if task_id in complete_ids:
            grouped.setdefault(task_id, []).append(record)

    rows = []
    for task_id in sorted(complete_ids):
        records = grouped.get(task_id, [])
        candidate_records = [
            record for record in records
            if record.get("submission_candidate_available") is True
        ]
        sources = {
            str(record.get("solver_source_final") or "") for record in records
            if record.get("solver_source_final")
        }
        candidate_sources = {
            str(record.get("solver_source_final") or "") for record in candidate_records
            if record.get("solver_source_final")
        }
        audit_clean = bool(records) and all(
            (record.get("audit") or {}).get("protocol_clean") is True
            and (record.get("audit") or {}).get("filesystem_sandboxed") is True
            and (record.get("audit") or {}).get("sandbox_network_mode") == "isolated"
            and not (record.get("audit") or {}).get("host_or_label_attempts")
            and not (record.get("protected_fixture_mutations") or [])
            for record in records
        )
        source_audits = [audit_source(task_id, source, challenges[task_id]) for source in sorted(sources)]
        candidate_source_audits = [
            audit_source(task_id, source, challenges[task_id])
            for source in sorted(candidate_sources)
        ]
        candidate_available = bool(candidate_records)
        candidate_legitimacy_passed = (
            audit_clean
            and candidate_available
            and bool(candidate_source_audits)
            and all(row["legitimacy_gate_passed"] for row in candidate_source_audits)
        )
        rows.append({
            "task_id": task_id,
            "query_records": len(records),
            "unique_final_sources": len(sources),
            "submission_candidate_available_any": candidate_available,
            "unique_candidate_sources": len(candidate_sources),
            "training_verified_all_records": bool(records) and all(
                record.get("training_ok_final") is True for record in records
            ),
            "runtime_protocol_gate_passed": audit_clean,
            "source_audits": source_audits,
            "candidate_source_audits": candidate_source_audits,
            "candidate_legitimacy_gate_passed": candidate_legitimacy_passed,
            "legitimacy_gate_passed": audit_clean and bool(source_audits) and all(
                row["legitimacy_gate_passed"] for row in source_audits
            ),
        })

    candidate_rows = [row for row in rows if row["submission_candidate_available_any"]]
    all_runtime_protocol_passed = bool(rows) and all(
        row["runtime_protocol_gate_passed"] for row in rows
    )
    all_submitted_candidates_passed = bool(candidate_rows) and all(
        row["candidate_legitimacy_gate_passed"] for row in candidate_rows
    )
    payload = {
        "schema": "opencode-solver-legitimacy-audit-v1",
        "run_id": args.run_id,
        "scope": "completed tasks at the host-score checkpoint",
        "host_score_checkpoint_unix": host_score.get("checkpoint_unix"),
        "complete_task_count": len(complete_ids),
        "audited_task_count": len(rows),
        "passed_task_count": sum(row["legitimacy_gate_passed"] for row in rows),
        "all_completed_tasks_passed": bool(rows) and all(row["legitimacy_gate_passed"] for row in rows),
        "submitted_candidate_task_count": len(candidate_rows),
        "submitted_candidate_passed_task_count": sum(
            row["candidate_legitimacy_gate_passed"] for row in candidate_rows
        ),
        "all_runtime_protocol_passed": all_runtime_protocol_passed,
        "all_submitted_candidates_passed": all_submitted_candidates_passed,
        "replication_legitimacy_gate_passed": (
            all_runtime_protocol_passed and all_submitted_candidates_passed
        ),
        "limitations": [
            "Structural checks catch obvious embedded boards, task IDs, external lookup imports, and runtime protocol violations; they do not prove semantic generalization.",
            "Task-derived scalar constants and ordinary ARC color constants are permitted.",
            "Malformed or otherwise rejected solver sources remain visible in the broad completed-task diagnostic, but do not fail the submitted-candidate structural gate when they contributed no submission candidate.",
            "The active run must be audited again after its terminal host-score checkpoint."
        ],
        "tasks": rows,
    }
    write_json(args.output, payload)


if __name__ == "__main__":
    main()
