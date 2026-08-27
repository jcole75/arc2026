#!/usr/bin/env python3
"""Prepare and finalize a bounded, label-free OpenCode hole-repair pass.

The first full-holdout run remains authoritative.  Preparation reconstructs
its task-atomic submission, selects only tasks that ended with an error or a
missing/invalid attempt-1, and emits a c6 queue plan.  Finalization accepts
only protocol-clean, no-test-execution repair records and fills empty slots
without changing any valid primary candidate.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_opencode_sandbox_run import audit_tool_traces  # noqa: E402
from scripts.orchestrate_opencode_experiment_queue import (  # noqa: E402
    MANAGED_FLAGS,
    load_plan,
)

from src.modules.nvarc_opencode_ensemble import (  # noqa: E402
    ATTEMPTS,
    as_arc_grid,
    atomic_write_json,
    classify_nvarc_slots,
    grids_equal,
    is_placeholder_grid,
    visible_task_cost,
)


FORMAT_VERSION = 1
PROTOCOL = "arc2-opencode-post-selection-missing-candidate-repair-v1"
REQUIRED_POLICY_KEYS = {
    "target_concurrency",
    "precommit_timeout",
    "stage_timeout",
    "recovery_timeout",
    "final_candidate_timeout",
}
FORBIDDEN_ARG_FLAGS = {
    "--solutions",
    "--solution",
    "--checkpoint",
    "--task-panel",
    "--task-panel-manifest",
    "--solver-tool-first",
    "--solver-use-precommit-reasoning",
    "--reconcile-valid-code-discrepancy",
    "--reconcile-after-failed-runtime-recovery",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _grid_sha(grid: Any) -> str:
    normalized = as_arc_grid(grid)
    if normalized is None:
        return "invalid"
    return hashlib.sha256(_canonical_bytes(normalized)).hexdigest()


def _atomic_exact_json(path: Path, payload: Any) -> None:
    """Write a frozen artifact, allowing only a byte-identical rerun."""
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != rendered:
            raise ValueError(f"refusing to overwrite changed frozen artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(rendered, encoding="utf-8")
    os.replace(temporary, path)


def _ensure_dashboard_scratch_links(
    output_root: Path,
    experiment: str,
    task_ids: Sequence[str],
) -> tuple[Path, dict[str, str]]:
    """Create a fail-closed host-only dashboard view of per-task scratch roots."""
    link_root = output_root / experiment / "dashboard_scratch"
    link_root.mkdir(parents=True, exist_ok=True)
    expected: dict[str, str] = {}
    for task_id in task_ids:
        name = f"scratch_{task_id}"
        target = str(Path("..") / task_id / "scratch" / name)
        link = link_root / name
        if link.is_symlink():
            if os.readlink(link) != target:
                raise ValueError(f"dashboard scratch symlink drifted: {link}")
        elif link.exists():
            raise ValueError(f"dashboard scratch path is not a symlink: {link}")
        else:
            link.symlink_to(target)
        expected[name] = target
    return link_root, expected


def _option_value(argv: Sequence[str], option: str) -> str | None:
    found: list[str] = []
    for index, item in enumerate(argv):
        if item == option:
            if index + 1 >= len(argv):
                raise ValueError(f"option has no value: {option}")
            found.append(argv[index + 1])
        elif item.startswith(f"{option}="):
            found.append(item.split("=", 1)[1])
    if len(found) > 1:
        raise ValueError(f"option appears more than once: {option}")
    return found[0] if found else None


def _replace_option(argv: Sequence[str], option: str, value: str) -> list[str]:
    output = list(argv)
    matches = [
        index
        for index, item in enumerate(output)
        if item == option or item.startswith(f"{option}=")
    ]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {option} in primary argv")
    index = matches[0]
    if output[index] == option:
        if index + 1 >= len(output):
            raise ValueError(f"option has no value: {option}")
        output[index + 1] = value
    else:
        output[index] = f"{option}={value}"
    return output


def _validate_challenges(challenges: Any) -> dict[str, Any]:
    if not isinstance(challenges, dict) or not challenges:
        raise ValueError("challenges must be a non-empty object")
    for task_id, task in challenges.items():
        if not isinstance(task_id, str) or not isinstance(task, dict):
            raise ValueError("malformed challenge task")
        tests = task.get("test")
        if not isinstance(tests, list) or not tests:
            raise ValueError(f"task {task_id} has no tests")
        for query in tests:
            if not isinstance(query, dict) or set(query) != {"input"}:
                raise ValueError(
                    f"task {task_id} challenge test row is not an input-only projection"
                )
    return challenges


def _validate_submission(
    submission: Any,
    challenges: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(submission, dict) or set(submission) != set(challenges):
        raise ValueError(f"{label} task coverage differs from challenges")
    normalized: dict[str, list[dict[str, Any]]] = {}
    for task_id, task in challenges.items():
        rows = submission.get(task_id)
        if not isinstance(rows, list) or len(rows) != len(task["test"]):
            raise ValueError(f"{label} query coverage differs for {task_id}")
        normalized_rows: list[dict[str, Any]] = []
        for query_index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"{label} row is malformed: {task_id}/{query_index}")
            normalized_rows.append(
                {attempt: copy.deepcopy(row.get(attempt)) for attempt in ATTEMPTS}
            )
        normalized[task_id] = normalized_rows
    return normalized


def _records_by_task(
    payload: Any,
    challenges: Mapping[str, Any],
    *,
    require_terminal: bool,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    if not isinstance(payload, dict):
        raise ValueError("records payload must be an object")
    metadata = payload.get("metadata")
    records = payload.get("records")
    if not isinstance(metadata, dict) or not isinstance(records, list):
        raise ValueError("records payload lacks metadata/records")
    if require_terminal and not isinstance(metadata.get("finished_unix"), (int, float)):
        raise ValueError("records are not terminal")
    grouped: dict[str, list[dict[str, Any]]] = {task_id: [] for task_id in challenges}
    for row in records:
        if not isinstance(row, dict) or str(row.get("task_id")) not in challenges:
            raise ValueError("records contain an unknown or malformed task row")
        grouped[str(row["task_id"])].append(row)
    for task_id, task in challenges.items():
        rows = grouped[task_id]
        indices = [row.get("test_index") for row in rows]
        expected = list(range(len(task["test"])))
        if sorted(indices) != expected or len(indices) != len(set(indices)):
            raise ValueError(f"records are incomplete or duplicated for {task_id}")
        rows.sort(key=lambda row: int(row["test_index"]))
    return metadata, grouped


def _load_policy(path: Path) -> dict[str, Any]:
    policy = _load_json(path)
    if (
        not isinstance(policy, dict)
        or policy.get("format_version") != FORMAT_VERSION
        or policy.get("protocol") != PROTOCOL
    ):
        raise ValueError("unsupported repair policy")
    if not REQUIRED_POLICY_KEYS.issubset(policy):
        raise ValueError("repair policy is missing required limits")
    if int(policy["target_concurrency"]) != 6:
        raise ValueError("repair target_concurrency must remain frozen at 6")
    if float(policy["precommit_timeout"]) > 900:
        raise ValueError("repair precommit timeout exceeds 900 seconds")
    if float(policy["stage_timeout"]) > 4500:
        raise ValueError("repair solver timeout exceeds 4500 seconds")
    if float(policy["recovery_timeout"]) > 1 or float(policy["final_candidate_timeout"]) > 1:
        raise ValueError("repair recovery/final stages must fail closed at one second")
    selection = policy.get("selection")
    if selection != {
        "task_error": True,
        "missing_attempt_1": True,
        "missing_attempt_2_only": False,
        "whole_task_atomic": True,
        "max_tasks": 6,
        "ordering": "task_errors_first_then_visible_sjf",
    }:
        raise ValueError("repair selection policy drifted")
    return policy


def _assemble_task_atomic_submission(
    *,
    run_root: Path,
    experiment: str,
    challenges: Mapping[str, Any],
    task_ids: Sequence[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    assembled: dict[str, Any] = {}
    selected = list(task_ids) if task_ids is not None else list(challenges)
    if not selected or any(task_id not in challenges for task_id in selected):
        raise ValueError("task-atomic submission selection is empty or unknown")
    for task_id in selected:
        path = run_root / experiment / task_id / "submission.json"
        if not path.is_file():
            raise ValueError(f"missing task submission: {path}")
        payload = _validate_submission(_load_json(path), challenges, label=str(path))
        assembled[task_id] = payload[task_id]
    if task_ids is None:
        return _validate_submission(assembled, challenges, label="assembled primary")
    return assembled


def _validate_runtime_argv(argv: Sequence[str], *, primary_submission: Path) -> None:
    flags = {item.split("=", 1)[0] for item in argv if item.startswith("--")}
    conflicts = sorted(flags & MANAGED_FLAGS)
    if conflicts:
        raise ValueError("repair argv contains orchestrator-managed flags: " + ",".join(conflicts))
    forbidden = sorted(flags & FORBIDDEN_ARG_FLAGS)
    if forbidden:
        raise ValueError("repair argv contains forbidden flags: " + ",".join(forbidden))
    if _option_value(argv, "--nvarc-submission") != str(primary_submission):
        raise ValueError("repair argv does not use the frozen primary submission")
    if _option_value(argv, "--base-url") not in {
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    }:
        raise ValueError("repair endpoint is not loopback")
    if _option_value(argv, "--sandbox-network-mode") != "isolated":
        raise ValueError("repair network sandbox is not isolated")
    if "--opencode-sandbox" not in flags:
        raise ValueError("repair argv does not enable the OpenCode sandbox")
    if _option_value(argv, "--airv-mode") != "single":
        raise ValueError("repair must retain airv-mode=single")


def prepare_repair(
    *,
    policy_path: Path,
    primary_plan_path: Path,
    primary_run_root: Path,
    primary_experiment: str,
    challenges_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    policy = _load_policy(policy_path)
    challenges = _validate_challenges(_load_json(challenges_path))
    primary_plan = load_plan(primary_plan_path)
    experiments = [
        row for row in primary_plan["experiments"] if row["name"] == primary_experiment
    ]
    if len(experiments) != 1:
        raise ValueError("primary experiment is absent or duplicated in the plan")
    primary_arm = experiments[0]
    if primary_arm["task_ids"] != list(challenges):
        raise ValueError("primary plan is not the exact full challenge-order manifest")

    primary_records_path = primary_run_root / primary_experiment / "aggregate.records.json"
    primary_records_payload = _load_json(primary_records_path)
    primary_metadata, primary_records = _records_by_task(
        primary_records_payload, challenges, require_terminal=True
    )
    primary_submission = _assemble_task_atomic_submission(
        run_root=primary_run_root,
        experiment=primary_experiment,
        challenges=challenges,
    )
    primary_submission_path = output_root / "primary.aggregate.submission.json"
    _atomic_exact_json(primary_submission_path, primary_submission)
    primary_submission_sha = _file_sha(primary_submission_path)

    slot_report = classify_nvarc_slots(primary_submission, challenges)
    eligible: list[tuple[int, tuple[int, int, int], int, str]] = []
    task_reasons: dict[str, dict[str, Any]] = {}
    slot_fingerprints: dict[str, list[dict[str, Any]]] = {}
    for task_order, (task_id, task) in enumerate(challenges.items()):
        rows = slot_report[task_id]
        missing_attempt_1 = [
            index for index, row in enumerate(rows) if "attempt_1" in row.get("empty", [])
        ]
        error_indices = [
            int(row["test_index"])
            for row in primary_records[task_id]
            if bool(row.get("error"))
        ]
        if missing_attempt_1 or error_indices:
            eligible.append(
                (
                    0 if error_indices else 1,
                    visible_task_cost(task),
                    task_order,
                    task_id,
                )
            )
        task_reasons[task_id] = {
            "eligible": bool(missing_attempt_1 or error_indices),
            "selected": False,
            "missing_attempt_1_indices": missing_attempt_1,
            "error_indices": error_indices,
            "visible_task_cost": list(visible_task_cost(task)),
        }
        fingerprints: list[dict[str, Any]] = []
        for query_index, row in enumerate(rows):
            fingerprints.append(
                {
                    "test_index": query_index,
                    "kept": list(row.get("kept") or []),
                    "empty": list(row.get("empty") or []),
                    "attempt_1_sha256": _grid_sha(
                        primary_submission[task_id][query_index]["attempt_1"]
                    ),
                    "attempt_2_sha256": _grid_sha(
                        primary_submission[task_id][query_index]["attempt_2"]
                    ),
                }
            )
        slot_fingerprints[task_id] = fingerprints
    if not eligible:
        raise ValueError("primary run has no task error or missing attempt-1 to repair")
    eligible.sort()
    selected = [row[3] for row in eligible[: int(policy["selection"]["max_tasks"])]]
    for selection_rank, task_id in enumerate(selected):
        task_reasons[task_id]["selected"] = True
        task_reasons[task_id]["selection_rank"] = selection_rank

    repair_argv = list(primary_arm["argv"])
    replacements = {
        "--nvarc-submission": str(primary_submission_path),
        "--precommit-timeout": str(int(policy["precommit_timeout"])),
        "--stage-timeout": str(int(policy["stage_timeout"])),
        "--recovery-timeout": str(int(policy["recovery_timeout"])),
        "--final-candidate-timeout": str(int(policy["final_candidate_timeout"])),
    }
    for option, value in replacements.items():
        repair_argv = _replace_option(repair_argv, option, value)
    _validate_runtime_argv(repair_argv, primary_submission=primary_submission_path)

    experiment_name = str(policy.get("experiment_name") or "repair_missing_candidates")
    repair_plan = {
        "format_version": FORMAT_VERSION,
        "target_concurrency": int(policy["target_concurrency"]),
        "experiments": [
            {
                "name": experiment_name,
                "task_ids": selected,
                "argv": repair_argv,
            }
        ],
    }
    repair_plan_path = output_root / "repair.plan.json"
    _atomic_exact_json(repair_plan_path, repair_plan)
    # The queue loader is the authoritative command/managed-flag validator.
    normalized_plan = load_plan(repair_plan_path)
    if normalized_plan != repair_plan:
        raise ValueError("repair plan changed during queue normalization")

    dashboard_scratch_root, dashboard_scratch_links = _ensure_dashboard_scratch_links(
        output_root,
        experiment_name,
        selected,
    )

    manifest = {
        "format_version": FORMAT_VERSION,
        "protocol": PROTOCOL,
        "prepared_only_not_launched": True,
        "policy_path": str(policy_path),
        "policy_file_sha256": _file_sha(policy_path),
        "policy_canonical_sha256": _canonical_sha(policy),
        "challenges_path": str(challenges_path),
        "challenges_sha256": _file_sha(challenges_path),
        "challenge_task_count": len(challenges),
        "challenge_query_count": sum(len(task["test"]) for task in challenges.values()),
        "primary_plan_path": str(primary_plan_path),
        "primary_plan_file_sha256": _file_sha(primary_plan_path),
        "primary_plan_canonical_sha256": _canonical_sha(primary_plan),
        "primary_run_root": str(primary_run_root),
        "primary_experiment": primary_experiment,
        "primary_records_path": str(primary_records_path),
        "primary_records_sha256": _file_sha(primary_records_path),
        "primary_finished_unix": primary_metadata["finished_unix"],
        "primary_submission_path": str(primary_submission_path),
        "primary_submission_sha256": primary_submission_sha,
        "selection_policy": policy["selection"],
        "selected_task_ids": selected,
        "selected_task_count": len(selected),
        "selected_query_count": sum(len(challenges[task_id]["test"]) for task_id in selected),
        "task_reasons": task_reasons,
        "primary_slot_fingerprints": slot_fingerprints,
        "repair_plan_path": str(repair_plan_path),
        "repair_plan_file_sha256": _file_sha(repair_plan_path),
        "repair_plan_canonical_sha256": _canonical_sha(repair_plan),
        "repair_settings_sha256": _canonical_sha(repair_argv),
        "repair_output_root": str(output_root),
        "repair_experiment": experiment_name,
        "dashboard_scratch_root": str(dashboard_scratch_root),
        "dashboard_scratch_links": dashboard_scratch_links,
        "dashboard_scratch_links_sha256": _canonical_sha(dashboard_scratch_links),
        "strict_requirements": {
            "protocol_clean": True,
            "workspace_preflight": True,
            "successful_forbidden_tool_access": 0,
            "solver_output_inspection_attempts": 0,
            "preserve_all_valid_primary_slots": True,
        },
    }
    manifest_path = output_root / "repair.selection.json"
    _atomic_exact_json(manifest_path, manifest)

    dashboard_settings = {
        "index_title": "GH200 post-selection missing-candidate repair c6",
        "concurrency": int(policy["target_concurrency"]),
        "context_size": int(_option_value(repair_argv, "--context-size") or 0),
        "output_limit": int(_option_value(repair_argv, "--output-limit") or 0),
        "stage_timeout": float(policy["stage_timeout"]),
        "precommit_timeout": float(policy["precommit_timeout"]),
        "precommit_output_limit": int(
            _option_value(repair_argv, "--precommit-output-limit") or 0
        ),
        "recovery_timeout": float(policy["recovery_timeout"]),
        "final_candidate_timeout": float(policy["final_candidate_timeout"]),
        "airv_mode": "single",
        "sandbox_network_mode": "isolated",
        "task_selection": "primary task error OR missing/invalid attempt_1",
        "planned_task_count": len(selected),
        "planned_query_count": manifest["selected_query_count"],
        "selected_task_ids": selected,
        "primary_submission_sha256": primary_submission_sha,
        "repair_plan_file_sha256": manifest["repair_plan_file_sha256"],
        "repair_plan_canonical_sha256": manifest["repair_plan_canonical_sha256"],
        "repair_settings_sha256": manifest["repair_settings_sha256"],
        "prepared_only_not_launched": True,
    }
    _atomic_exact_json(output_root / "dashboard_settings.json", dashboard_settings)
    return manifest


def _strict_repair_audit(
    records_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    selected_task_ids: Sequence[str],
) -> dict[str, Any]:
    records = [dict(row) for task_id in selected_task_ids for row in records_by_task[task_id]]
    inspection_rows: list[dict[str, Any]] = []
    failed_preflights: list[str] = []
    unclean_rows: list[str] = []
    for row in records:
        task_id = str(row.get("task_id"))
        test_index = int(row.get("test_index", -1))
        audit = row.get("audit") if isinstance(row.get("audit"), Mapping) else {}
        if not bool(audit.get("protocol_clean")):
            unclean_rows.append(f"{task_id}/{test_index}")
        preflight = audit.get("workspace_preflight")
        if not isinstance(preflight, Mapping) or not bool(preflight.get("passed")):
            failed_preflights.append(f"{task_id}/{test_index}")
        attempts = audit.get("solver_output_inspection_attempts") or []
        if attempts:
            inspection_rows.append(
                {"task_id": task_id, "test_index": test_index, "count": len(attempts)}
            )
    tool_audit = audit_tool_traces(records)
    report = {
        "record_count": len(records),
        "task_count": len(selected_task_ids),
        "protocol_unclean_rows": unclean_rows,
        "failed_workspace_preflights": failed_preflights,
        "solver_output_inspection_rows": inspection_rows,
        "tool_trace_audit": tool_audit,
    }
    report["strict_clean"] = bool(
        not unclean_rows
        and not failed_preflights
        and not inspection_rows
        and tool_audit["successful_forbidden_count"] == 0
    )
    return report


def finalize_repair(  # noqa: PLR0912
    *,
    manifest_path: Path,
    repair_run_root: Path,
    output_submission: Path,
    output_records: Path,
    output_report: Path,
) -> dict[str, Any]:
    manifest = _load_json(manifest_path)
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("repair manifest protocol mismatch")
    challenges_path = Path(manifest["challenges_path"])
    primary_submission_path = Path(manifest["primary_submission_path"])
    primary_records_path = Path(manifest["primary_records_path"])
    repair_plan_path = Path(manifest["repair_plan_path"])
    for path, expected in (
        (challenges_path, manifest["challenges_sha256"]),
        (primary_submission_path, manifest["primary_submission_sha256"]),
        (primary_records_path, manifest["primary_records_sha256"]),
        (repair_plan_path, manifest["repair_plan_file_sha256"]),
    ):
        if _file_sha(path) != expected:
            raise ValueError(f"frozen input hash mismatch: {path}")

    challenges = _validate_challenges(_load_json(challenges_path))
    primary_submission = _validate_submission(
        _load_json(primary_submission_path), challenges, label="frozen primary"
    )
    primary_payload = _load_json(primary_records_path)
    primary_metadata, primary_records = _records_by_task(
        primary_payload, challenges, require_terminal=True
    )
    selected = [str(value) for value in manifest["selected_task_ids"]]
    repair_plan = load_plan(repair_plan_path)
    repair_experiment = str(manifest["repair_experiment"])
    if repair_plan["experiments"][0]["task_ids"] != selected:
        raise ValueError("repair plan task IDs differ from the frozen selection")

    repair_records_path = repair_run_root / repair_experiment / "aggregate.records.json"
    repair_payload = _load_json(repair_records_path)
    repair_metadata, repair_records = _records_by_task(
        repair_payload,
        {task_id: challenges[task_id] for task_id in selected},
        require_terminal=True,
    )
    strict_audit = _strict_repair_audit(repair_records, selected)
    if not strict_audit["strict_clean"]:
        raise ValueError("repair records failed the strict label-safe audit")
    repair_submission = _assemble_task_atomic_submission(
        run_root=repair_run_root,
        experiment=repair_experiment,
        challenges=challenges,
        task_ids=selected,
    )

    slot_report = classify_nvarc_slots(primary_submission, challenges)
    combined = copy.deepcopy(primary_submission)
    filled = {"attempt_1": 0, "attempt_2": 0}
    preserved = sum(
        len(row.get("kept", []))
        for rows in slot_report.values()
        for row in rows
    )
    rejected_invalid = 0
    changed_tasks: set[str] = set()
    for task_id in selected:
        for query_index, query in enumerate(challenges[task_id]["test"]):
            status = slot_report[task_id][query_index]
            primary_row = primary_submission[task_id][query_index]
            repair_row = repair_submission[task_id][query_index]
            output_row = combined[task_id][query_index]
            for attempt in ATTEMPTS:
                if attempt in status.get("kept", []):
                    if not grids_equal(repair_row.get(attempt), primary_row.get(attempt)):
                        raise ValueError(
                            f"repair mutated valid primary slot {task_id}/{query_index}/{attempt}"
                        )
                    if _grid_sha(output_row[attempt]) != _grid_sha(primary_row[attempt]):
                        raise ValueError("internal primary preservation failure")
                    continue
                candidate = as_arc_grid(repair_row.get(attempt))
                other = "attempt_2" if attempt == "attempt_1" else "attempt_1"
                if (
                    candidate is None
                    or is_placeholder_grid(candidate)
                    or grids_equal(candidate, query.get("input"))
                    or grids_equal(candidate, output_row.get(other))
                ):
                    rejected_invalid += 1
                    continue
                output_row[attempt] = candidate
                filled[attempt] += 1
                changed_tasks.add(task_id)

    # Recompute the primary fingerprint boundary after merging.  Every slot
    # classified as kept must remain byte-identical.
    primary_mutations: list[str] = []
    for task_id, rows in slot_report.items():
        for query_index, status in enumerate(rows):
            for attempt in status.get("kept", []):
                if _grid_sha(combined[task_id][query_index][attempt]) != _grid_sha(
                    primary_submission[task_id][query_index][attempt]
                ):
                    primary_mutations.append(f"{task_id}/{query_index}/{attempt}")
    if primary_mutations:
        raise ValueError("valid primary slots changed during final merge")

    combined_records: list[dict[str, Any]] = []
    for task_id in challenges:
        source = repair_records[task_id] if task_id in selected else primary_records[task_id]
        for source_row in source:
            output_row = copy.deepcopy(dict(source_row))
            query_index = int(output_row["test_index"])
            # The dashboard and independent scorer read candidates from records,
            # so make that view exactly match the fail-closed merged submission.
            # This matters when a repair candidate was rejected as an input copy,
            # placeholder, or duplicate.
            for attempt in ATTEMPTS:
                output_row[attempt] = copy.deepcopy(
                    combined[task_id][query_index][attempt]
                )
            combined_records.append(output_row)
    combined_metadata = copy.deepcopy(primary_metadata)
    combined_metadata["finished_unix"] = repair_metadata["finished_unix"]
    combined_metadata["post_selection_repair"] = {
        "protocol": PROTOCOL,
        "manifest_sha256": _file_sha(manifest_path),
        "repair_records_sha256": _file_sha(repair_records_path),
        "selected_task_ids": selected,
        "changed_task_ids": sorted(changed_tasks),
        "strict_clean": True,
    }
    combined_records_payload = {
        "metadata": combined_metadata,
        "records": combined_records,
    }
    report = {
        "format_version": FORMAT_VERSION,
        "protocol": PROTOCOL,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _file_sha(manifest_path),
        "repair_records_path": str(repair_records_path),
        "repair_records_sha256": _file_sha(repair_records_path),
        "selected_task_ids": selected,
        "changed_task_ids": sorted(changed_tasks),
        "preserved_primary_slot_count": preserved,
        "primary_mutation_count": 0,
        "filled_attempt_1": filled["attempt_1"],
        "filled_attempt_2": filled["attempt_2"],
        "rejected_invalid_or_duplicate_candidates": rejected_invalid,
        "strict_audit": strict_audit,
        "output_submission": str(output_submission),
        "output_records": str(output_records),
    }
    atomic_write_json(output_submission, combined)
    atomic_write_json(output_records, combined_records_payload)
    atomic_write_json(output_report, report)
    if _load_json(output_submission) != combined or _load_json(output_records) != combined_records_payload:
        raise ValueError("atomic output verification failed")
    return report


def validate_prepared(manifest_path: Path) -> dict[str, Any]:
    manifest = _load_json(manifest_path)
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("repair manifest protocol mismatch")
    checks: dict[str, bool] = {}
    for key, hash_key in (
        ("policy_path", "policy_file_sha256"),
        ("challenges_path", "challenges_sha256"),
        ("primary_plan_path", "primary_plan_file_sha256"),
        ("primary_records_path", "primary_records_sha256"),
        ("primary_submission_path", "primary_submission_sha256"),
        ("repair_plan_path", "repair_plan_file_sha256"),
    ):
        path = Path(manifest[key])
        checks[key] = path.is_file() and _file_sha(path) == manifest[hash_key]
    if not all(checks.values()):
        raise ValueError("prepared repair artifact hash check failed")
    plan = load_plan(Path(manifest["repair_plan_path"]))
    if plan["target_concurrency"] != 6:
        raise ValueError("prepared repair plan is not c6")
    if plan["experiments"][0]["task_ids"] != manifest["selected_task_ids"]:
        raise ValueError("prepared task selection drifted")
    _validate_runtime_argv(
        plan["experiments"][0]["argv"],
        primary_submission=Path(manifest["primary_submission_path"]),
    )
    dashboard_scratch_root = Path(manifest["dashboard_scratch_root"])
    dashboard_scratch_links = manifest["dashboard_scratch_links"]
    if _canonical_sha(dashboard_scratch_links) != manifest["dashboard_scratch_links_sha256"]:
        raise ValueError("dashboard scratch link manifest drifted")
    for name, target in dashboard_scratch_links.items():
        link = dashboard_scratch_root / name
        if not link.is_symlink() or os.readlink(link) != target:
            raise ValueError(f"dashboard scratch symlink validation failed: {link}")
    return {
        "protocol": PROTOCOL,
        "hash_checks": checks,
        "selected_task_count": len(manifest["selected_task_ids"]),
        "plan_canonical_sha256": _canonical_sha(plan),
        "valid": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--policy", type=Path, required=True)
    prepare.add_argument("--primary-plan", type=Path, required=True)
    prepare.add_argument("--primary-run-root", type=Path, required=True)
    prepare.add_argument("--primary-experiment", required=True)
    prepare.add_argument("--challenges", type=Path, required=True)
    prepare.add_argument("--output-root", type=Path, required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--manifest", type=Path, required=True)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--manifest", type=Path, required=True)
    finalize.add_argument("--repair-run-root", type=Path, required=True)
    finalize.add_argument("--output-submission", type=Path, required=True)
    finalize.add_argument("--output-records", type=Path, required=True)
    finalize.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "prepare":
        result = prepare_repair(
            policy_path=args.policy,
            primary_plan_path=args.primary_plan,
            primary_run_root=args.primary_run_root,
            primary_experiment=args.primary_experiment,
            challenges_path=args.challenges,
            output_root=args.output_root,
        )
    elif args.command == "validate":
        result = validate_prepared(args.manifest)
    else:
        result = finalize_repair(
            manifest_path=args.manifest,
            repair_run_root=args.repair_run_root,
            output_submission=args.output_submission,
            output_records=args.output_records,
            output_report=args.output_report,
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
