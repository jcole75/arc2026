#!/usr/bin/env python3
"""Run true task-level AIRV rollouts with the sandboxed OpenCode ARC harness.

Each AIRV view is a separate model/agent rollout over a dihedrally transformed
*whole task*.  The model sees only transformed training pairs and transformed
test inputs.  Host-side solutions are kept outside every task workspace and are
used only by the existing evaluator after that rollout exits.  Candidates are
inverse-transformed and voted in the original orientation.
"""

from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from src.modules.arc_tools import GEOM_TRANSFORMS


ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = ROOT / "scripts" / "eval_opencode_precommit_reconcile_arc2.py"
DEFAULT_CHALLENGES = (
    ROOT / "drm" / "DenoisingRecursionModels" / "arc2_holdout30_challenges.json"
)
DEFAULT_SOLUTIONS = (
    ROOT / "drm" / "DenoisingRecursionModels" / "arc2_holdout30_solutions.json"
)


Grid = list[list[int]]
GridKey = tuple[tuple[int, ...], ...]


_ACTIVE_PROCESSES: set[subprocess.Popen[str]] = set()
_ACTIVE_PROCESS_LOCK = threading.Lock()
_STOP_REQUESTED = threading.Event()


def normalize_grid(value: Any) -> Grid | None:
    if not isinstance(value, list) or not value or len(value) > 30:
        return None
    rows: Grid = []
    width: int | None = None
    for row in value:
        if not isinstance(row, list) or not row or len(row) > 30:
            return None
        if width is None:
            width = len(row)
        elif len(row) != width:
            return None
        converted: list[int] = []
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                return None
            converted.append(int(cell))
        rows.append(converted)
    return rows


def grid_key(value: Any) -> GridKey | None:
    grid = normalize_grid(value)
    return tuple(tuple(row) for row in grid) if grid is not None else None


def transform_task(task: dict[str, Any], view: str) -> dict[str, Any]:
    forward, _inverse = GEOM_TRANSFORMS[view]
    return {
        "train": [
            {"input": forward(pair["input"]), "output": forward(pair["output"])}
            for pair in task.get("train", [])
        ],
        "test": [{"input": forward(pair["input"])} for pair in task.get("test", [])],
    }


def transform_solutions(solutions: list[Any], view: str) -> list[Grid]:
    forward, _inverse = GEOM_TRANSFORMS[view]
    return [forward(grid) for grid in solutions]


def inverse_grid(value: Any, view: str) -> Grid | None:
    grid = normalize_grid(value)
    if grid is None:
        return None
    _forward, inverse = GEOM_TRANSFORMS[view]
    return inverse(grid)


@dataclass(frozen=True)
class Candidate:
    grid: Grid
    view: str
    source: str
    training_verified: bool
    attempt_rank: int

    @property
    def key(self) -> GridKey:
        return tuple(tuple(row) for row in self.grid)


@dataclass(frozen=True)
class TaskCandidate:
    grids: tuple[Grid, ...]
    view: str
    source: str
    training_verified: bool
    attempt_rank: int

    @property
    def key(self) -> tuple[GridKey, ...]:
        return tuple(tuple(tuple(row) for row in grid) for grid in self.grids)


def rank_voted_candidates(
    candidates: list[Candidate],
    *,
    view_order: list[str],
) -> list[dict[str, Any]]:
    """Rank distinct inverse-transformed grids by cross-view support.

    Votes are per view, not per attempt, so a single rollout cannot double its
    influence by returning the same grid twice.  Ties prefer training-verified
    code, then identity, then the declared deterministic view order.
    """
    by_key: dict[GridKey, list[Candidate]] = {}
    for candidate in candidates:
        by_key.setdefault(candidate.key, []).append(candidate)
    order = {name: index for index, name in enumerate(view_order)}
    ranked: list[dict[str, Any]] = []
    for key, rows in by_key.items():
        supporting_views = sorted(
            {row.view for row in rows}, key=lambda name: order.get(name, 10_000)
        )
        best = min(
            rows,
            key=lambda row: (
                not row.training_verified,
                row.view != "identity",
                order.get(row.view, 10_000),
                row.attempt_rank,
            ),
        )
        ranked.append(
            {
                "grid": [list(row) for row in key],
                "votes": len(supporting_views),
                "views": supporting_views,
                "training_verified_views": sorted(
                    {row.view for row in rows if row.training_verified},
                    key=lambda name: order.get(name, 10_000),
                ),
                "representative_source": best.source,
                "representative_view": best.view,
            }
        )
    ranked.sort(
        key=lambda row: (
            -int(row["votes"]),
            not bool(row["training_verified_views"]),
            row["representative_view"] != "identity",
            order.get(str(row["representative_view"]), 10_000),
            grid_key(row["grid"]),
        )
    )
    return ranked


def rank_voted_task_candidates(
    candidates: list[TaskCandidate],
    *,
    view_order: list[str],
) -> list[dict[str, Any]]:
    """Rank coherent whole-task outputs, not independently mixed query grids."""
    by_key: dict[tuple[GridKey, ...], list[TaskCandidate]] = {}
    for candidate in candidates:
        by_key.setdefault(candidate.key, []).append(candidate)
    order = {name: index for index, name in enumerate(view_order)}
    ranked: list[dict[str, Any]] = []
    for key, rows in by_key.items():
        supporting_views = sorted(
            {row.view for row in rows}, key=lambda name: order.get(name, 10_000)
        )
        best = min(
            rows,
            key=lambda row: (
                not row.training_verified,
                row.view != "identity",
                order.get(row.view, 10_000),
                row.attempt_rank,
            ),
        )
        ranked.append(
            {
                "outputs": [
                    {"test_index": index, "grid": [list(row) for row in grid]}
                    for index, grid in enumerate(key)
                ],
                "votes": len(supporting_views),
                "views": supporting_views,
                "training_verified_views": sorted(
                    {row.view for row in rows if row.training_verified},
                    key=lambda name: order.get(name, 10_000),
                ),
                "representative_source": best.source,
                "representative_view": best.view,
                "representative_attempt_rank": best.attempt_rank,
            }
        )
    ranked.sort(
        key=lambda row: (
            -int(row["votes"]),
            not bool(row["training_verified_views"]),
            row["representative_view"] != "identity",
            order.get(str(row["representative_view"]), 10_000),
            int(row["representative_attempt_rank"]),
            tuple(grid_key(output["grid"]) for output in row["outputs"]),
        )
    )
    return ranked


def official_points(records: list[dict[str, Any]]) -> tuple[float, float]:
    by_task: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_task.setdefault(str(record["task_id"]), []).append(record)
    top1 = 0.0
    top2 = 0.0
    for rows in by_task.values():
        denominator = len(rows)
        if denominator <= 0:
            continue
        top1 += sum(bool(row.get("top1_correct")) for row in rows) / denominator
        top2 += sum(bool(row.get("top2_correct")) for row in rows) / denominator
    return top1, top2


def validate_view_payload(
    task_id: str,
    task: dict[str, Any],
    payload: dict[str, Any],
) -> tuple[dict[int, dict[str, Any]], list[str]]:
    """Validate that one payload is an atomic whole-task evaluator result."""
    errors: list[str] = []
    raw_records = payload.get("records")
    if not isinstance(raw_records, list):
        return {}, ["records_not_a_list"]
    expected = set(range(len(task.get("test") or [])))
    by_index: dict[int, dict[str, Any]] = {}
    for position, record in enumerate(raw_records):
        if not isinstance(record, dict):
            errors.append(f"record_{position}_not_an_object")
            continue
        if record.get("task_id") != task_id:
            errors.append(f"record_{position}_wrong_task_id")
            continue
        test_index = record.get("test_index")
        if isinstance(test_index, bool) or not isinstance(test_index, int):
            errors.append(f"record_{position}_invalid_test_index")
            continue
        if test_index not in expected:
            errors.append(f"record_{position}_out_of_range_test_index")
            continue
        if test_index in by_index:
            errors.append(f"duplicate_test_index_{test_index}")
            continue
        audit = record.get("audit") or {}
        if not audit.get("task_grouped") or not audit.get(
            "shared_solver_across_test_inputs"
        ):
            errors.append(f"record_{position}_not_whole_task_grouped")
        by_index[test_index] = record
    missing = sorted(expected.difference(by_index))
    if missing:
        errors.append(f"missing_test_indices_{','.join(map(str, missing))}")
    if len(raw_records) != len(expected):
        errors.append(f"record_count_{len(raw_records)}_expected_{len(expected)}")
    return ({} if errors else by_index), sorted(set(errors))


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _job_manifest(
    args: argparse.Namespace,
    *,
    task_id: str,
    view: str,
    task: dict[str, Any],
    solutions: list[Any],
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "protocol": "opencode-true-task-airv-view-v1",
        "task_id": task_id,
        "view": view,
        "transformed_challenge_sha256": _canonical_sha256(transform_task(task, view)),
        "transformed_solution_sha256": _canonical_sha256(
            transform_solutions(solutions, view)
        ),
        "settings": {
            "base_url": args.base_url,
            "model_id": args.model_id,
            "opencode_variant": args.opencode_variant,
            "context_size": args.context_size,
            "output_limit": args.output_limit,
            "stage_timeout": args.stage_timeout,
            "recovery_timeout": args.recovery_timeout,
            "final_candidate_timeout": args.final_candidate_timeout,
            "direct_output_limit": args.direct_output_limit,
            "direct_candidate_output_limit": args.direct_candidate_output_limit,
            "final_candidate_reasoning_budget": args.final_candidate_reasoning_budget,
            "sandbox_network_mode": args.sandbox_network_mode,
            "opencode_bin": args.opencode_bin,
            "bwrap_bin": args.bwrap_bin,
            "proot_bin": args.proot_bin,
            "proot_lib_dir": args.proot_lib_dir,
            "sandbox_python_bin": args.sandbox_python_bin,
            "sandbox_python_prefix": args.sandbox_python_prefix,
            "proot_allow_bash": bool(args.proot_allow_bash),
            "solver_tool_first": bool(args.solver_tool_first),
            "stop_on_training_pass": bool(args.stop_on_training_pass),
            "prompt_only_test_inputs": bool(args.prompt_only_test_inputs),
            "raw_tool_recovery_rounds": args.raw_tool_recovery_rounds,
        },
    }


def _terminate_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)


def _terminate_active_processes() -> None:
    _STOP_REQUESTED.set()
    with _ACTIVE_PROCESS_LOCK:
        processes = list(_ACTIVE_PROCESSES)
    for process in processes:
        _terminate_process(process)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and any(
        process.poll() is None for process in processes
    ):
        time.sleep(0.05)
    for process in processes:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)


atexit.register(_terminate_active_processes)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _task_ids(spec: str, challenges: dict[str, Any]) -> list[str]:
    values = [value.strip() for value in spec.split(",") if value.strip()]
    if not values or len(values) != len(set(values)):
        raise SystemExit("--task-ids must contain unique task IDs")
    missing = [value for value in values if value not in challenges]
    if missing:
        raise SystemExit(f"unknown task IDs: {','.join(missing)}")
    return values


def _views(spec: str, *, require_identity: bool = True) -> list[str]:
    values = [value.strip() for value in spec.split(",") if value.strip()]
    if not values or len(values) != len(set(values)):
        raise SystemExit("--views must contain unique view names")
    unknown = [value for value in values if value not in GEOM_TRANSFORMS]
    if unknown:
        raise SystemExit(f"unknown AIRV views: {','.join(unknown)}")
    if require_identity and "identity" not in values:
        raise SystemExit("true AIRV ranking requires the identity view")
    return values


def _view_command(
    args: argparse.Namespace,
    *,
    task_id: str,
    view: str,
    challenge_path: Path,
    solution_path: Path,
    scratch_root: Path,
    result_path: Path,
) -> list[str]:
    test_count = len(json.loads(challenge_path.read_text())[task_id]["test"])
    items = ",".join(f"{task_id}:{index}" for index in range(test_count))
    command = [
        sys.executable,
        str(EVALUATOR),
        "--items",
        items,
        "--challenges",
        str(challenge_path),
        "--solutions",
        str(solution_path),
        "--base-url",
        args.base_url,
        "--model-id",
        args.model_id,
        "--opencode-variant",
        args.opencode_variant,
        "--context-size",
        str(args.context_size),
        "--output-limit",
        str(args.output_limit),
        "--stage-timeout",
        str(args.stage_timeout),
        "--recovery-timeout",
        str(args.recovery_timeout),
        "--final-candidate-timeout",
        str(args.final_candidate_timeout),
        "--direct-output-limit",
        str(args.direct_output_limit),
        "--direct-candidate-output-limit",
        str(args.direct_candidate_output_limit),
        "--final-candidate-reasoning-budget",
        str(args.final_candidate_reasoning_budget),
        "--raw-tool-recovery-rounds",
        str(args.raw_tool_recovery_rounds),
        "--sandbox-network-mode",
        args.sandbox_network_mode,
        "--opencode-bin",
        args.opencode_bin,
        "--bwrap-bin",
        args.bwrap_bin,
        "--proot-bin",
        args.proot_bin,
        "--scratch-root",
        str(scratch_root),
        "--output",
        str(result_path),
        "--code-only",
    ]
    if args.solver_tool_first:
        command.append("--solver-tool-first")
    if getattr(args, "structured_synthesis_prompt", False):
        command.append("--structured-synthesis-prompt")
    if args.stop_on_training_pass:
        command.append("--stop-on-training-pass")
    if args.prompt_only_test_inputs:
        command.append("--prompt-only-test-inputs")
    if args.sandbox_python_bin:
        command.extend(("--sandbox-python-bin", args.sandbox_python_bin))
    if args.sandbox_python_prefix:
        command.extend(("--sandbox-python-prefix", args.sandbox_python_prefix))
    if args.proot_lib_dir:
        command.extend(("--proot-lib-dir", args.proot_lib_dir))
    if args.proot_allow_bash:
        command.append("--proot-allow-bash")
    return command


def _run_view_job(  # noqa: PLR0912
    args: argparse.Namespace,
    *,
    task_id: str,
    view: str,
    task: dict[str, Any],
    solutions: list[Any],
) -> dict[str, Any]:
    job_root = args.run_root / "views" / task_id / view
    result_path = job_root / "result.json"
    manifest_path = job_root / "airv_job_manifest.json"
    manifest = _job_manifest(
        args,
        task_id=task_id,
        view=view,
        task=task,
        solutions=solutions,
    )
    if args.resume and result_path.is_file():
        if not manifest_path.is_file():
            raise RuntimeError(f"resume manifest missing: {manifest_path}")
        saved_manifest = json.loads(manifest_path.read_text())
        if saved_manifest != manifest:
            raise RuntimeError(f"resume manifest mismatch: {manifest_path}")
        payload = json.loads(result_path.read_text())
        _records, errors = validate_view_payload(task_id, task, payload)
        if errors:
            raise RuntimeError(
                f"invalid completed AIRV view result {result_path}: {errors}"
            )
        return payload
    if job_root.exists() and any(job_root.iterdir()):
        if not args.resume:
            raise RuntimeError(f"refusing non-empty AIRV job directory: {job_root}")
        if not manifest_path.is_file():
            raise RuntimeError(f"resume manifest missing: {manifest_path}")
        saved_manifest = json.loads(manifest_path.read_text())
        if saved_manifest != manifest:
            raise RuntimeError(f"resume manifest mismatch: {manifest_path}")
    job_root.mkdir(parents=True, exist_ok=True)
    _atomic_json(manifest_path, manifest)
    challenge_path = job_root / "host_transformed_challenge.json"
    solution_path = job_root / "host_transformed_solution.json"
    _atomic_json(challenge_path, {task_id: transform_task(task, view)})
    _atomic_json(solution_path, {task_id: transform_solutions(solutions, view)})
    scratch_root = job_root / "scratch"
    command = _view_command(
        args,
        task_id=task_id,
        view=view,
        challenge_path=challenge_path,
        solution_path=solution_path,
        scratch_root=scratch_root,
        result_path=result_path,
    )
    started = time.time()
    if _STOP_REQUESTED.is_set():
        raise RuntimeError("AIRV wrapper stop requested")
    process: subprocess.Popen[str] = subprocess.Popen(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    with _ACTIVE_PROCESS_LOCK:
        _ACTIVE_PROCESSES.add(process)
    if _STOP_REQUESTED.is_set():
        _terminate_process(process)
    timed_out = False
    try:
        try:
            stdout, stderr = process.communicate(timeout=args.job_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process(process)
            try:
                stdout, stderr = process.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                stdout, stderr = process.communicate()
    finally:
        with _ACTIVE_PROCESS_LOCK:
            _ACTIVE_PROCESSES.discard(process)
    (job_root / "driver.stdout.log").write_text(stdout, encoding="utf-8")
    (job_root / "driver.stderr.log").write_text(stderr, encoding="utf-8")
    if timed_out or process.returncode != 0 or not result_path.is_file():
        finished = time.time()
        return {
            "summary": {"protocol_clean": False},
            "records": [],
            "driver_error": (
                f"timeout={args.job_timeout}s" if timed_out else f"returncode={process.returncode}"
            ),
            "driver_seconds": round(finished - started, 2),
            "airv_driver": {
                "started_unix": started,
                "finished_unix": finished,
                "seconds": round(finished - started, 2),
                "returncode": process.returncode,
                "timed_out": timed_out,
            },
        }
    payload = json.loads(result_path.read_text())
    _records, errors = validate_view_payload(task_id, task, payload)
    if errors:
        return {
            "summary": {"protocol_clean": False},
            "records": [],
            "driver_error": f"invalid whole-task view payload: {errors}",
            "driver_seconds": round(time.time() - started, 2),
        }
    finished = time.time()
    payload["airv_driver"] = {
        "started_unix": started,
        "finished_unix": finished,
        "seconds": round(finished - started, 2),
        "returncode": process.returncode,
        "timed_out": False,
    }
    return payload


def aggregate_task(  # noqa: PLR0912
    task_id: str,
    task: dict[str, Any],
    solutions: list[Any],
    views: list[str],
    view_payloads: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    per_view: dict[str, dict[int, dict[str, Any]]] = {}
    view_validation_errors: dict[str, list[str]] = {}
    view_clean: dict[str, bool] = {}
    driver_starts = [
        float(driver["started_unix"])
        for view in views
        if isinstance((driver := (view_payloads.get(view) or {}).get("airv_driver")), dict)
        and isinstance(driver.get("started_unix"), (int, float))
    ]
    driver_finishes = [
        float(driver["finished_unix"])
        for view in views
        if isinstance((driver := (view_payloads.get(view) or {}).get("airv_driver")), dict)
        and isinstance(driver.get("finished_unix"), (int, float))
    ]
    task_wall_seconds = (
        round(max(driver_finishes) - min(driver_starts), 2)
        if len(driver_starts) == len(views) and len(driver_finishes) == len(views)
        else None
    )
    for view in views:
        payload = view_payloads.get(view) or {}
        by_index, errors = validate_view_payload(task_id, task, payload)
        per_view[view] = by_index
        view_validation_errors[view] = errors
        view_clean[view] = not errors and all(
            bool((record.get("audit") or {}).get("protocol_clean"))
            for record in by_index.values()
        )
    task_candidates: list[TaskCandidate] = []
    for view in views:
        if not view_clean[view]:
            continue
        for attempt_rank, attempt in enumerate(("attempt_1", "attempt_2"), start=1):
            grids: list[Grid] = []
            sources: list[str] = []
            training_verified = True
            for test_index in range(len(task.get("test", []))):
                record = per_view[view][test_index]
                inverted = inverse_grid(record.get(attempt), view)
                if inverted is None:
                    break
                source = str(record.get(f"{attempt}_source") or attempt)
                grids.append(inverted)
                sources.append(source)
                training_verified = training_verified and bool(
                    record.get("training_ok_final")
                ) and source == "final_code"
            if len(grids) == len(task.get("test", [])):
                task_candidates.append(
                    TaskCandidate(
                        grids=tuple(grids),
                        view=view,
                        source="+".join(dict.fromkeys(sources)),
                        training_verified=training_verified,
                        attempt_rank=attempt_rank,
                    )
                )
    ranked_task_candidates = rank_voted_task_candidates(
        task_candidates,
        view_order=views,
    )
    records: list[dict[str, Any]] = []
    for test_index, gold in enumerate(solutions):
        view_audits: dict[str, Any] = {}
        combined_stages: list[dict[str, Any]] = []
        view_seconds: list[float] = []
        for view in views:
            record = per_view.get(view, {}).get(test_index)
            if record is None:
                view_audits[view] = {
                    "record_missing": True,
                    "protocol_clean": False,
                    "airv_view_usable": False,
                    "airv_validation_errors": view_validation_errors.get(view) or [],
                    "driver_error": (view_payloads.get(view) or {}).get("driver_error"),
                }
                continue
            audit = deepcopy(record.get("audit") or {})
            audit["airv_view_usable"] = view_clean[view]
            audit["airv_validation_errors"] = view_validation_errors.get(view) or []
            view_audits[view] = audit
            if isinstance(record.get("seconds"), (int, float)):
                view_seconds.append(float(record["seconds"]))
            for stage in record.get("stages") or []:
                combined_stages.append({**stage, "name": f"airv:{view}:{stage.get('name', 'stage')}"})
            if not view_clean[view]:
                continue
        ranked = [
            {
                **candidate,
                "grid": candidate["outputs"][test_index]["grid"],
                "task_atomic_bundle": True,
            }
            for candidate in ranked_task_candidates
        ]
        attempt_1 = ranked[0]["grid"] if ranked else None
        attempt_2 = ranked[1]["grid"] if len(ranked) > 1 else None
        clean = bool(view_audits) and all(
            bool(audit.get("protocol_clean")) for audit in view_audits.values()
        )
        representative_records = [
            per_view[view][test_index]
            for view in views
            if test_index in per_view.get(view, {})
        ]

        def combined_source(field: str, query_index: int = test_index) -> str:
            sections = []
            for view in views:
                record = per_view.get(view, {}).get(query_index)
                source = record.get(field) if record else None
                if source:
                    sections.append(f"# AIRV view: {view}\n{source}")
            return "\n\n".join(sections)

        attempted_blocked = []
        successful_forbidden = []
        protected_mutations = []
        view_preflights: dict[str, Any] = {}
        for view, audit in view_audits.items():
            for value in audit.get("attempted_but_blocked") or []:
                attempted_blocked.append({**value, "airv_view": view})
            for value in audit.get("successful_forbidden_execution") or []:
                successful_forbidden.append({**value, "airv_view": view})
            for key in ("protected_input_mutations", "protected_fixture_mutations"):
                for value in audit.get(key) or []:
                    protected_mutations.append(
                        {"airv_view": view, "mutation_type": key, "value": value}
                    )
            if isinstance(audit.get("workspace_preflight"), dict):
                view_preflights[view] = audit["workspace_preflight"]
        workspace_preflight = {
            "passed": len(view_preflights) == len(views)
            and all(bool(row.get("passed")) for row in view_preflights.values()),
            "airv_view_preflights": view_preflights,
            "stale_artifacts_present": any(
                bool(row.get("stale_artifacts_present"))
                for row in view_preflights.values()
            ),
            "symlinks_present": any(
                bool(row.get("symlinks_present")) for row in view_preflights.values()
            ),
            "test_solution_keys_present": any(
                bool(row.get("test_solution_keys_present"))
                for row in view_preflights.values()
            ),
            "label_free_test_projection": len(view_preflights) == len(views)
            and all(
                bool(row.get("label_free_test_projection"))
                for row in view_preflights.values()
            ),
        }
        host_execution_feedback = []
        for view in views:
            record = per_view.get(view, {}).get(test_index)
            for value in (record or {}).get("host_execution_feedback") or []:
                host_execution_feedback.append(
                    {
                        **value,
                        "stage": f"airv:{view}:{value.get('stage', 'execution')}",
                        "label": f"AIRV {view} · {value.get('label', 'Host execution')}",
                    }
                )
        records.append(
            {
                "task_id": task_id,
                "task_group_id": task_id,
                "test_index": test_index,
                "attempt_1": attempt_1,
                "attempt_2": attempt_2,
                "attempt_1_source": "airv_vote" if attempt_1 is not None else None,
                "attempt_2_source": "airv_runner_up" if attempt_2 is not None else None,
                "gold": gold,
                "top1_correct": attempt_1 == gold,
                "top2_correct": attempt_1 == gold or attempt_2 == gold,
                "airv_ranked_candidates": ranked,
                "airv_views": views,
                "seconds": (
                    task_wall_seconds
                    if task_wall_seconds is not None
                    else round(sum(view_seconds), 2)
                ),
                "airv_wall_seconds": task_wall_seconds,
                "airv_sum_view_seconds": round(sum(view_seconds), 2),
                "runtime_recovery_ran": any(
                    bool(record.get("runtime_recovery_ran"))
                    for record in representative_records
                ),
                "training_ok_final": bool(representative_records)
                and all(bool(record.get("training_ok_final")) for record in representative_records),
                "solver_source_initial": combined_source("solver_source_initial"),
                "solver_source_final": combined_source("solver_source_final"),
                "host_execution_feedback": host_execution_feedback,
                "final_candidate_generation": {
                    "airv_views": {
                        view: (per_view.get(view, {}).get(test_index) or {}).get(
                            "final_candidate_generation"
                        )
                        for view in views
                    }
                },
                "stages": combined_stages,
                "audit": {
                    "protocol_clean": clean,
                    "task_grouped": True,
                    "shared_solver_across_test_inputs": True,
                    "airv_separate_transformed_rollouts": True,
                    "airv_host_inverse_transform": True,
                    "view_audits": view_audits,
                    "workspace_preflight": workspace_preflight,
                    "attempted_but_blocked": attempted_blocked,
                    "successful_forbidden_execution": successful_forbidden,
                    "protected_fixture_mutations": protected_mutations,
                },
                "settings": {
                    "model_id": next(
                        (
                            record.get("settings", {}).get("model_id")
                            for rows in per_view.values()
                            for record in rows.values()
                            if record.get("settings")
                        ),
                        None,
                    ),
                    "airv_views": views,
                },
            }
        )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--views", default="identity,rot90,vmirror")
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8085")
    parser.add_argument("--model-id", default="qwen3.8-27b-ud-q4-k-xl")
    parser.add_argument(
        "--opencode-variant",
        default="xhigh",
        help="Provider-specific OpenCode reasoning variant forwarded to every AIRV view.",
    )
    parser.add_argument("--context-size", type=int, default=65536)
    parser.add_argument("--output-limit", type=int, default=32768)
    parser.add_argument("--stage-timeout", type=float, default=1800)
    parser.add_argument("--recovery-timeout", type=float, default=600)
    parser.add_argument("--final-candidate-timeout", type=float, default=600)
    parser.add_argument("--direct-output-limit", type=int, default=8192)
    parser.add_argument("--direct-candidate-output-limit", type=int, default=12288)
    parser.add_argument("--final-candidate-reasoning-budget", type=int, default=2048)
    parser.add_argument("--view-concurrency", type=int, default=1)
    parser.add_argument("--job-timeout", type=float, default=3600)
    parser.add_argument("--sandbox-network-mode", choices=("isolated", "landlock", "proot"), default="isolated")
    parser.add_argument("--opencode-bin", default=str(Path.home() / ".opencode/bin/opencode"))
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    parser.add_argument("--proot-bin", default="/usr/bin/proot")
    parser.add_argument("--proot-lib-dir", default="")
    parser.add_argument("--sandbox-python-bin", default="")
    parser.add_argument("--sandbox-python-prefix", default="")
    parser.add_argument("--proot-allow-bash", action="store_true")
    parser.add_argument("--solver-tool-first", action="store_true")
    parser.add_argument(
        "--structured-synthesis-prompt",
        "--arc2-agent-skill",
        dest="structured_synthesis_prompt",
        action="store_true",
        help=(
            "Inject the versioned ARC-2 executable-induction skill into every "
            "whole-task OpenCode rollout."
        ),
    )
    parser.add_argument("--raw-tool-recovery-rounds", type=int, default=4)
    parser.add_argument("--stop-on-training-pass", action="store_true")
    parser.add_argument(
        "--prompt-only-test-inputs",
        action="store_true",
        help=(
            "Keep transformed test inputs out of executable workspaces and "
            "apply the committed solver host-side after the agent exits."
        ),
    )
    parser.add_argument(
        "--allow-no-identity",
        action="store_true",
        help=(
            "Allow a rotation-only recovery pass. Candidates are still "
            "inverse-transformed, but no within-run consensus is claimed."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _STOP_REQUESTED.clear()
    args.opencode_variant = str(args.opencode_variant).strip()
    if not args.opencode_variant:
        raise SystemExit("--opencode-variant must be non-empty")
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    task_ids = _task_ids(args.task_ids, challenges)
    views = _views(args.views, require_identity=not args.allow_no_identity)
    for task_id in task_ids:
        if len(challenges[task_id].get("test", [])) != len(solutions.get(task_id, [])):
            raise SystemExit(f"challenge/solution query mismatch: {task_id}")
    args.run_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    payloads: dict[str, dict[str, dict[str, Any]]] = {task_id: {} for task_id in task_ids}
    jobs = [(task_id, view) for task_id in task_ids for view in views]
    executor = ThreadPoolExecutor(max_workers=max(1, args.view_concurrency))
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def handle_sigterm(_signum: int, _frame: Any) -> None:
        _terminate_active_processes()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, handle_sigterm)
    futures: dict[Any, tuple[str, str]] = {}
    try:
        for task_id, view in jobs:
            future = executor.submit(
                _run_view_job,
                args,
                task_id=task_id,
                view=view,
                task=challenges[task_id],
                solutions=solutions[task_id],
            )
            futures[future] = (task_id, view)
        for future in as_completed(futures):
            task_id, view = futures[future]
            try:
                payloads[task_id][view] = future.result()
            except Exception as exc:  # preserve other clean AIRV views
                payloads[task_id][view] = {
                    "summary": {"protocol_clean": False},
                    "records": [],
                    "driver_error": f"{type(exc).__name__}: {exc}",
                }
            completed_task_ids = [
                completed_task_id
                for completed_task_id in task_ids
                if len(payloads[completed_task_id]) == len(views)
            ]
            completed_records = [
                record
                for completed_task_id in completed_task_ids
                for record in aggregate_task(
                    completed_task_id,
                    challenges[completed_task_id],
                    solutions[completed_task_id],
                    views,
                    payloads[completed_task_id],
                )
            ]
            checkpoint_top1, checkpoint_top2 = official_points(completed_records)
            checkpoint = {
                "format_version": 1,
                "protocol": "opencode-true-task-airv-v1",
                "completed_view_jobs": sum(len(rows) for rows in payloads.values()),
                "planned_view_jobs": len(jobs),
                "completed_task_ids": completed_task_ids,
                "planned_task_ids": task_ids,
                "records": completed_records,
                "summary": {
                    "tasks_completed": len(completed_task_ids),
                    "tasks_planned": len(task_ids),
                    "queries_completed": len(completed_records),
                    "top1_points_completed": checkpoint_top1,
                    "top2_points_completed": checkpoint_top2,
                    "protocol_clean": bool(completed_records)
                    and all(
                        bool((record.get("audit") or {}).get("protocol_clean"))
                        for record in completed_records
                    ),
                },
                "view_payloads": payloads,
            }
            _atomic_json(args.output.with_suffix(".checkpoint.json"), checkpoint)
    except KeyboardInterrupt:
        _terminate_active_processes()
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        executor.shutdown(wait=True, cancel_futures=True)

    records = [
        record
        for task_id in task_ids
        for record in aggregate_task(
            task_id,
            challenges[task_id],
            solutions[task_id],
            views,
            payloads[task_id],
        )
    ]
    top1_points, top2_points = official_points(records)
    summary = {
        "protocol": "opencode-true-task-airv-v1",
        "task_ids": task_ids,
        "views": views,
        "tasks": len(task_ids),
        "queries": len(records),
        "top1_points": top1_points,
        "top2_points": top2_points,
        "official_task_macro_top1": top1_points / len(task_ids),
        "official_task_macro_top2": top2_points / len(task_ids),
        "query_top1": sum(bool(record["top1_correct"]) for record in records),
        "query_top2": sum(bool(record["top2_correct"]) for record in records),
        "protocol_clean": all(bool(record["audit"]["protocol_clean"]) for record in records),
        "elapsed_s": round(time.time() - started, 2),
        "finished_unix": time.time(),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "context_size": args.context_size,
        "output_limit": args.output_limit,
        "stage_timeout": args.stage_timeout,
        "view_concurrency": args.view_concurrency,
        "sandbox_network_mode": args.sandbox_network_mode,
        "prompt_only_test_inputs": bool(args.prompt_only_test_inputs),
        "identity_view_required": not bool(args.allow_no_identity),
    }
    _atomic_json(args.output, {"summary": summary, "records": records, "view_payloads": payloads})
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
