#!/usr/bin/env python3
"""Verify and execute unpublished OpenCode solver snapshots after a sealed run.

This tool never mutates the run's submission or records.  It emits a separate,
explicitly post-run diagnostic so reused scratch work cannot be mistaken for a
fresh single-clock result.  Only immutable host fixtures are used for training
verification; query inputs come from the frozen challenge bundle and query
answers are never loaded.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
import sys

for entry in (ROOT, SCRIPTS):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import audit_opencode_solver_legitimacy_20260919 as legitimacy  # noqa: E402
import eval_opencode_precommit_reconcile_arc2 as protocol  # noqa: E402


PROTECTED_FILES = (
    "README.md",
    "arc_data.json",
    "arc_rlm_support.py",
    "arc_training_repl.py",
    "autonomous-artifact-contract.txt",
    "opencode.json",
    "rlm_config.json",
    "tests.py",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def completed_task_ids(records_payload: Any) -> set[str]:
    rows = records_payload.get("records", []) if isinstance(records_payload, dict) else records_payload
    if not isinstance(rows, list):
        raise ValueError("records payload has no list of records")
    return {
        str(row["task_id"])
        for row in rows
        if isinstance(row, dict) and row.get("task_id") is not None
    }


def fixture_for_task(fixture_root: Path, task: dict[str, Any]) -> Path:
    matches = []
    expected_train = task.get("train")
    for fixture in sorted(fixture_root.iterdir()):
        arc_data = fixture / "arc_data.json"
        if not fixture.is_dir() or not arc_data.is_file():
            continue
        try:
            if read_json(arc_data).get("train") == expected_train:
                matches.append(fixture)
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
    if len(matches) != 1:
        raise ValueError(f"expected one immutable fixture match, found {len(matches)}")
    return matches[0]


def salvage_one(
    task_id: str,
    task: dict[str, Any],
    scratch: Path,
    fixture_root: Path,
    *,
    bwrap_bin: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    started = time.time()
    source_path = scratch / "solver.py"
    if not source_path.is_file():
        return {"task_id": task_id, "status": "missing_solver"}
    source_bytes = source_path.read_bytes()
    source = source_bytes.decode("utf-8", "replace")
    source_audit = legitimacy.audit_source(task_id, source, task)
    try:
        fixture = fixture_for_task(fixture_root, task)
    except ValueError as error:
        return {
            "task_id": task_id,
            "status": "fixture_error",
            "error": str(error),
            "source_audit": source_audit,
        }
    with tempfile.TemporaryDirectory(prefix=f"arc-salvage-{task_id}-") as temporary:
        workspace = Path(temporary)
        for name in PROTECTED_FILES:
            candidate = fixture / name
            if candidate.is_file():
                shutil.copy2(candidate, workspace / name)
        (workspace / "solver.py").write_bytes(source_bytes)
        try:
            result = protocol.execute_task_solver(
                workspace,
                bwrap_bin=bwrap_bin,
                sandbox=True,
                sandbox_network_mode="isolated",
                test_inputs=[item["input"] for item in task.get("test", [])],
                timeout_s=timeout_seconds,
            )
        except Exception as error:  # preserve every failure as evidence
            result = {
                "training_ok": False,
                "candidates": None,
                "error": f"{type(error).__name__}: {error}",
            }
    legitimacy_ok = bool(source_audit.get("legitimacy_gate_passed"))
    training_ok = result.get("training_ok") is True
    candidates = result.get("candidates") if training_ok and legitimacy_ok else None
    return {
        "task_id": task_id,
        "status": "salvaged" if candidates is not None else "rejected",
        "source_path": str(source_path),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_bytes": len(source_bytes),
        "fixture": str(fixture),
        "training_ok": training_ok,
        "legitimacy_ok": legitimacy_ok,
        "candidates": candidates,
        "error": result.get("error"),
        "source_audit": source_audit,
        "elapsed_seconds": round(time.time() - started, 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument(
        "--allow-live-run",
        action="store_true",
        help="Permit a diagnostic snapshot before TERMINAL; never alters sealed artifacts.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_root = args.run_root.resolve()
    if not args.allow_live_run and not (run_root / "TERMINAL").is_file():
        raise SystemExit("refusing post-run salvage before the run has a TERMINAL marker")
    pilot = run_root / "text" / "pilot"
    challenges_path = run_root / "bundle" / "challenges.json"
    records_path = pilot / "records.json"
    fixture_root = pilot / "scratch" / ".arc-host-fixtures"
    for required in (challenges_path, records_path, fixture_root):
        if not required.exists():
            raise SystemExit(f"missing required run artifact: {required}")
    challenges = read_json(challenges_path)
    completed = completed_task_ids(read_json(records_path))
    jobs = []
    for scratch in sorted((pilot / "scratch").glob("scratch_*")):
        task_id = scratch.name.removeprefix("scratch_")
        if task_id in completed or task_id not in challenges:
            continue
        jobs.append((task_id, challenges[task_id], scratch))
    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [
            executor.submit(
                salvage_one,
                task_id,
                task,
                scratch,
                fixture_root,
                bwrap_bin=args.bwrap_bin,
                timeout_seconds=args.timeout_seconds,
            )
            for task_id, task, scratch in jobs
        ]
        rows = [future.result() for future in futures]
    rows.sort(key=lambda row: row["task_id"])
    payload = {
        "schema": "opencode-postrun-scratch-salvage-v1",
        "run_id": run_root.name,
        "classification": "postrun_reused_artifact_diagnostic_excluded_from_fresh_leaderboard",
        "run_terminal_at_start": (run_root / "TERMINAL").is_file(),
        "observed_unix": time.time(),
        "elapsed_seconds": round(time.time() - started, 3),
        "completed_task_count_before_salvage": len(completed),
        "unpublished_solver_count": len(rows),
        "training_verified_count": sum(row.get("training_ok") is True for row in rows),
        "legitimacy_passed_count": sum(row.get("legitimacy_ok") is True for row in rows),
        "salvaged_task_count": sum(row.get("status") == "salvaged" for row in rows),
        "rows": rows,
        "limitations": [
            "This diagnostic is not part of the sealed source run and is excluded from fresh-run leaderboards.",
            "A promoted policy must perform the same verification and execution inside its startup-to-cleanup clock.",
            "Training-perfect and structurally clean programs can still fail to generalize to test inputs.",
        ],
    }
    write_json(args.output, payload)
    print(json.dumps({key: payload[key] for key in (
        "run_id", "elapsed_seconds", "unpublished_solver_count",
        "training_verified_count", "salvaged_task_count",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
