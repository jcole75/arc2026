#!/usr/bin/env python3
"""Reconstruct the frozen control arm and audit the reveal-only recovery."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "modules"))

import run_arc2_opencode_stateful_reveal_gate_v1 as gate  # noqa: E402
from src.modules import opencode_arc_runner as harness  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_events(path: Path) -> list[dict[str, Any]]:
    events = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def execution_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        base_url="http://127.0.0.1:8000",
        model_id="qwen38-nvfp4",
        context_size=65536,
        output_limit=32768,
        bwrap_bin=args.bwrap_bin,
    )


def reconstruct_control_row(
    task_id: str,
    task: dict[str, Any],
    *,
    failed_root: Path,
    output: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    source_root = failed_root / "control" / task_id
    workspace = source_root / "workspace"
    event_path = workspace / ".sandbox" / "full_context.events.jsonl"
    stderr_path = workspace / ".sandbox" / "full_context.stderr.log"
    if not event_path.is_file() or not (workspace / "solver.py").is_file():
        raise FileNotFoundError(f"missing frozen control artifacts for {task_id}")
    events = load_events(event_path)
    if not events:
        raise RuntimeError(f"control {task_id} has no model events")
    stderr = stderr_path.read_text(errors="replace") if stderr_path.is_file() else ""
    timed_out = "opencode timed out after" in stderr
    final_source_path = source_root / "host_final" / "solver.py"
    source_path = final_source_path if final_source_path.is_file() else workspace / "solver.py"
    source = source_path.read_text()

    reexecution_root = output / "control_reexecution" / task_id
    run_args = execution_args(args)
    fixture = gate.make_full_host_fixture(reexecution_root, task, args=run_args)
    execution = gate.execute_with_full_fixture(
        reexecution_root,
        workspace,
        source,
        fixture,
        args=run_args,
        test_inputs=[row["input"] for row in task["test"]],
        name="host_final",
    )
    timestamps = [
        int(event["timestamp"]) / 1000
        for event in events
        if isinstance(event.get("timestamp"), int)
    ]
    if timed_out:
        seconds = 1200.0
    elif timestamps:
        seconds = max(0.0, source_path.stat().st_mtime - min(timestamps))
    else:
        seconds = 0.0
    usage = harness.extract_opencode_usage(events)
    session_id = next(
        (str(event["sessionID"]) for event in events if event.get("sessionID")),
        None,
    )
    stage = {
        "name": "full_context",
        "seconds": seconds,
        "session_id": session_id,
        "content": "",
        "tool_trace": harness.extract_opencode_tool_trace(events),
        "model_result": {
            "backend": "opencode",
            "returncode": -1 if timed_out else 0,
            "events": len(events),
            "timed_out": timed_out,
            "stopped_after_artifact": not timed_out,
            "stopped_after_step_cap": False,
            "stopped_after_unmodified_step_cap": False,
            "stop_reason": "task_budget_timeout" if timed_out else "training_artifact",
            "usage": usage,
            "event_log": str(event_path),
            "stderr_log": str(stderr_path),
            "sandboxed": True,
            "sandbox_network_mode": "isolated",
            "error": "task_budget_timeout" if timed_out else None,
        },
    }
    return {
        "arm": "full_context",
        "task_id": task_id,
        "seconds": seconds,
        "requests": 1,
        "rounds": 1,
        "early_stopped": not timed_out,
        "revealed_count": len(task["train"]),
        "stage": stage,
        "solver_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "training_ok": bool(execution.get("training_ok")),
        "candidates": execution.get("candidates"),
        "execution_error": execution.get("error"),
        "reconstructed_from_frozen_artifacts": True,
        "task_budget_exhausted": timed_out,
    }


def independently_reexecute_reveal(
    row: dict[str, Any],
    task: dict[str, Any],
    *,
    reveal_root: Path,
    output: Path,
    args: argparse.Namespace,
) -> None:
    task_id = str(row["task_id"])
    workspace = reveal_root / "stateful_reveal" / task_id / "workspace"
    source_path = reveal_root / "stateful_reveal" / task_id / "host_final" / "solver.py"
    if not source_path.is_file():
        source_path = workspace / "solver.py"
    source = source_path.read_text()
    reexecution_root = output / "reveal_reexecution" / task_id
    run_args = execution_args(args)
    fixture = gate.make_full_host_fixture(reexecution_root, task, args=run_args)
    execution = gate.execute_with_full_fixture(
        reexecution_root,
        workspace,
        source,
        fixture,
        args=run_args,
        test_inputs=[item["input"] for item in task["test"]],
        name="host_final",
    )
    if execution.get("candidates") != row.get("candidates"):
        raise RuntimeError(f"reveal candidate reexecution mismatch for {task_id}")
    if bool(execution.get("training_ok")) != bool(row.get("training_ok")):
        raise RuntimeError(f"reveal training reexecution mismatch for {task_id}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-root", type=Path, required=True)
    parser.add_argument("--reveal-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    args = parser.parse_args()

    failed_root = args.failed_root.resolve()
    reveal_root = args.reveal_root.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    if not (reveal_root / "COMPLETE").is_file():
        raise RuntimeError("reveal-only recovery is not terminal COMPLETE")
    output.mkdir(parents=True)

    reveal_summary = load_json(reveal_root / "summary.json")
    task_ids = list(reveal_summary["task_ids"])
    challenges = load_json(args.challenges)
    solutions = load_json(args.solutions)
    control_rows = [
        reconstruct_control_row(
            task_id,
            challenges[task_id],
            failed_root=failed_root,
            output=output,
            args=args,
        )
        for task_id in task_ids
    ]
    reveal_rows = load_jsonl(reveal_root / "generation_attempts.jsonl")
    if {(row["arm"], row["task_id"]) for row in reveal_rows} != {
        ("stateful_reveal", task_id) for task_id in task_ids
    }:
        raise RuntimeError("reveal row coverage mismatch")
    for row in reveal_rows:
        independently_reexecute_reveal(
            row,
            challenges[str(row["task_id"])],
            reveal_root=reveal_root,
            output=output,
            args=args,
        )

    rows = control_rows + reveal_rows
    with (output / "generation_attempts.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    scores = {
        arm: gate.score_arm(
            [row for row in rows if row["arm"] == arm], task_ids, solutions
        )
        for arm in ("full_context", "stateful_reveal")
    }
    for arm in scores:
        scores[arm]["task_budget_exhaustions"] = sum(
            bool(row.get("task_budget_exhausted"))
            or any(
                bool((stage.get("model_result") or {}).get("timed_out"))
                for stage in (
                    [row["stage"]]
                    if row["arm"] == "full_context"
                    else [item["stage"] for item in row["rounds"]]
                )
            )
            for row in rows
            if row["arm"] == arm
        )
    diagnostic = {
        "no_official_loss": (
            scores["stateful_reveal"]["official_top2_points"]
            >= scores["full_context"]["official_top2_points"]
        ),
        "higher_points_per_task_hour": (
            scores["stateful_reveal"]["points_per_task_hour"]
            > scores["full_context"]["points_per_task_hour"]
        ),
        "early_stop_before_all_pairs": (
            scores["stateful_reveal"]["early_stopped_tasks"] >= 1
        ),
        "fewer_output_tokens": (
            scores["stateful_reveal"]["usage"]["output_tokens"]
            < scores["full_context"]["usage"]["output_tokens"]
        ),
    }
    summary = {
        "format_version": "qwen38-two-pair-reveal-reconstructed-gate-v1",
        "status": "AUDITED_WITH_DECLARED_PROTOCOL_DEVIATION",
        "task_ids": task_ids,
        "arms": scores,
        "diagnostic_gate": {
            **diagnostic,
            "protocol_clean": False,
            "passed": False,
            "reason": (
                "frozen original control redundantly exposed unlabeled test inputs in "
                "reveal_state.json; no test labels were exposed, but a corrected matched "
                "confirmation is required before production promotion"
            ),
        },
        "label_safety": {
            "test_outputs_available_to_generation": False,
            "training_outputs_used_only_for_training_verification": True,
            "offline_test_scoring_after_generation": True,
            "original_control_test_inputs_redundantly_tool_readable": True,
            "recovery_reveal_test_inputs_message_only": True,
        },
        "provenance": {
            "failed_control_root": str(failed_root),
            "failed_control_plan_sha256": sha256_file(failed_root / "plan.json"),
            "reveal_root": str(reveal_root),
            "reveal_summary_sha256": sha256_file(reveal_root / "summary.json"),
            "challenges_sha256": sha256_file(args.challenges),
            "solutions_sha256": sha256_file(args.solutions),
            "finalizer_sha256": sha256_file(Path(__file__)),
        },
        "finished_unix": time.time(),
    }
    gate.atomic_json(output / "summary.json", summary)
    gate.atomic_json(
        output / "AUDIT_COMPLETE",
        {"status": summary["status"], "summary_sha256": sha256_file(output / "summary.json")},
    )
    files = sorted(path for path in output.rglob("*") if path.is_file())
    (output / "SHA256SUMS").write_text(
        "".join(
            f"{sha256_file(path)}  {path.relative_to(output)}\n"
            for path in files
            if path.name != "SHA256SUMS"
        )
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
