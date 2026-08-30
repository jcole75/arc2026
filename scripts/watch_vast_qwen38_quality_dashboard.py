#!/usr/bin/env python3
"""Render a live, label-safe dashboard from a local Vast ARC checkpoint.

The evaluator writes only completed generation rollouts to its checkpoint and
does not open solution labels until the generation queue is finished.  This
watcher is a separate observer: it scores only those durable rollouts and
publishes a lower-bound dashboard without feeding labels back to the model.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from eval_qwen38_27b_arc2_holdout30_nested_airv import (  # noqa: E402
    vote_top2_predictions,
)
import qwen38_arc_session_report as session_report  # noqa: E402
import watch_arc_sandbox_dashboard as live_report  # noqa: E402
import watch_arc_taskgroup_dashboard as grouped_dashboard  # noqa: E402


DEFAULT_CHALLENGES = (
    ROOT
    / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
)
DEFAULT_SOLUTIONS = (
    ROOT
    / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
)


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(text)
            temporary = Path(handle.name)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def ssh_prefix(
    host: str,
    *,
    ssh_port: int | None = None,
    ssh_key: Path | None = None,
) -> list[str]:
    command = ["ssh", "-o", "BatchMode=yes"]
    if ssh_port is not None:
        command.extend(["-p", str(ssh_port)])
    if ssh_key is not None:
        command.extend(["-i", str(ssh_key)])
    command.append(host)
    return command


def load_json_source(
    path: Path,
    host: str,
    *,
    ssh_port: int | None = None,
    ssh_key: Path | None = None,
) -> dict[str, Any] | None:
    if host == "local":
        return load_json(path)
    completed = subprocess.run(
        [
            *ssh_prefix(host, ssh_port=ssh_port, ssh_key=ssh_key),
            "python3",
            "-",
            str(path),
        ],
        check=False,
        capture_output=True,
        input="import pathlib,sys; print(pathlib.Path(sys.argv[1]).read_text())\n",
        text=True,
        timeout=20,
    )
    if completed.returncode != 0:
        return None
    try:
        value = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def grids_equal(left: Any, right: Any) -> bool:
    return isinstance(left, list) and left == right


def checkpoint_records(
    checkpoint: dict[str, Any],
    solutions: dict[str, list[Any]],
    *,
    expected_views: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Convert durable per-view rollouts into query-level scored records."""
    views_by_query: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for view in checkpoint.get("rollouts") or []:
        if not isinstance(view, dict):
            continue
        task_id = str(view.get("task_id") or "")
        test_index = int(view.get("test_index") or 0)
        if task_id in solutions and 0 <= test_index < len(solutions[task_id]):
            views_by_query[task_id, test_index].append(view)

    records: list[dict[str, Any]] = []
    for (task_id, test_index), views in views_by_query.items():
        if expected_views is not None:
            observed_views = [str(view.get("view") or "") for view in views]
            if len(observed_views) != len(expected_views) or set(observed_views) != expected_views:
                # A durable per-view checkpoint is not yet a durable AIRV
                # query result. Wait for every preregistered view so the live
                # vote cannot change underneath the published score.
                continue
        # Preserve repeated inverse-projected candidates across independently
        # committed views: vote_top2_predictions must see their multiplicity.
        candidates: list[Any] = []
        for view in views:
            attempt_1 = view.get("canonical_att1")
            attempt_2 = view.get("canonical_att2")
            if isinstance(attempt_1, list):
                candidates.append(attempt_1)
            if isinstance(attempt_2, list) and attempt_2 != attempt_1:
                candidates.append(attempt_2)
        attempt_1, attempt_2, voting_info = vote_top2_predictions(candidates)
        gold = solutions[task_id][test_index]
        top1 = grids_equal(attempt_1, gold)
        top2 = top1 or grids_equal(attempt_2, gold)
        best = attempt_1 if top1 or not top2 else attempt_2
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for view in views:
            for name in usage:
                usage[name] += int((view.get("usage") or {}).get(name) or 0)
        representative = next((view for view in views if not view.get("error")), views[0])
        records.append(
            {
                "task_id": task_id,
                "test_index": test_index,
                "correct": top2,
                "top1_correct": top1,
                "top2_correct": top2,
                "attempt_1": attempt_1,
                "attempt_2": attempt_2,
                "pred": best,
                "gold": gold,
                "gold_shape": session_report.grid_shape(gold),
                "pred_shape": session_report.grid_shape(best),
                "seconds": round(sum(float(view.get("seconds") or 0) for view in views), 2),
                "error": representative.get("error"),
                "usage": usage,
                "content": representative.get("content", ""),
                "reasoning": representative.get("reasoning", ""),
                "prompt": representative.get("prompt", ""),
                "tool_trace": representative.get("tool_trace") or [],
                "airv_views": views,
                "voting_info": voting_info,
            }
        )
    return sorted(records, key=lambda item: (str(item["task_id"]), int(item["test_index"])))


def score_records(
    records: list[dict[str, Any]],
    task_ids: list[str],
    solutions: dict[str, list[Any]],
) -> dict[str, Any]:
    seen = {(str(row["task_id"]), int(row["test_index"])): row for row in records}
    expected_queries = sum(len(solutions[task_id]) for task_id in task_ids)
    completed_tasks: list[str] = []
    top1_points = 0.0
    top2_points = 0.0
    completed_top1_points = 0.0
    completed_top2_points = 0.0
    fully_solved_top1 = 0
    fully_solved_top2 = 0
    for task_id in task_ids:
        count = len(solutions[task_id])
        rows = [seen.get((task_id, index)) for index in range(count)]
        task_top1 = sum(bool(row and row.get("top1_correct")) for row in rows) / count
        task_top2 = sum(bool(row and row.get("top2_correct")) for row in rows) / count
        top1_points += task_top1
        top2_points += task_top2
        if all(row is not None for row in rows):
            completed_tasks.append(task_id)
            completed_top1_points += task_top1
            completed_top2_points += task_top2
            fully_solved_top1 += int(all(bool(row and row.get("top1_correct")) for row in rows))
            fully_solved_top2 += int(all(bool(row and row.get("top2_correct")) for row in rows))
    completed_count = len(completed_tasks)
    task_count = len(task_ids)
    return {
        "completed_queries": len(records),
        "expected_queries": expected_queries,
        "completed_tasks": completed_count,
        "expected_tasks": task_count,
        "completed_task_ids": completed_tasks,
        "query_top1": sum(bool(row.get("top1_correct")) for row in records),
        "query_top2": sum(bool(row.get("top2_correct")) for row in records),
        "official_top1_points": top1_points,
        "official_top2_points": top2_points,
        "official_task_macro_top1": top1_points / task_count if task_count else 0.0,
        "official_task_macro_top2": top2_points / task_count if task_count else 0.0,
        "completed_task_macro_top1": (
            completed_top1_points / completed_count if completed_count else 0.0
        ),
        "completed_task_macro_top2": (
            completed_top2_points / completed_count if completed_count else 0.0
        ),
        "fully_solved_tasks_top1": fully_solved_top1,
        "fully_solved_tasks_top2": fully_solved_top2,
        "errors": sum(bool(row.get("error")) for row in records),
    }


def active_task_ids(
    scratch_root: Path,
    *,
    completed_queries: set[tuple[str, int]],
    selected_task_ids: set[str],
) -> set[str]:
    """Return tasks with a started scratch workspace and an unfinished query."""
    active: set[str] = set()
    if not scratch_root.is_dir():
        return active
    pattern = re.compile(r"^scratch_([0-9a-f]+)_(\d+)_")
    for workspace in scratch_root.iterdir():
        match = pattern.match(workspace.name)
        if not workspace.is_dir() or match is None:
            continue
        task_id = match.group(1)
        query = (task_id, int(match.group(2)))
        if task_id in selected_task_ids and query not in completed_queries:
            active.add(task_id)
    return active


def remote_active_task_ids(
    host: str,
    scratch_root: Path,
    *,
    completed_queries: set[tuple[str, int]],
    selected_task_ids: set[str],
    ssh_port: int | None = None,
    ssh_key: Path | None = None,
) -> set[str]:
    completed = subprocess.run(
        [
            *ssh_prefix(host, ssh_port=ssh_port, ssh_key=ssh_key),
            "python3",
            "-",
            str(scratch_root),
        ],
        check=False,
        capture_output=True,
        input=(
            "import pathlib,sys\n"
            "root=pathlib.Path(sys.argv[1])\n"
            "print('\\n'.join(p.name for p in root.iterdir() if p.is_dir()) "
            "if root.is_dir() else '')\n"
        ),
        text=True,
        timeout=20,
    )
    if completed.returncode != 0:
        return set()
    pattern = re.compile(r"^scratch_([0-9a-f]+)_(\d+)_")
    active: set[str] = set()
    for name in completed.stdout.splitlines():
        match = pattern.match(name)
        if match is None:
            continue
        task_id = match.group(1)
        query = (task_id, int(match.group(2)))
        if task_id in selected_task_ids and query not in completed_queries:
            active.add(task_id)
    return active


def unit_state(  # noqa: PLR0912
    unit: str,
    *,
    final: bool,
    metrics_url: str,
    host: str = "local",
    unit_scope: str = "user",
    workload_process_match: str | None = None,
    ssh_port: int | None = None,
    ssh_key: Path | None = None,
) -> dict[str, Any]:
    systemctl = ["systemctl"]
    if unit_scope == "user":
        systemctl.append("--user")
    if unit == "none":
        completed = subprocess.CompletedProcess([], 0, "", "")
    else:
        command = [*systemctl, "show", unit, "--property=ActiveState,MainPID"]
        if host != "local":
            command = [
                *ssh_prefix(host, ssh_port=ssh_port, ssh_key=ssh_key),
                *command,
            ]
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
    values = {}
    for line in completed.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    pid = int(values.get("MainPID") or 0)
    wall_seconds = 0
    if pid:
        ps_command = ["ps", "-o", "etimes=", "-p", str(pid)]
        if host != "local":
            ps_command = [
                *ssh_prefix(host, ssh_port=ssh_port, ssh_key=ssh_key),
                *ps_command,
            ]
        ps = subprocess.run(
            ps_command,
            check=False,
            capture_output=True,
            text=True,
        )
        wall_text = ps.stdout.strip()
        if wall_text.isdigit():
            wall_seconds = int(wall_text)
    workload_active = False
    if workload_process_match:
        process_command = ["ps", "-eo", "etimes=,args="]
        if host != "local":
            process_command = [
                *ssh_prefix(host, ssh_port=ssh_port, ssh_key=ssh_key),
                *process_command,
            ]
        processes = subprocess.run(
            process_command,
            check=False,
            capture_output=True,
            text=True,
        )
        workload_wall = workload_wall_seconds(
            processes.stdout,
            workload_process_match,
        )
        if workload_wall is not None:
            wall_seconds = workload_wall
            workload_active = True
    state: dict[str, Any] = {
        "active": values.get("ActiveState") == "active" or workload_active,
        "workload_active": workload_active,
        "final": final,
        "wall_seconds": wall_seconds,
    }
    if host == "local":
        try:
            metrics_text = urlopen(metrics_url, timeout=5).read().decode("utf-8")
        except Exception:
            metrics_text = ""
    else:
        metrics = subprocess.run(
            [
                *ssh_prefix(host, ssh_port=ssh_port, ssh_key=ssh_key),
                "curl",
                "-fsS",
                "--max-time",
                "5",
                metrics_url,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        metrics_text = metrics.stdout if metrics.returncode == 0 else ""
    for metric, state_name in (
        ("vllm:num_requests_running", "vllm_running"),
        ("vllm:num_requests_waiting", "vllm_waiting"),
        ("vllm:num_preemptions_total", "vllm_preemptions"),
    ):
        match = re.search(rf"^{re.escape(metric)}(?:\{{[^\n]*\}})?\s+([0-9.eE+-]+)$", metrics_text, re.MULTILINE)
        if match:
            state[state_name] = float(match.group(1))
    return state


def workload_wall_seconds(process_listing: str, process_match: str) -> int | None:
    """Return the youngest matching workload's elapsed time.

    A chained systemd unit can spend hours waiting before ``runuser`` launches
    the actual evaluator. Both the wrapper and its Python child retain the
    evaluator command in ``ps`` output, so the youngest match is the workload
    clock rather than the transition clock.
    """
    matches: list[int] = []
    for line in process_listing.splitlines():
        fields = line.strip().split(maxsplit=1)
        if len(fields) != 2 or process_match not in fields[1]:
            continue
        if fields[0].isdigit():
            matches.append(int(fields[0]))
    return min(matches) if matches else None


def render_once(args: argparse.Namespace) -> dict[str, Any]:
    challenges = json.loads(args.challenges.read_text(encoding="utf-8"))
    solutions = json.loads(args.solutions.read_text(encoding="utf-8"))
    task_ids = [item.strip() for item in args.task_ids.split(",") if item.strip()]
    final_payload = load_json_source(
        args.final,
        args.host,
        ssh_port=args.ssh_port,
        ssh_key=args.ssh_key,
    )
    checkpoint_payload = load_json_source(
        args.checkpoint,
        args.host,
        ssh_port=args.ssh_port,
        ssh_key=args.ssh_key,
    )
    if final_payload is not None and isinstance(final_payload.get("records"), list):
        records = list(final_payload["records"])
        final = True
        source = args.final
        base_summary = dict(final_payload.get("summary") or {})
    elif checkpoint_payload is not None:
        expected_views = {
            item.strip() for item in (args.expected_views or "").split(",") if item.strip()
        }
        records = checkpoint_records(
            checkpoint_payload,
            solutions,
            expected_views=expected_views or None,
        )
        final = False
        source = args.checkpoint
        base_summary = {}
    else:
        # Publish a truthful 0/25 live card while the first two rollouts are
        # still running.  It will be replaced atomically after the first
        # committed checkpoint appears.
        records = []
        final = False
        source = args.checkpoint
        base_summary = {}

    metrics = score_records(records, task_ids, solutions)
    state = unit_state(
        args.unit,
        final=final,
        metrics_url=args.metrics_url,
        host=args.host,
        unit_scope=args.unit_scope,
        workload_process_match=args.workload_process_match,
        ssh_port=args.ssh_port,
        ssh_key=args.ssh_key,
    )
    completed_queries = {
        (str(record["task_id"]), int(record["test_index"])) for record in records
    }
    scratch_root = args.scratch_root or args.checkpoint.parent / "scratch"
    active_tasks: set[str] = set()
    if state.get("active") and not final:
        if args.host == "local":
            active_tasks = active_task_ids(
                scratch_root,
                completed_queries=completed_queries,
                selected_task_ids=set(task_ids),
            )
        else:
            active_tasks = remote_active_task_ids(
                args.host,
                scratch_root,
                completed_queries=completed_queries,
                selected_task_ids=set(task_ids),
                ssh_port=args.ssh_port,
                ssh_key=args.ssh_key,
            )
    if (
        state.get("active")
        and not state.get("workload_active")
        and not final
        and not records
        and not active_tasks
    ):
        # A chained systemd transition can be alive while it waits for the
        # preceding evaluator. Report the workload as queued until a task
        # workspace or durable rollout actually exists.
        state["transition_active"] = True
        state["active"] = False
        state["queued"] = True
        state["transition_wait_seconds"] = state.get("wall_seconds", 0)
        state["wall_seconds"] = 0
    elapsed = float(state.get("wall_seconds") or 0)
    hours = elapsed / 3600 if elapsed else 0.0
    if hours:
        metrics.update(
            {
                "fully_solved_tasks_top1_per_hour": metrics["fully_solved_tasks_top1"] / hours,
                "official_top1_points_per_hour": metrics["official_top1_points"] / hours,
                "completed_tasks_per_hour": metrics["completed_tasks"] / hours,
            }
        )
    summary = {
        **base_summary,
        **metrics,
        "model": args.model_label,
        "split": args.split_label,
        "task_ids": task_ids,
        "elapsed_s": elapsed,
        "parallel_workers": args.parallel_workers,
        "reasoning_effort": args.reasoning_effort,
        "thinking_token_budget": args.thinking_token_budget,
        "max_tokens": args.max_tokens,
        "defer_solutions_until_scoring": True,
    }
    payload = {"summary": summary, "records": records}
    session = session_report.build_session(
        payload,
        challenges=challenges,
        solutions=solutions,
        source=str(source),
    )
    updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    html = session_report.render_html(session)
    html = live_report.inject_live_summary(
        html,
        metrics=metrics,
        state=state,
        updated_at=updated_at,
        refresh_seconds=args.refresh,
    )
    if "AIRV" in args.split_label.upper():
        html = html.replace(
            "This is a single-rollout run; its program-view vote is not "
            "independent-rollout AIRV.",
            "This is independent-rollout AIRV: each rotated/reflected view is "
            "generated separately, inverse-projected to the canonical grid, "
            "then counted in the final vote.",
            1,
        )
    html = html.replace(
        '<a class="active" href="./">Original query-split run</a>\n'
        '    <a href="grouped.html">Grouped precommit + code + reconcile</a>',
        '<a href="runs.html">All experiment runs</a>\n'
        f'    <a class="active" href="#">{args.title}</a>',
        1,
    )
    atomic_write(args.output, html)
    index_payload = {
        "index_title": args.title,
        "metrics": metrics,
        "state": state,
        "updated_at": updated_at,
        "source": f"{args.host}:{source}" if args.host != "local" else str(source),
        "phase_counts": {
            "complete": metrics["completed_tasks"],
            "active": len(active_tasks),
            "queued": max(
                0,
                metrics["expected_tasks"] - metrics["completed_tasks"] - len(active_tasks),
            ),
        },
    }
    atomic_write(args.output.with_suffix(".json"), json.dumps(index_payload, indent=2))
    grouped_dashboard.update_run_index(args.output.parent)
    return {"metrics": metrics, "state": state, "updated_at": updated_at}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument(
        "--expected-views",
        help="Require one durable rollout for every listed view before scoring a checkpoint query.",
    )
    parser.add_argument("--unit", required=True)
    parser.add_argument("--host", default="local")
    parser.add_argument("--ssh-port", type=int)
    parser.add_argument("--ssh-key", type=Path)
    parser.add_argument("--unit-scope", choices=("user", "system"), default="user")
    parser.add_argument("--metrics-url", default="http://127.0.0.1:18000/metrics")
    parser.add_argument(
        "--workload-process-match",
        help="Use the youngest matching process for the experiment wall clock.",
    )
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path)
    parser.add_argument(
        "--model-label",
        default="Official Qwen3.8-27B-FP8 · TP2 · MTP K=1",
    )
    parser.add_argument(
        "--split-label",
        default="ARC-2 matched holdout15 · medium · identity · 65K/c2",
    )
    parser.add_argument(
        "--title",
        default="Vast 2xL4 · Qwen3.8-27B FP8 · TP2 + MTP1 · medium · 65K/c2",
    )
    parser.add_argument("--parallel-workers", type=int, default=2)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--thinking-token-budget", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--refresh", type=int, default=30)
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    while True:
        try:
            snapshot = render_once(args)
            print(json.dumps(snapshot, sort_keys=True), flush=True)
        except Exception as exc:
            print(f"dashboard update failed: {exc!r}", file=sys.stderr, flush=True)
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(max(5, args.refresh))


if __name__ == "__main__":
    raise SystemExit(main())
