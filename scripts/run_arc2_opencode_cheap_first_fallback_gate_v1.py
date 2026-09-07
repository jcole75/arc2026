#!/usr/bin/env python3
"""Run a label-safe cheap-first OpenCode gate with a fresh xhigh fallback.

Each task begins with the two smallest serialized training pairs and every test
input (without outputs).  The cheap stage gets a small low-reasoning budget.
Its candidate is privately verified against *all* training pairs.  An all-pair
pass is accepted immediately; every failure discards the partial conversation
and workspace and starts the ordinary full-context xhigh solver from scratch.

Solutions are opened only after every model request and host-side execution is
complete.  This makes the policy a deployable router rather than another long
successive-revision arm.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_opencode_precommit_reconcile_arc2 as protocol  # noqa: E402
from run_arc2_opencode_stateful_reveal_gate_v1 import (  # noqa: E402
    atomic_json,
    execute_with_full_fixture,
    initial_reveal,
    make_full_host_fixture,
    protocol_namespace,
    require_stage_success,
    seed_model_workspace,
    sha256_file,
)
from src.modules import opencode_arc_runner as harness  # noqa: E402


FORMAT_VERSION = "arc2-opencode-cheap-first-fallback-gate-v1"
DEFAULT_TASK_IDS = "2d0172a1,8f215267,4c416de3,581f7754"


def _stage_args(
    args: argparse.Namespace, *, context_size: int, output_limit: int
) -> argparse.Namespace:
    values = vars(args).copy()
    values["context_size"] = context_size
    values["output_limit"] = output_limit
    return argparse.Namespace(**values)


def cheap_prompt(task: dict[str, Any], revealed: tuple[int, ...], args: argparse.Namespace) -> str:
    visible = {
        "train": [task["train"][index] for index in revealed],
        "test": [{"input": row["input"]} for row in task["test"]],
    }
    return (
        protocol.solver_prompt(protocol.CODE_ONLY_PROMPT, args)
        + "\n\nCHEAP-FIRST ROUTER STAGE: exactly two small training pairs are visible. "
        "Implement the simplest general transform(grid) consistent with both in solver.py, "
        "run python3 tests.py, and stop. Do not wait for more examples or produce an "
        "explanation. A private host verifier will either accept the program or discard this "
        "entire attempt and run a fresh full-context solver. Test inputs are message-only and "
        "must never be copied into files or executed.\n\nVISIBLE_TASK_JSON="
        + json.dumps(visible, separators=(",", ":"))
    )


def fallback_prompt(task: dict[str, Any], args: argparse.Namespace) -> str:
    return (
        protocol.solver_prompt(protocol.CODE_ONLY_PROMPT, args)
        + "\n\nFRESH FULL-CONTEXT FALLBACK: infer and training-verify one shared solver. "
        "This is a new session; do not assume any prior candidate or feedback. Test inputs "
        "are visible only in this message and must never be copied or executed.\n\n"
        + harness.build_task_user_prompt(task)
    )


def _usage(stage: dict[str, Any]) -> dict[str, int]:
    usage = ((stage.get("model_result") or {}).get("usage") or {})
    return {
        key: int(usage.get(key) or 0)
        for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens", "steps")
    }


def _sum_usage(stages: list[dict[str, Any]]) -> dict[str, int]:
    rows = [_usage(stage) for stage in stages]
    return {key: sum(row[key] for row in rows) for key in rows[0]}


def run_policy(
    task_id: str,
    task: dict[str, Any],
    root: Path,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.time()
    task_root = root / "cheap_first_fallback" / task_id
    revealed = initial_reveal(task, count=2)
    cheap_args = _stage_args(
        args,
        context_size=args.cheap_context_size,
        output_limit=args.cheap_output_limit,
    )
    cheap_workspace = task_root / "cheap_workspace"
    seed_model_workspace(cheap_workspace, task, revealed, args=cheap_args, initial=True)
    full_fixture = make_full_host_fixture(task_root, task, args=args)
    cheap_stage = protocol.run_stage(
        cheap_workspace,
        name="cheap_low_two_pair",
        prompt=cheap_prompt(task, revealed, cheap_args),
        session_id=None,
        stop_path=cheap_workspace / "solver_done.json",
        args=cheap_args,
        timeout_s=args.cheap_timeout,
        host_fixture=full_fixture,
        stop_on_training_pass=True,
        variant=args.cheap_variant,
        max_agent_steps_override=args.cheap_steps,
        max_unmodified_solver_steps_override=0,
    )
    require_stage_success(cheap_stage)
    cheap_source = harness.load_solver_source(cheap_workspace)
    cheap_training = execute_with_full_fixture(
        task_root,
        cheap_workspace,
        cheap_source,
        full_fixture,
        args=args,
        test_inputs=[],
        name="host_cheap_training",
    )

    stages = [cheap_stage]
    fallback_needed = not bool(cheap_training.get("training_ok"))
    fallback_used = fallback_needed and not args.cheap_only
    final_workspace = cheap_workspace
    final_source = cheap_source
    fallback_stage: dict[str, Any] | None = None
    if fallback_used:
        # Deliberately start from an empty, independently seeded workspace and a
        # new OpenCode session.  No failed candidate or private verifier detail
        # crosses the routing boundary.
        fallback_workspace = task_root / "fallback_workspace"
        seed_model_workspace(
            fallback_workspace,
            task,
            tuple(range(len(task["train"]))),
            args=args,
            initial=True,
        )
        fallback_stage = protocol.run_stage(
            fallback_workspace,
            name="fresh_full_xhigh",
            prompt=fallback_prompt(task, args),
            session_id=None,
            stop_path=fallback_workspace / "solver_done.json",
            args=args,
            timeout_s=args.fallback_timeout,
            host_fixture=full_fixture,
            stop_on_training_pass=True,
            variant=args.fallback_variant,
            max_agent_steps_override=len(task["train"]) * args.fallback_steps_per_pair,
            max_unmodified_solver_steps_override=0,
        )
        require_stage_success(fallback_stage)
        stages.append(fallback_stage)
        final_workspace = fallback_workspace
        final_source = harness.load_solver_source(fallback_workspace)

    execution = execute_with_full_fixture(
        task_root,
        final_workspace,
        final_source,
        full_fixture,
        args=args,
        test_inputs=[row["input"] for row in task["test"]],
        name="host_final",
    )
    return {
        "arm": "cheap_first_fallback",
        "task_id": task_id,
        "seconds": time.time() - started,
        "initial_revealed_indices": list(revealed),
        "cheap_training_ok": bool(cheap_training.get("training_ok")),
        "cheap_solver_sha256": hashlib.sha256(cheap_source.encode()).hexdigest(),
        "cheap_only": bool(args.cheap_only),
        "fallback_needed": fallback_needed,
        "fallback_used": fallback_used,
        "fallback_stage_present": fallback_stage is not None,
        "final_solver_sha256": hashlib.sha256(final_source.encode()).hexdigest(),
        "final_training_ok": bool(execution.get("training_ok")),
        "candidates": execution.get("candidates"),
        "execution_error": execution.get("error"),
        "stages": stages,
        "usage": _sum_usage(stages),
    }


def score_rows(
    rows: list[dict[str, Any]], task_ids: list[str], solutions: dict[str, Any]
) -> dict[str, Any]:
    points = 0.0
    hits = 0
    queries = 0
    exact: list[str] = []
    for task_id in task_ids:
        row = next(item for item in rows if item["task_id"] == task_id)
        candidates = row.get("candidates") or []
        gold = solutions[task_id]
        matched = [
            index < len(candidates) and candidates[index] == target
            for index, target in enumerate(gold)
        ]
        row["offline_query_exact"] = matched
        task_hits = sum(matched)
        hits += task_hits
        queries += len(gold)
        points += task_hits / len(gold)
        if task_hits == len(gold):
            exact.append(task_id)
    seconds = sum(float(row["seconds"]) for row in rows)
    usage_keys = next(iter(rows))["usage"].keys()
    return {
        "official_top1_points": points,
        "official_top2_points": points,
        "exact_tasks": len(exact),
        "exact_task_ids": exact,
        "query_hits": hits,
        "query_count": queries,
        "task_seconds_sum": seconds,
        "points_per_task_hour": points / (seconds / 3600) if seconds else 0.0,
        "cheap_accepts": sum(bool(row["cheap_training_ok"]) for row in rows),
        "fallback_tasks": sum(bool(row["fallback_used"]) for row in rows),
        "usage": {key: sum(row["usage"][key] for row in rows) for key in usage_keys},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--task-ids", default=DEFAULT_TASK_IDS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model-id", default="qwen38-nvfp4")
    parser.add_argument("--opencode-bin", default=str(Path.home() / ".opencode/bin/opencode"))
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    parser.add_argument("--context-size", type=int, default=65536)
    parser.add_argument("--output-limit", type=int, default=32768)
    parser.add_argument("--cheap-context-size", type=int, default=16384)
    parser.add_argument("--cheap-output-limit", type=int, default=8192)
    parser.add_argument("--cheap-variant", default="low")
    parser.add_argument("--cheap-timeout", type=float, default=180)
    parser.add_argument("--cheap-steps", type=int, default=2)
    parser.add_argument("--fallback-variant", default="xhigh")
    parser.add_argument("--fallback-timeout", type=float, default=1200)
    parser.add_argument("--fallback-steps-per-pair", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--cheap-only",
        action="store_true",
        help="Configuration smoke: score the cheap candidate without launching fallback.",
    )
    return parser.parse_args()


def main() -> int:
    raw_args = parse_args()
    # Satisfy the shared isolated OpenCode protocol namespace while keeping the
    # router-specific budgets explicit in the frozen plan.
    raw_args.opencode_variant = raw_args.fallback_variant
    raw_args.total_timeout = raw_args.fallback_timeout
    raw_args.steps_per_reveal = raw_args.fallback_steps_per_pair
    raw_args.initial_reveal_pairs = 2
    raw_args.disable_probe_prediction = True
    args = protocol_namespace(raw_args)
    task_ids = [item.strip() for item in args.task_ids.split(",") if item.strip()]
    if not 1 <= len(task_ids) <= 4 or len(set(task_ids)) != len(task_ids):
        raise SystemExit("the bounded gate requires one to four distinct tasks")
    if min(
        args.cheap_context_size,
        args.cheap_output_limit,
        args.cheap_timeout,
        args.cheap_steps,
        args.fallback_timeout,
        args.fallback_steps_per_pair,
        args.concurrency,
    ) <= 0:
        raise SystemExit("all budgets and concurrency must be positive")
    if args.cheap_output_limit >= args.cheap_context_size:
        raise SystemExit("cheap output limit must be smaller than cheap context")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    challenges = json.loads(args.challenges.read_text())
    tasks = {task_id: challenges[task_id] for task_id in task_ids}
    for task_id, task in tasks.items():
        if len(task.get("train") or []) < 3:
            raise ValueError(f"{task_id}: requires at least three training pairs")
        if any(set(row) != {"input"} for row in task.get("test") or []):
            raise ValueError(f"{task_id}: challenge contains a test label")
    plan = {
        "format_version": FORMAT_VERSION,
        "status": "generation_started",
        "task_ids": task_ids,
        "panel_role": "historically discriminative mechanism gate; not an unbiased holdout",
        "challenge_sha256": sha256_file(args.challenges),
        "solution_path_opened_during_generation": False,
        "settings": {
            "model": args.model_id,
            "initial_pairs": 2,
            "pair_order": "visible serialized size then original index",
            "cheap_variant": args.cheap_variant,
            "cheap_context_size": args.cheap_context_size,
            "cheap_output_limit": args.cheap_output_limit,
            "cheap_timeout": args.cheap_timeout,
            "cheap_steps": args.cheap_steps,
            "fallback_variant": args.fallback_variant,
            "fallback_context_size": args.context_size,
            "fallback_output_limit": args.output_limit,
            "fallback_timeout": args.fallback_timeout,
            "fallback_steps_per_pair": args.fallback_steps_per_pair,
            "fresh_fallback_session_and_workspace": True,
            "cheap_only_configuration_smoke": bool(args.cheap_only),
            "concurrency": args.concurrency,
        },
        "historical_control": {
            "official_top2_points": 1.0,
            "exact_tasks": 1,
            "task_seconds_sum": 3432.6756155490875,
            "output_tokens": 365432,
            "source": "qwen38_opencode_two_pair_reveal_dev4_recovered_gh200b_20260901",
        },
        "started_unix": time.time(),
    }
    atomic_json(output / "plan.json", plan)
    started = time.time()
    with ThreadPoolExecutor(max_workers=min(args.concurrency, len(task_ids))) as pool:
        rows = list(
            pool.map(
                lambda task_id: run_policy(task_id, tasks[task_id], output, args=args),
                task_ids,
            )
        )
    generation_finished = time.time()
    with (output / "generation_attempts.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    atomic_json(
        output / "GENERATION_COMPLETE",
        {
            "tasks": len(rows),
            "wall_seconds": generation_finished - started,
            "solutions_opened_during_generation": False,
        },
    )
    solutions = json.loads(args.solutions.read_text())
    score = score_rows(rows, task_ids, solutions)
    control = plan["historical_control"]
    promotion = {
        "evaluated": not bool(args.cheap_only),
        "no_official_loss": score["official_top2_points"] >= control["official_top2_points"],
        "higher_points_per_task_hour": score["points_per_task_hour"]
        > control["official_top2_points"] / (control["task_seconds_sum"] / 3600),
        "at_least_one_cheap_accept": score["cheap_accepts"] >= 1,
        "zero_generation_label_access": True,
    }
    promotion["passed"] = (
        all(value for key, value in promotion.items() if key != "evaluated")
        if promotion["evaluated"]
        else None
    )
    summary = {
        **plan,
        "status": "COMPLETE",
        "generation_finished_unix": generation_finished,
        "generation_wall_seconds": generation_finished - started,
        "generation_used_test_labels": False,
        "host_test_execution_completed_before_solution_open": True,
        "offline_scoring_used_test_labels": True,
        "solution_sha256": sha256_file(args.solutions),
        "arm": score,
        "promotion": promotion,
    }
    atomic_json(output / "scored_attempts.json", rows)
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "COMPLETE", {"summary_sha256": sha256_file(output / "summary.json")})
    print(json.dumps({"arm": score, "promotion": promotion}, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
