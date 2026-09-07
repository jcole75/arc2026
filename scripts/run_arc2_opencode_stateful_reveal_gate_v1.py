#!/usr/bin/env python3
"""Run a paired full-context vs stateful-reveal OpenCode ARC-2 gate.

The model-visible reveal arm starts with a configurable number of deterministic
training pairs and all test inputs without labels.  An optional probe mode can
also expose the next training input without its output, but the production
``--initial-reveal-pairs 2 --disable-probe-prediction`` gate hides the entire
next pair until private training verification fails.
Each bounded OpenCode segment resumes the same session and writable solver.
After a segment, a host-only fixture verifies the solver against every training
pair.  A complete training pass stops immediately; otherwise the controller
reveals exactly the next frozen training output and continues.  Test solutions
are opened only after every model request and host-only test execution finish.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "modules"))

import eval_opencode_precommit_reconcile_arc2 as protocol  # noqa: E402
from src.modules import opencode_arc_runner as harness  # noqa: E402
from src.modules.arc2_counterexample_reveal import (  # noqa: E402
    initial_reveal,
    model_visible_probe,
    next_probe_index,
)


FORMAT_VERSION = "arc2-opencode-stateful-reveal-gate-v1"
DEFAULT_TASK_IDS = "2d0172a1,8f215267,4c416de3,581f7754"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with open(handle, "w", encoding="utf-8") as output:
            Path(temporary).chmod(0o644)
            json.dump(value, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
        Path(temporary).replace(path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def checkpoint_row(root: Path, row: dict[str, Any]) -> dict[str, Any]:
    """Persist one task outcome before another concurrent task can fail."""
    atomic_json(
        root / "task_rows" / str(row["arm"]) / f"{row['task_id']}.json",
        row,
    )
    return row


def label_free_projection(
    task: dict[str, Any],
    revealed: tuple[int, ...],
    *,
    include_probe: bool = True,
) -> dict[str, Any]:
    visible = model_visible_probe(task, revealed)
    return {
        "train": visible["train"],
        "test": visible["test"],
        "probe": visible["probe"] if include_probe else None,
    }


def _partial_task(task: dict[str, Any], revealed: tuple[int, ...]) -> dict[str, Any]:
    projection = label_free_projection(task, revealed)
    return {"train": projection["train"], "test": projection["test"]}


def _tests_source() -> str:
    return protocol.TRAIN_ONLY_TESTS.replace("__ARC_ROOT__", str(ROOT))


def seed_model_workspace(
    scratch: Path,
    task: dict[str, Any],
    revealed: tuple[int, ...],
    *,
    args: argparse.Namespace,
    initial: bool,
) -> dict[str, Any]:
    """Publish only the current reveal projection into the agent workspace."""
    partial = _partial_task(task, revealed)
    if initial:
        harness.seed_task_code_workspace(
            partial,
            scratch,
            base_url=args.base_url,
            model_id=args.model_id,
            include_test_inputs=False,
        )
        protocol.set_workspace_phase(
            scratch,
            bash_allowed=True,
            edit_allowed=True,
            read_allowed=True,
            context_size=args.context_size,
            output_limit=args.output_limit,
            model_id=args.model_id,
        )
    else:
        data = {
            "train": [
                {"input": row["input"], "output": row["output"]}
                for row in partial["train"]
            ]
        }
        (scratch / "arc_data.json").write_text(json.dumps(data), encoding="utf-8")
        (scratch / "README.md").write_text(
            "# ARC stateful reveal workspace\n\n"
            "Preserve and revise the same transform(grid) hypothesis in solver.py.\n\n"
            + harness.build_training_user_prompt(partial)
            + "\n\nTest inputs remain model-message-only and must never be executed.\n",
            encoding="utf-8",
        )
    (scratch / "tests.py").write_text(_tests_source(), encoding="utf-8")
    projection = label_free_projection(
        task,
        revealed,
        include_probe=not bool(getattr(args, "disable_probe_prediction", False)),
    )
    # Test inputs are deliberately message-only. Keeping them out of every
    # workspace file makes the no-test-execution rule enforceable by the static
    # and sandbox audits while still letting the model reason about them in the
    # initial prompt.
    atomic_json(
        scratch / "reveal_state.json",
        {"train": projection["train"], "probe": projection["probe"]},
    )
    return projection


def make_full_host_fixture(
    task_root: Path,
    task: dict[str, Any],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    seed = task_root / "host_full_seed"
    harness.seed_task_code_workspace(
        task,
        seed,
        base_url=args.base_url,
        model_id=args.model_id,
        include_test_inputs=False,
    )
    (seed / "tests.py").write_text(_tests_source(), encoding="utf-8")
    protocol.set_workspace_phase(
        seed,
        bash_allowed=True,
        edit_allowed=True,
        read_allowed=True,
        context_size=args.context_size,
        output_limit=args.output_limit,
        model_id=args.model_id,
    )
    return protocol.create_agent_stage_host_fixture(seed, args)


def execute_with_full_fixture(
    task_root: Path,
    workspace: Path,
    solver_source: str,
    full_fixture: dict[str, Any],
    *,
    args: argparse.Namespace,
    test_inputs: list[Any],
    name: str,
) -> dict[str, Any]:
    execution = task_root / name
    if execution.exists():
        shutil.rmtree(execution)
    execution.mkdir(parents=True)
    shutil.copytree(
        workspace,
        execution,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(
            ".home",
            ".cache",
            ".local",
            ".sandbox",
            "README.md",
            "arc_data.json",
            "tests.py",
            "opencode.json",
            "reveal_state.json",
            "probe_prediction.json",
            "solver_done.json",
        ),
    )
    (execution / "solver.py").write_text(solver_source, encoding="utf-8")
    return protocol.execute_task_solver(
        execution,
        bwrap_bin=args.bwrap_bin,
        sandbox=True,
        sandbox_network_mode="isolated",
        host_fixture=full_fixture,
        test_inputs=test_inputs,
    )


def _probe_prediction(scratch: Path) -> Any:
    path = scratch / "probe_prediction.json"
    if not path.is_file() or path.is_symlink():
        return None
    with contextlib.suppress(OSError, json.JSONDecodeError):
        return json.loads(path.read_text())
    return None


def initial_reveal_prompt(
    task: dict[str, Any], revealed: tuple[int, ...], args: argparse.Namespace
) -> str:
    projection = label_free_projection(
        task,
        revealed,
        include_probe=not args.disable_probe_prediction,
    )
    reveal_instructions = (
        "First predict that board by writing only the predicted JSON grid to "
        "probe_prediction.json. Then immediately implement or revise one general "
        "transform(grid) in solver.py and run python3 tests.py."
        if not args.disable_probe_prediction
        else "Immediately implement one general transform(grid) in solver.py and run "
        "python3 tests.py. No part of the next training pair is visible until the "
        "private all-training verifier rejects the current solver."
    )
    prompt = (
        protocol.solver_prompt(protocol.CODE_ONLY_PROMPT, args)
        + "\n\nSTATEFUL SUCCESSIVE-REVEAL MODE: only the training pairs in README.md and "
        "arc_data.json are currently revealed. "
        + reveal_instructions
        + " Preserve this "
        "workspace and hypothesis across later reveal turns. The following test inputs are "
        "visible only in this message. Never copy them into files and never execute transform "
        "on them; the host applies the final solver after the session stops.\n\n"
        + harness.build_task_user_prompt(_partial_task(task, revealed))
    )
    if projection["probe"] is not None:
        prompt += "\n\nNEXT_TRAINING_PROBE_JSON=" + json.dumps(
            projection["probe"], separators=(",", ":")
        )
    return prompt


def continuation_prompt(
    task: dict[str, Any],
    revealed_index: int,
    next_index: int | None,
    *,
    probe_prediction_enabled: bool = True,
) -> str:
    payload = {
        "revealed_training_index": revealed_index,
        "true_output": task["train"][revealed_index]["output"],
        "next_probe": (
            None
            if next_index is None or not probe_prediction_enabled
            else {
                "training_index": next_index,
                "input": task["train"][next_index]["input"],
            }
        ),
    }
    if next_index is None:
        action = (
            "All training pairs are now revealed. Revise the same solver.py and run tests.py."
        )
    elif probe_prediction_enabled:
        action = (
            "Before revising solver.py, overwrite probe_prediction.json with only your predicted "
            "JSON output grid for next_probe. Then revise the same hypothesis and run tests.py."
        )
    else:
        action = "Revise the same solver.py using the newly revealed complete pair and run tests.py."
    return (
        "Continue the same OpenCode session and preserve useful work. The controller revealed "
        "the fixed next training output; it did not reveal hidden test information or private "
        "verifier details. Read the updated README.md, arc_data.json, and reveal_state.json. "
        + action
        + "\nREVEAL_DELTA_JSON="
        + json.dumps(payload, separators=(",", ":"))
    )


def protocol_namespace(args: argparse.Namespace) -> argparse.Namespace:
    values = vars(args).copy()
    values.update(
        {
            "stage_timeout": args.total_timeout,
            "opencode_sandbox": True,
            "sandbox_network_mode": "isolated",
            "proot_bin": "/usr/bin/proot",
            "proot_lib_dir": None,
            "sandbox_python_bin": None,
            "sandbox_python_prefix": None,
            "proot_allow_bash": False,
            "raw_tool_recovery_rounds": 4,
            "max_agent_steps": 0,
            "max_unmodified_solver_steps": 0,
            "context_compaction_threshold_chars": 0,
            "context_compaction_tail_chars": 0,
            "structured_synthesis_prompt": False,
            "solver_tool_first": True,
            "wikiskill_process_addendum_sha256": None,
        }
    )
    return argparse.Namespace(**values)


def run_control(
    task_id: str,
    task: dict[str, Any],
    root: Path,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.time()
    task_root = root / "control" / task_id
    scratch = task_root / "workspace"
    revealed = tuple(range(len(task["train"])))
    seed_model_workspace(scratch, task, revealed, args=args, initial=True)
    full_fixture = make_full_host_fixture(task_root, task, args=args)
    prompt = (
        protocol.solver_prompt(protocol.CODE_ONLY_PROMPT, args)
        + "\n\nFULL-CONTEXT CONTROL: infer and training-verify one shared solver. Test inputs "
        "are visible only in this message; never copy or execute them.\n\n"
        + harness.build_task_user_prompt(task)
    )
    stage = protocol.run_stage(
        scratch,
        name="full_context",
        prompt=prompt,
        session_id=None,
        stop_path=scratch / "solver_done.json",
        args=args,
        timeout_s=args.total_timeout,
        host_fixture=full_fixture,
        stop_on_training_pass=True,
        variant=args.opencode_variant,
        max_agent_steps_override=len(task["train"]) * args.steps_per_reveal,
        max_unmodified_solver_steps_override=0,
    )
    require_stage_success(stage)
    source = harness.load_solver_source(scratch)
    execution = execute_with_full_fixture(
        task_root,
        scratch,
        source,
        full_fixture,
        args=args,
        test_inputs=[row["input"] for row in task["test"]],
        name="host_final",
    )
    return checkpoint_row(root, {
        "arm": "full_context",
        "task_id": task_id,
        "seconds": time.time() - started,
        "requests": 1,
        "rounds": 1,
        "early_stopped": bool(
            (stage.get("model_result") or {}).get("stopped_after_artifact")
        ),
        "revealed_count": len(task["train"]),
        "stage": stage,
        "solver_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "training_ok": bool(execution.get("training_ok")),
        "candidates": execution.get("candidates"),
        "execution_error": execution.get("error"),
    })


def run_reveal(
    task_id: str,
    task: dict[str, Any],
    root: Path,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.time()
    task_root = root / "stateful_reveal" / task_id
    scratch = task_root / "workspace"
    revealed = initial_reveal(task, count=args.initial_reveal_pairs)
    seed_model_workspace(scratch, task, revealed, args=args, initial=True)
    full_fixture = make_full_host_fixture(task_root, task, args=args)
    prompt = initial_reveal_prompt(task, revealed, args)
    session_id: str | None = None
    rounds: list[dict[str, Any]] = []
    early_stopped = False
    while True:
        remaining = args.total_timeout - (time.time() - started)
        if remaining <= 1:
            break
        probe_index = next_probe_index(task, revealed)
        (scratch / "probe_prediction.json").unlink(missing_ok=True)
        (scratch / "solver_done.json").unlink(missing_ok=True)
        stage = protocol.run_stage(
            scratch,
            name=f"reveal_{len(rounds)}",
            prompt=prompt,
            session_id=session_id,
            stop_path=scratch / "solver_done.json",
            args=args,
            timeout_s=remaining,
            host_fixture=full_fixture,
            stop_on_training_pass=True,
            variant=args.opencode_variant,
            max_agent_steps_override=args.steps_per_reveal,
            max_unmodified_solver_steps_override=0,
        )
        require_stage_success(stage)
        session_id = stage.get("session_id") or session_id
        source = harness.load_solver_source(scratch)
        full_training = execute_with_full_fixture(
            task_root,
            scratch,
            source,
            full_fixture,
            args=args,
            test_inputs=[],
            name=f"host_training_{len(rounds)}",
        )
        prediction = (
            None if args.disable_probe_prediction else _probe_prediction(scratch)
        )
        prediction_exact = (
            None
            if probe_index is None or prediction is None
            else prediction == task["train"][probe_index]["output"]
        )
        rounds.append(
            {
                "revealed_indices": list(revealed),
                "probe_index": probe_index,
                "probe_prediction": prediction,
                "probe_exact": prediction_exact,
                "training_ok_all_pairs": bool(full_training.get("training_ok")),
                "solver_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "stage": stage,
            }
        )
        if full_training.get("training_ok"):
            early_stopped = len(revealed) < len(task["train"])
            break
        if probe_index is None:
            break
        revealed = (*revealed, probe_index)
        seed_model_workspace(scratch, task, revealed, args=args, initial=False)
        next_index = next_probe_index(task, revealed)
        prompt = continuation_prompt(
            task,
            probe_index,
            next_index,
            probe_prediction_enabled=not args.disable_probe_prediction,
        )
    source = harness.load_solver_source(scratch)
    execution = execute_with_full_fixture(
        task_root,
        scratch,
        source,
        full_fixture,
        args=args,
        test_inputs=[row["input"] for row in task["test"]],
        name="host_final",
    )
    return checkpoint_row(root, {
        "arm": "stateful_reveal",
        "task_id": task_id,
        "seconds": time.time() - started,
        "requests": len(rounds),
        "rounds": rounds,
        "early_stopped": early_stopped,
        "revealed_count": len(revealed),
        "session_id": session_id,
        "solver_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "training_ok": bool(execution.get("training_ok")),
        "candidates": execution.get("candidates"),
        "execution_error": execution.get("error"),
    })


def usage_for(row: dict[str, Any]) -> dict[str, int]:
    stages = (
        [row["stage"]]
        if row["arm"] == "full_context"
        else [item["stage"] for item in row["rounds"]]
    )
    keys = ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens", "steps")
    return {
        key: sum(int(((stage.get("model_result") or {}).get("usage") or {}).get(key) or 0) for stage in stages)
        for key in keys
    }


def require_stage_success(stage: dict[str, Any]) -> None:
    model = stage.get("model_result") or {}
    intentional_stop = bool(
        model.get("stopped_after_artifact")
        or model.get("stopped_after_step_cap")
        or model.get("stopped_after_unmodified_step_cap")
    )
    returncode = int(model.get("returncode", 1))
    events = int(model.get("events", 0))
    # Exhausting the preregistered task budget is a valid bounded task outcome,
    # not an infrastructure failure.  Preserve the last solver and score it
    # host-side.  A timeout with no model events remains an infrastructure
    # failure because there is no evidence that the request ever ran.
    if bool(model.get("timed_out")) and events >= 1:
        return
    successful_exit = returncode == 0 or (
        intentional_stop and not bool(model.get("timed_out"))
    )
    if not successful_exit or events < 1:
        raise RuntimeError(
            "OpenCode infrastructure failure: "
            + str(
                model.get("error")
                or model.get("stderr")
                or f"returncode={returncode} events={events} intentional_stop={intentional_stop}"
            )[-2000:]
        )


def score_arm(
    rows: list[dict[str, Any]],
    task_ids: list[str],
    solutions: dict[str, Any],
) -> dict[str, Any]:
    points = 0.0
    hits = 0
    queries = 0
    exact: list[str] = []
    for task_id in task_ids:
        row = next(item for item in rows if item["task_id"] == task_id)
        candidates = row.get("candidates") or []
        gold = solutions[task_id]
        matched = [index < len(candidates) and candidates[index] == target for index, target in enumerate(gold)]
        task_hits = sum(matched)
        points += task_hits / len(gold)
        hits += task_hits
        queries += len(gold)
        if task_hits == len(gold):
            exact.append(task_id)
        row["offline_query_exact"] = matched
    usages = [usage_for(row) for row in rows]
    wall = sum(float(row["seconds"]) for row in rows)
    return {
        "official_top1_points": points,
        "official_top2_points": points,
        "exact_tasks": len(exact),
        "exact_task_ids": exact,
        "query_hits": hits,
        "query_count": queries,
        "task_seconds_sum": wall,
        "points_per_task_hour": points / (wall / 3600) if wall else 0.0,
        "usage": {key: sum(row[key] for row in usages) for key in usages[0]},
        "early_stopped_tasks": sum(bool(row["early_stopped"]) for row in rows),
        "training_pass_tasks": sum(bool(row["training_ok"]) for row in rows),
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
    parser.add_argument("--opencode-variant", default="xhigh")
    parser.add_argument("--context-size", type=int, default=65536)
    parser.add_argument("--output-limit", type=int, default=32768)
    parser.add_argument("--total-timeout", type=float, default=1200)
    parser.add_argument("--steps-per-reveal", type=int, default=6)
    parser.add_argument("--initial-reveal-pairs", type=int, default=1)
    parser.add_argument(
        "--disable-probe-prediction",
        action="store_true",
        help="Hide the next training input entirely until its full pair is revealed.",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--arm",
        choices=("both", "full_context", "stateful_reveal"),
        default="both",
        help="Run both paired arms or one arm for a fail-closed recovery.",
    )
    return parser.parse_args()


def main() -> int:
    raw_args = parse_args()
    args = protocol_namespace(raw_args)
    task_ids = [value.strip() for value in args.task_ids.split(",") if value.strip()]
    if len(task_ids) != 4 or len(set(task_ids)) != 4:
        raise SystemExit("the bounded gate requires exactly four distinct tasks")
    if (
        args.concurrency < 1
        or args.steps_per_reveal < 1
        or args.initial_reveal_pairs < 1
        or args.total_timeout <= 0
    ):
        raise SystemExit("invalid concurrency, step, or timeout setting")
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
        "panel_role": "difficulty-selected discriminative mechanism gate",
        "historical_selection": {
            "expected_full_context_exact": ["2d0172a1", "8f215267"],
            "expected_full_context_unsolved": ["4c416de3", "581f7754"],
            "warning": "selection uses historical control outcomes and is not an unbiased score panel",
        },
        "challenge_sha256": sha256_file(args.challenges),
        "solution_path_opened_during_generation": False,
        "settings": {
            "model": args.model_id,
            "variant": args.opencode_variant,
            "context_size": args.context_size,
            "output_limit": args.output_limit,
            "total_timeout_per_task_arm": args.total_timeout,
            "steps_per_reveal": args.steps_per_reveal,
            "initial_reveal_pairs": args.initial_reveal_pairs,
            "probe_prediction_enabled": not args.disable_probe_prediction,
            "control_step_cap": "training_pair_count * steps_per_reveal",
            "concurrency": args.concurrency,
        },
        "started_unix": time.time(),
    }
    atomic_json(output / "plan.json", plan)
    rows: list[dict[str, Any]] = []
    started = time.time()
    runners = {
        "full_context": run_control,
        "stateful_reveal": run_reveal,
    }
    selected_arms = (
        ("full_context", "stateful_reveal")
        if args.arm == "both"
        else (args.arm,)
    )
    plan["selected_arms"] = list(selected_arms)
    atomic_json(output / "plan.json", plan)
    for arm in selected_arms:
        runner = runners[arm]
        with ThreadPoolExecutor(max_workers=min(args.concurrency, len(task_ids))) as pool:
            futures = [pool.submit(runner, task_id, tasks[task_id], output, args=args) for task_id in task_ids]
            arm_rows = [future.result() for future in futures]
        rows.extend(arm_rows)
        with (output / "generation_attempts.jsonl").open("a", encoding="utf-8") as handle:
            for row in arm_rows:
                handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
        atomic_json(output / f"{arm.upper()}_COMPLETE", {"tasks": len(arm_rows), "finished_unix": time.time()})
        print(f"[opencode-reveal] {arm} complete", flush=True)
    generation_finished = time.time()
    atomic_json(
        output / "GENERATION_COMPLETE",
        {
            "tasks": len(rows),
            "wall_seconds": generation_finished - started,
            "solutions_opened_during_generation": False,
        },
    )
    solutions = json.loads(args.solutions.read_text())
    by_arm = {
        arm: [row for row in rows if row["arm"] == arm]
        for arm in selected_arms
    }
    scores = {arm: score_arm(by_arm[arm], task_ids, solutions) for arm in by_arm}
    summary = {
        **plan,
        "status": "COMPLETE",
        "generation_finished_unix": generation_finished,
        "generation_wall_seconds": generation_finished - started,
        "generation_used_test_labels": False,
        "private_training_verifier_used_test_labels": False,
        "host_test_execution_completed_before_solution_open": True,
        "offline_scoring_used_test_labels": True,
        "solution_sha256": sha256_file(args.solutions),
        "arms": scores,
        "promotion": {"evaluated": len(selected_arms) == 2},
    }
    if len(selected_arms) == 2:
        summary["promotion"].update(
            {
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
                "zero_generation_label_access": True,
            }
        )
        summary["promotion"]["passed"] = all(
            value
            for key, value in summary["promotion"].items()
            if key != "evaluated"
        )
    else:
        summary["promotion"]["passed"] = None
    atomic_json(output / "scored_attempts.json", rows)
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "COMPLETE", {"summary_sha256": sha256_file(output / "summary.json")})
    print(json.dumps(summary["arms"], indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
