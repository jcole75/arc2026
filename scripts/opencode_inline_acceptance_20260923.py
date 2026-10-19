"""Public integration check embedded as ordinary notebook source, never solver code."""
import json
import os
from pathlib import Path
import time


def hidden_rerun():
    return os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() not in {
        "", "0", "false", "no", "off"
    }


def prepare_inline_acceptance(kind, working=Path("/kaggle/working"), roots=None):
    started = time.time()
    # A hidden rerun must never resolve public training or solution attachments.
    if hidden_rerun():
        os.environ.pop("ARC_INLINE_PUBLIC_VALIDATION", None)
        return {"enabled": False, "started_unix": started}
    roots = roots or [Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2"),
                      Path("/kaggle/input/arc-prize-2026-arc-agi-2")]
    source = next((p / "arc-agi_training_challenges.json" for p in roots
                   if (p / "arc-agi_training_challenges.json").is_file()), None)
    if source is None:
        raise FileNotFoundError("Public integration test requires training challenges")
    tasks = json.loads(source.read_text())
    # Fixed easy public engineering panel; never a competition-quality benchmark.
    task_ids = ["67a3c6ac", "3c9b0459", "0d3d703e"]
    panel = {key: {"train": tasks[key]["train"],
                   "test": [{"input": row["input"]} for row in tasks[key]["test"]]}
             for key in task_ids}
    directory = working / "inline_acceptance"
    directory.mkdir(parents=True, exist_ok=True)
    challenge_path = directory / "public_training_challenges.json"
    challenge_path.write_text(json.dumps(panel) + "\n")
    info = {"enabled": True, "kind": kind, "started_unix": started,
            "max_seconds": 2400, "primary_seconds": 600,
            "task_ids": task_ids, "primary_task_ids": task_ids[:1],
            "challenge_path": str(challenge_path), "source": str(source),
            "solutions_path": str(source.with_name("arc-agi_training_solutions.json")),
            "scope": "public training engineering panel; not evaluation or leaderboard"}
    os.environ["ARC_INLINE_PUBLIC_VALIDATION"] = "1"
    os.environ["ARC_INLINE_PRIMARY_STOP"] = str(started + info["primary_seconds"])
    os.environ["ARC_INLINE_CHALLENGES"] = str(challenge_path)
    if kind == "ensemble":
        clock = {"format_version": 2, "start": started,
                 "hard_stop": started + info["max_seconds"],
                 "total_seconds": info["max_seconds"],
                 "deadline_started_in_first_execution_cell": True,
                 "deadline_source": "first-cell-public-integration-validation"}
        (working / "nvarc_opencode_clock.json").write_text(json.dumps(clock) + "\n")
    (directory / "PLAN.json").write_text(json.dumps(info, indent=2) + "\n")
    print("PUBLIC INTEGRATION PLAN:", json.dumps(info, sort_keys=True), flush=True)
    return info


def finish_inline_acceptance(info, state, run_directory, working=Path("/kaggle/working")):
    if hidden_rerun() or not info.get("enabled"):
        return None
    run_directory = Path(run_directory)
    read = lambda path: json.loads(Path(path).read_text())
    submission = read(working / "submission.json")
    phase = state.get("phases", {}).get("competition", {})
    record_path = run_directory / "competition/records.json"
    records = read(record_path).get("records", []) if record_path.is_file() else []
    verified = [row for row in records
                if row.get("training_ok_final") is True and row.get("source_written") is True]
    checks = {"runner_succeeded": phase.get("returncode") == 0,
              "model_produced_verified_solver": bool(verified),
              "all_selected_tasks_published": set(info["task_ids"]) == set(submission),
              "within_public_clock": time.time() - info["started_unix"] <= info["max_seconds"] + 30}
    if info["kind"] == "ensemble":
        primary = read(working / "nvarc_submission.json")
        slots = read(working / "nvarc_slot_report.json")["slots"]
        preserved = []
        filled = []
        for task_id, rows in slots.items():
            for index, row in enumerate(rows):
                for attempt in row.get("kept", []):
                    preserved.append(submission[task_id][index][attempt] == primary[task_id][index][attempt])
                for attempt in row.get("empty", []):
                    if submission[task_id][index][attempt] != [[0]]:
                        filled.append(f"{task_id}_{index}:{attempt}")
        checks["real_nvarc_answers_preserved"] = bool(preserved) and all(preserved)
        checks["opencode_filled_a_hole"] = bool(filled)
    report = {"scope": info["scope"], "checks": checks,
              "passed": all(checks.values()), "verified_solver_rows": len(verified),
              "elapsed_seconds": time.time() - info["started_unix"], "rows": []}
    # Models and sandboxes have stopped. Only this host-side check reads labels.
    solutions_path = Path(info["solutions_path"])
    if solutions_path.is_file():
        solutions = read(solutions_path)
        for task_id in info["task_ids"]:
            for index, truth in enumerate(solutions[task_id]):
                guesses = submission[task_id][index]
                report["rows"].append({"task_id": task_id, "test_index": index,
                    "top1": guesses["attempt_1"] == truth,
                    "top2": truth in (guesses["attempt_1"], guesses["attempt_2"])})
        report["top1_correct"] = sum(row["top1"] for row in report["rows"])
        report["top2_correct"] = sum(row["top2"] for row in report["rows"])
        report["test_outputs"] = len(report["rows"])
    (working / "INLINE_ACCEPTANCE.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PUBLIC INTEGRATION RESULT:", json.dumps(report, indent=2), flush=True)
    if not report["passed"]:
        raise RuntimeError("Public model integration checks failed; see INLINE_ACCEPTANCE.json")
    return report
