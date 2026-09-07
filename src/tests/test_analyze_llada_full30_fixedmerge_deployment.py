from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/analyze_llada_full30_fixedmerge_deployment.py"


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def make_archive(
    root: Path,
    label: str,
    task_ids: list[str],
    llada_solved_task: str | None,
) -> Path:
    archive = root / label
    run = archive / "run"
    archive.mkdir(parents=True)
    (archive / "AUDIT_COMPLETE").write_text("\n", encoding="utf-8")
    (archive / "SHA256SUMS").write_text("receipt\n", encoding="utf-8")
    write_json(
        run / "plan.json",
        {
            "panel": {"task_ids": task_ids},
            "ttt": {"evaluation_checkpoints": [0, 16, 64]},
        },
    )
    write_json(
        run / "protocol.json",
        {
            "solution_file_argument_supported": False,
            "test_outputs_used_for_training": False,
            "test_outputs_used_for_generation": False,
        },
    )
    reports = [
        {
            "task_id": task_id,
            "checkpoints": [{"step": step, "wall_seconds": 1.0, "task_elapsed_seconds": 2.0} for step in (0, 16, 64)],
        }
        for task_id in task_ids
    ]
    write_json(
        run / "run.json",
        {
            "query_labels_used_for_training": False,
            "task_reports": reports,
            "wall_seconds": float(len(task_ids) * 2),
            "cuda_peak_reserved_bytes": 1,
        },
    )
    for step in (0, 16, 64):
        submission = {
            task_id: [
                {
                    "attempt_1": [[1]] if step == 64 and task_id == llada_solved_task else [[8]],
                    "attempt_2": [[7]],
                }
            ]
            for task_id in task_ids
        }
        write_json(run / f"submission_step_{step}.json", submission)
    return archive


def test_full30_fixed_merge_detects_lossless_additive_gain(tmp_path: Path) -> None:
    task_ids = [f"task_{index:02d}" for index in range(30)]
    production = tmp_path / "production"
    solutions = {task_id: [[[1]]] for task_id in task_ids}
    for task_id in task_ids:
        write_json(
            production / task_id / "submission.json",
            {task_id: [{"attempt_1": [[1]] if task_id != "task_29" else [[9]], "attempt_2": [[8]]}]},
        )
    solutions_path = tmp_path / "solutions.json"
    write_json(solutions_path, solutions)
    runs = [
        make_archive(tmp_path, "hard8", task_ids[:8], None),
        make_archive(tmp_path, "remaining7", task_ids[8:15], None),
        make_archive(tmp_path, "confirm15", task_ids[15:], "task_29"),
    ]
    output = tmp_path / "output"
    command = [sys.executable, str(SCRIPT)]
    for label, run in zip(("hard8", "remaining7", "confirm15"), runs, strict=True):
        command.extend(["--run", f"{label}={run}"])
    command.extend(
        [
            "--production-root",
            str(production),
            "--solutions",
            str(solutions_path),
            "--output-dir",
            str(output),
        ]
    )
    subprocess.run(command, check=True)
    report = json.loads((output / "full30_fixedmerge_deployment_report.json").read_text())
    step64 = report["checkpoints"]["64"]
    assert report["deployment_gate"]["approved"] is True
    assert step64["net_official_delta_vs_production_top2"] == 1.0
    assert step64["gained_query_keys_vs_production_top2"] == ["task_29_0"]
    assert step64["lost_query_keys_vs_production_top2"] == []
    assert all(row["seconds"] == 2.0 for row in step64["tasks"])
    assert all(row["seconds"] == 2.0 for row in step64["raw_llada"]["tasks"])
    schedule = json.loads((output / "raw_llada_step_64_schedule.json").read_text())
    assert schedule["task_count"] == 30
    assert schedule["panel_is_unbiased"] is False


def test_full30_fixed_merge_rejects_overlapping_panels(tmp_path: Path) -> None:
    run_a = make_archive(tmp_path, "run_a", ["duplicate"], None)
    run_b = make_archive(tmp_path, "run_b", ["duplicate"], None)
    solutions = tmp_path / "solutions.json"
    write_json(solutions, {"duplicate": [[[1]]]})
    command = [
        sys.executable,
        str(SCRIPT),
        "--run",
        f"a={run_a}",
        "--run",
        f"b={run_b}",
        "--production-root",
        str(tmp_path / "production"),
        "--solutions",
        str(solutions),
        "--output-dir",
        str(tmp_path / "output"),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert completed.returncode != 0
    assert "appears in both" in completed.stderr
