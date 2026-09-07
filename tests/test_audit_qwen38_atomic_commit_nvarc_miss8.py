from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
AUDITOR = ROOT / "scripts/audit_qwen38_atomic_commit_nvarc_miss8.py"
PANEL = ROOT / "docs/experiments/spark_x25_4b_nvarc93k_top2_miss8_panel_20260902.json"
PLAN = ROOT / "docs/experiments/qwen38_atomic_commit_nvarc_miss8_plan_20260902.json"


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value) + "\n")


def payload(task_ids: list[str], *, atomic: bool, correct: bool) -> dict[str, object]:
    settings = {
        "model_id": "qwen38-nvfp4",
        "opencode_variant": "xhigh",
        "airv_mode": "single",
        "job_order": "visible-sjf",
        "sandbox_network_mode": "isolated",
        "concurrency": 8,
        "context_size": 65536,
        "output_limit": 32768,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_max_steps": 8,
        "stage_timeout": 1200.0,
        "no_write_rescue_timeout": 600.0,
        "atomic_commit_tool": atomic,
        "atomic_tool_runtime_node_modules": ("/bundle/runtime/opencode-node-modules" if atomic else None),
        "stop_on_training_pass": atomic,
        "prompt_only_test_inputs": True,
        "single_code_only": True,
        "code_only_phase2_prompt": True,
        "structured_synthesis_prompt": True,
        "detailed_training_feedback": True,
        "sandboxed": True,
    }
    records = []
    for task_id in task_ids:
        model_result: dict[str, object] = {"usage": {"output_tokens": 10}}
        if atomic:
            model_result.update(
                {
                    "atomic_commit_journal": [
                        {
                            "training_only": True,
                            "test_inputs_executed": False,
                            "source_sha256": "a" * 64,
                            "best_so_far": True,
                            "status": "FULL_PASS",
                        }
                    ],
                    "atomic_best_solver_escrow": {
                        "sha256": "a" * 64,
                        "training_only_verified": True,
                        "mode": "0444",
                    },
                    "atomic_best_matches_workspace_at_stage_end": True,
                }
            )
        records.append(
            {
                "task_id": task_id,
                "test_index": 0,
                "attempt_1": [[1 if correct else 0]],
                "attempt_2": None,
                "seconds": 10.0,
                "error": None,
                "protected_fixture_mutations": [],
                "audit": {
                    "protocol_clean": True,
                    "sandbox_network_mode": "isolated",
                },
                "stages": [{"name": "solver", "model_result": model_result}],
            }
        )
    return {
        "metadata": {**settings, "resume_manifest": {"settings": settings}},
        "records": records,
    }


def test_cli_advances_clean_atomic_quality_gain(tmp_path: Path) -> None:
    task_ids = json.loads(PANEL.read_text())["task_ids"]
    solutions = {task_id: [[[1]]] for task_id in task_ids}
    nvarc = {task_id: [{"attempt_1": [[0]], "attempt_2": [[2]]}] for task_id in task_ids}
    paths: dict[str, Path] = {}
    for replicate in range(2):
        for arm in ("control", "candidate"):
            key = f"replicate-{replicate}-{arm}"
            paths[f"{key}-records"] = tmp_path / f"{key}.records.json"
            paths[f"{key}-timing"] = tmp_path / f"{key}.timing.json"
            write_json(
                paths[f"{key}-records"],
                payload(task_ids, atomic=arm == "candidate", correct=arm == "candidate"),
            )
            write_json(paths[f"{key}-timing"], {"wall_seconds": 80.0})
    solutions_path = tmp_path / "solutions.json"
    nvarc_a = tmp_path / "nvarc-a.json"
    nvarc_b = tmp_path / "nvarc-b.json"
    output = tmp_path / "audit.json"
    write_json(solutions_path, solutions)
    write_json(nvarc_a, {task_id: nvarc[task_id] for task_id in task_ids[:5]})
    write_json(nvarc_b, {task_id: nvarc[task_id] for task_id in task_ids[5:]})
    command = [sys.executable, str(AUDITOR)]
    for key, path in paths.items():
        command.extend([f"--{key}", str(path)])
    command.extend(
        [
            "--panel",
            str(PANEL),
            "--plan",
            str(PLAN),
            "--solutions",
            str(solutions_path),
            "--nvarc-hard51-80",
            str(nvarc_a),
            "--nvarc-hard81-100",
            str(nvarc_b),
            "--output",
            str(output),
        ]
    )
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text())
    assert report["protocol_clean"] is True
    assert report["quality_path"] is True
    assert report["decision"] == "ADVANCE_TO_UNBIASED_NVARC_UNION"
    assert report["candidate"]["mechanism"]["full_pass_commits"] == 16
    assert report["promotion"] is False
