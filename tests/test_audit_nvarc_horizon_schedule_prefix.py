from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_nvarc_horizon_schedule_prefix as schedule  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_arm(root: Path, name: str, steps: int, losses: list[float], prompt: bool) -> Path:
    run = root / name
    task_ids = ["a", "b"]
    views = [{"id": 0}, {"id": 1}]
    prompt_steps = 2 if prompt else 0
    config = {
        "steps_per_group": steps,
        "training_examples_per_task": steps,
        "prompt_steps": prompt_steps,
        "prompt_enabled": prompt,
        "mode": "factorized",
        "seed": 42,
    }
    result = {
        "status": "complete",
        "score": None,
        "score_receipt": None,
        "prompt_enabled": prompt,
        "prompt_steps": prompt_steps,
        "mode": "factorized",
        "training_views": views,
        "support_pairs_per_task": 2,
        "group_reports": [{
            "group_seed": 42,
            "initial_loss": 0.5,
            "physical_batch_size": 2,
            "prompt_optimizer_steps": prompt_steps,
            "optimizer_steps": steps,
            "training_examples_per_task": steps,
            "task_ids": task_ids,
            "losses": losses,
        }],
    }
    result["group_reports"][0]["task_view_pair_example_counts"] = schedule.expected_usage(result, steps)
    submission = {task: [{"attempt_1": [[1]], "attempt_2": [[2]]}] for task in task_ids}
    write_json(run / "config.json", config)
    write_json(run / "result.json", result)
    write_json(run / "submission.json", submission)
    write_json(run / "prediction_audit.json", {
        "status": "verified_prediction_only",
        "score_state": None,
        "config_sha256": schedule.sha256(run / "config.json"),
        "result_sha256": schedule.sha256(run / "result.json"),
        "submission_sha256": schedule.sha256(run / "submission.json"),
    })
    (run / "COMPLETE").touch()
    return run


def test_accepts_schedule_match_despite_later_gpu_loss_drift(tmp_path: Path) -> None:
    short = make_arm(tmp_path, "short", 3, [0.5, 0.4, 0.3], True)
    long = make_arm(tmp_path, "long", 5, [0.5, 0.41, 0.29, 0.2, 0.1], True)
    receipt = schedule.audit(short, long, True)
    assert receipt["status"] == "verified_exact_schedule_prefix"
    assert receipt["exact_schedule_prefix_length"] == 3
    assert receipt["loss_diagnostics_only"]["bitwise_equal_steps"] == 1


def test_accepts_noid_schedule_and_records_zero_prompt_steps(tmp_path: Path) -> None:
    short = make_arm(tmp_path, "short", 2, [0.5, 0.4], False)
    long = make_arm(tmp_path, "long", 4, [0.5, 0.39, 0.3, 0.2], False)
    receipt = schedule.audit(short, long, False)
    assert receipt["prompt_enabled"] is False
    assert receipt["score_state"] is None
