from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_nvarc_noid_horizon_prefix as horizon  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_arm(root: Path, name: str, steps: int, losses: list[float]) -> Path:
    run = root / name
    config = {
        "steps_per_group": steps,
        "training_examples_per_task": steps,
        "lora_learning_rate": 0.002,
        "seed": 42,
        "task_ids": ["task_1", "task_2"],
    }
    result = {
        "status": "complete",
        "score": None,
        "score_receipt": None,
        "prompt_enabled": False,
        "prompt_optimizer_steps": 0,
        "group_reports": [{
            "prompt_optimizer_steps": 0,
            "group_seed": 42,
            "initial_loss": 0.5,
            "physical_batch_size": 2,
            "task_ids": ["task_1", "task_2"],
            "losses": losses,
        }],
    }
    submission = {
        "task_1": [{"attempt_1": [[1]], "attempt_2": [[2]]}],
        "task_2": [{"attempt_1": [[3]], "attempt_2": [[4]]}],
    }
    write_json(run / "config.json", config)
    write_json(run / "result.json", result)
    write_json(run / "submission.json", submission)
    audit = {
        "status": "verified_prediction_only",
        "score_state": None,
        "config_sha256": horizon.sha256(run / "config.json"),
        "result_sha256": horizon.sha256(run / "result.json"),
        "submission_sha256": horizon.sha256(run / "submission.json"),
    }
    write_json(run / "prediction_audit.json", audit)
    (run / "COMPLETE").touch()
    return run


def test_accepts_exact_loss_prefix(tmp_path: Path) -> None:
    short = make_arm(tmp_path, "short", 2, [0.4, 0.3])
    long = make_arm(tmp_path, "long", 3, [0.4, 0.3, 0.2])
    receipt = horizon.audit(short, long)
    assert receipt["status"] == "verified_exact_horizon_extension"
    assert receipt["exact_loss_prefix_length"] == 2
    assert receipt["tail"]["mean_loss"] == 0.2
    assert receipt["score_state"] is None


def test_rejects_one_float_of_prefix_drift(tmp_path: Path) -> None:
    short = make_arm(tmp_path, "short", 2, [0.4, 0.3])
    long = make_arm(tmp_path, "long", 3, [0.4, 0.3000000001, 0.2])
    with pytest.raises(ValueError, match="full JSON precision"):
        horizon.audit(short, long)


def test_parser_has_no_solutions_argument() -> None:
    destinations = {action.dest for action in horizon.build_parser()._actions}
    assert {"short_dir", "long_dir", "output"} <= destinations
    assert "solutions" not in destinations
