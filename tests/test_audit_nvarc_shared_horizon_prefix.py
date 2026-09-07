from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_nvarc_shared_horizon_prefix as shared  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def make_arm(root: Path, name: str, steps: int, losses: list[float]) -> Path:
    run = root / name
    config = {"steps_per_group": steps, "training_examples_per_task": steps, "prompt_steps": 2, "prompt_enabled": True, "mode": "shared", "seed": 42}
    result = {"status": "complete", "score": None, "score_receipt": None, "prompt_enabled": True, "mode": "shared", "group_reports": [{"group_seed": 42, "initial_loss": 0.5, "physical_batch_size": 2, "prompt_optimizer_steps": 2, "task_ids": ["a", "b"], "losses": losses}]}
    submission = {"a": [{"attempt_1": [[1]], "attempt_2": [[2]]}], "b": [{"attempt_1": [[3]], "attempt_2": [[4]]}]}
    write_json(run / "config.json", config); write_json(run / "result.json", result); write_json(run / "submission.json", submission)
    write_json(run / "prediction_audit.json", {"status": "verified_prediction_only", "score_state": None, "config_sha256": shared.sha256(run / "config.json"), "result_sha256": shared.sha256(run / "result.json"), "submission_sha256": shared.sha256(run / "submission.json")})
    (run / "COMPLETE").touch()
    return run


def test_accepts_exact_shared_prefix(tmp_path: Path) -> None:
    receipt = shared.audit(make_arm(tmp_path, "short", 3, [0.5, 0.4, 0.3]), make_arm(tmp_path, "long", 5, [0.5, 0.4, 0.3, 0.2, 0.1]))
    assert receipt["status"] == "verified_exact_shared_id_horizon_extension"
    assert receipt["prompt_steps"] == 2
    assert receipt["tail"]["mean_loss"] == pytest.approx(0.15)


def test_rejects_shared_prefix_drift(tmp_path: Path) -> None:
    short = make_arm(tmp_path, "short", 3, [0.5, 0.4, 0.3])
    long = make_arm(tmp_path, "long", 5, [0.5, 0.41, 0.3, 0.2, 0.1])
    with pytest.raises(ValueError, match="full JSON precision"):
        shared.audit(short, long)


def test_parser_has_no_solutions_argument() -> None:
    assert "solutions" not in {action.dest for action in shared.build_parser()._actions}
