from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_qwen38_kaggle_v23_smoke_push_authorization import evaluate  # noqa: E402


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    archive = tmp_path / "archive"
    archive.mkdir()
    comparison = {
        "protocol": "qwen38-precommit-only-intervention-ab8-c4x2-gh200b-v1",
        "decision": "promote_for_actual_l4_review",
        "generation_received_solution_labels": False,
        "panel_is_unbiased_score_estimate": False,
        "candidate_worker_seconds_ratio": 0.88,
        "gates": {
            "generation_protocol_clean": True,
            "official_and_strict_no_loss": True,
            "worker_seconds_reduction_at_least_10_percent": True,
        },
    }
    control = {
        "task_count": 8,
        "query_count": 14,
        "protocol_clean_tasks": 8,
        "successful_forbidden_executions": 0,
        "task_time_complete": True,
        "official_top2_points": 3.5,
        "strict_top2_points": 3.5,
    }
    candidate = dict(control, official_top2_points=5.0, strict_top2_points=5.0)
    _write_json(archive / "comparison.json", comparison)
    _write_json(archive / "control.independent_score.json", control)
    _write_json(archive / "candidate.independent_score.json", candidate)
    (archive / "AUDIT_COMPLETE").touch()
    files = [
        archive / "AUDIT_COMPLETE",
        archive / "candidate.independent_score.json",
        archive / "comparison.json",
        archive / "control.independent_score.json",
    ]
    (archive / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{path.name}\n"
            for path in files
        )
    )

    plan = {
        "protocol": "qwen38-kaggle-v23-standard-noprecommit-1200-v1",
        "status": "prepared_not_pushed_pending_actual_l4_quality_gate",
        "candidate": {
            "visible_actual_l4_gate_task_ids": [
                "16de56c4",
                "221dfab4",
                "247ef758",
                "4a21e3da",
            ]
        },
    }
    plan_path = tmp_path / "plan.json"
    _write_json(plan_path, plan)
    notebook = {
        "metadata": {
            "kaggle": {"accelerator": "nvidiaL4", "isInternetEnabled": False},
            "arc2026_v23_coverage": {
                "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                "push_status": "not_pushed_pending_actual_l4_quality_gate",
                "visible_actual_l4_gate_task_ids": [
                    "16de56c4",
                    "221dfab4",
                    "247ef758",
                    "4a21e3da",
                ],
            },
        }
    }
    notebook_path = tmp_path / "notebook.ipynb"
    _write_json(notebook_path, notebook)
    return archive, notebook_path, plan_path


def test_exact_audited_evidence_authorizes_only_visible_smoke(tmp_path: Path) -> None:
    archive, notebook, plan = _fixture(tmp_path)
    report = evaluate(archive=archive, notebook_path=notebook, plan_path=plan)
    assert report["approved"] is True
    assert report["decision"] == "push_visible_smoke_only"
    assert report["submission_authorized"] is False


def test_quality_loss_closes_authorization(tmp_path: Path) -> None:
    archive, notebook, plan = _fixture(tmp_path)
    candidate = json.loads((archive / "candidate.independent_score.json").read_text())
    candidate["official_top2_points"] = 3.0
    _write_json(archive / "candidate.independent_score.json", candidate)
    report = evaluate(archive=archive, notebook_path=notebook, plan_path=plan)
    assert report["approved"] is False


def test_panel_drift_closes_authorization(tmp_path: Path) -> None:
    archive, notebook, plan = _fixture(tmp_path)
    payload = json.loads(notebook.read_text())
    payload["metadata"]["arc2026_v23_coverage"]["visible_actual_l4_gate_task_ids"][-1] = "wrong"
    _write_json(notebook, payload)
    report = evaluate(archive=archive, notebook_path=notebook, plan_path=plan)
    assert report["approved"] is False
