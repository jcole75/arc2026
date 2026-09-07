from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import create_opencode_qwen38_standalone_v23_coverage_notebook as v23  # noqa: E402
from evaluate_qwen38_kaggle_v23_actual_l4_gate import (  # noqa: E402
    EXPECTED_QUERY_COUNTS,
    evaluate,
)


def _fixture(tmp_path: Path, *, points: float = 1.0) -> tuple[dict, dict, Path]:
    task_ids = list(v23.POLICY_DELTA["EVAL_ONLY_KEYS"])
    solutions = {
        task_id: [[[1]]] * EXPECTED_QUERY_COUNTS[task_id] for task_id in task_ids
    }
    records = []
    for task_id in task_ids:
        records.extend(
            {
                "task_id": task_id,
                "test_index": test_index,
                "attempt_1": [[1]] if points else [[0]],
                "attempt_2": None,
                "error": None,
                "seconds": 1_000.0,
                "audit": {"protocol_clean": True},
            }
            for test_index in range(EXPECTED_QUERY_COUNTS[task_id])
        )
    payload = {
        "metadata": {
            "model_id": "qwen3.8-27b-ud-q4-k-xl",
            "context_size": 65_536,
            "output_limit": 32_768,
            "stage_timeout": 1_200.0,
            "precommit_timeout": 1.0,
            "precommit_reasoning_budget": 0,
            "precommit_output_limit": 1,
            "concurrency": 4,
            "airv_mode": "single",
            "job_order": "visible-sjf",
            "started_unix": 100.0,
            "finished_unix": 1_100.0,
            "elapsed_seconds": 1_000.0,
        },
        "records": records,
    }
    notebook = v23.build_notebook()
    notebook_path = tmp_path / "candidate.ipynb"
    notebook_path.write_text(json.dumps(notebook))
    return payload, solutions, notebook_path


def _log() -> str:
    return (
        'KAGGLE_EXECUTION_MODE: {"KAGGLE_IS_COMPETITION_RERUN": false, '
        '"mode": "visible_smoke"}\n'
        "Visible GPUs: ['0, NVIDIA L4', '1, NVIDIA L4', "
        "'2, NVIDIA L4', '3, NVIDIA L4']\n"
        "Qwen server ready: 8085\n"
        "Qwen server ready: 8086\n"
        "Qwen server ready: 8087\n"
        "Qwen server ready: 8088\n"
    )


def test_actual_l4_gate_approves_exact_clean_candidate(tmp_path: Path) -> None:
    records, solutions, notebook = _fixture(tmp_path)
    report = evaluate(
        records_payload=records,
        solutions=solutions,
        kernel_log=_log(),
        notebook_path=notebook,
    )
    assert report["approved"] is True
    assert report["decision"] == "eligible_for_submission_review"
    assert report["score"]["official_top2_points"] == 4.0


def test_actual_l4_gate_rejects_low_quality(tmp_path: Path) -> None:
    records, solutions, notebook = _fixture(tmp_path, points=0.0)
    report = evaluate(
        records_payload=records,
        solutions=solutions,
        kernel_log=_log(),
        notebook_path=notebook,
    )
    assert report["approved"] is False
    assert report["gates"]["quality_pass"] is False


def test_actual_l4_gate_rejects_wrong_environment(tmp_path: Path) -> None:
    records, solutions, notebook = _fixture(tmp_path)
    report = evaluate(
        records_payload=records,
        solutions=solutions,
        kernel_log='KAGGLE_EXECUTION_MODE: {"KAGGLE_IS_COMPETITION_RERUN": false, '
        '"mode": "visible_smoke"}\nVisible GPUs: ["0, NVIDIA L4"]\n',
        notebook_path=notebook,
    )
    assert report["approved"] is False
    assert report["environment"]["passed"] is False


def test_actual_l4_gate_rejects_settings_drift(tmp_path: Path) -> None:
    records, solutions, notebook = _fixture(tmp_path)
    records["metadata"]["stage_timeout"] = 1_800.0
    report = evaluate(
        records_payload=records,
        solutions=solutions,
        kernel_log=_log(),
        notebook_path=notebook,
    )
    assert report["approved"] is False
    assert report["settings_match"] is False
