from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.analyze_holder_seed_factorial import MATCHED_TRAINING_FIELDS, analyze


def _queries() -> list[dict[str, object]]:
    rows = [
        {"task_name": f"arc15_hard100::task_{index}", "task_group": "arc15_hard100"}
        for index in range(100)
    ]
    rows += [
        {"task_name": f"arc2_full120::task_{index % 120}", "task_group": "arc2_full120"}
        for index in range(172)
    ]
    return rows


def _write_metrics(path: Path, checkpoint: Path, views: int, score: float) -> None:
    metrics = {"all": {"accuracy": score + 0.1, "shape_accuracy": score + 0.2}}
    for group in ("ARC", "ARC/arc15_hard100", "ARC/arc2_full120"):
        for cutoff in (1, 2, 5, 10, views):
            metrics[f"{group}/pass@{cutoff}"] = score
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"step": 50, "checkpoint": str(checkpoint), "metrics": metrics}))
    diagnostics = path.parent / "evaluators/ARC/candidate_diagnostics.json"
    diagnostics.parent.mkdir(parents=True)
    diagnostics.write_text(json.dumps({"queries": _queries()}))


def _metadata(holder_p: float) -> dict[str, object]:
    values: dict[str, object] = {field: 1 for field in MATCHED_TRAINING_FIELDS}
    values.update({"seed": 820181, "holder_p_start": holder_p, "holder_p_end": holder_p})
    return values


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    original, static, geometric = (tmp_path / name for name in ("original", "static", "geometric"))
    for root, metadata in ((static, _metadata(2.0)), (geometric, _metadata(0.0))):
        (root / "arm").mkdir(parents=True)
        (root / "arm/rl_run.json").write_text(json.dumps(metadata))
    for views in (32, 128):
        _write_metrics(original / f"evals/geometric_p0/airv{views}/step_50/metrics.json", original / "arms/geometric_p0/step_50", views, 0.10)
        _write_metrics(original / f"evals/static_p2/airv{views}/step_50/metrics.json", original / "arms/static_p2/step_50", views, 0.12)
        _write_metrics(geometric / f"eval_airv{views}/step_50/metrics.json", geometric / "arm/step_50", views, 0.11)
        _write_metrics(static / f"eval_airv{views}/step_50/metrics.json", static / "arm/step_50", views, 0.14)
        report = geometric / f"analysis/geometric_vs_static_seed820181_airv{views}.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({"paired_task_inference": {"by_pass_k": {"2": {"all": {"bootstrap_samples": 100000}}}}}))
    audit = geometric / "analysis/airv_prefix_consistency/audit.json"
    audit.parent.mkdir(parents=True)
    audit.write_text(json.dumps({
        "status": "pass_non_nested", "additional_model_forwards": 0,
        "task_count": 220, "query_count": 272,
        "dataset_prefix_audit": {"is_nested_prefix": False, "nested_prefix_groups": 1},
    }))
    training = geometric / "analysis/geometric_vs_static_seed820181_training_health.json"
    training.write_text(json.dumps({
        "status": "pass",
        "seed": 820181,
        "rollout_steps": 50,
        "optimizer_updates": 200,
        "protocol": "label-free matched-seed geometric-p0 versus static-p2 Holder training comparison",
    }))
    return original, static, geometric


def test_factorial_computes_within_seed_effects_and_interaction(tmp_path: Path) -> None:
    payload = analyze(*_fixture(tmp_path))
    effect = payload["effects"]["128"]
    assert effect["seed820081_static_minus_geometric"]["combined_pass@2"] == pytest.approx(0.02)
    assert effect["seed820181_static_minus_geometric"]["combined_pass@2"] == pytest.approx(0.03)
    assert effect["difference_in_differences"]["combined_pass@2"] == pytest.approx(0.01)
    assert payload["airv_prefix_consistency"]["additional_model_forwards"] == 0
    assert payload["matched_seed_training_health"]["selection_uses_eval_labels"] is False


def test_factorial_rejects_training_contract_drift(tmp_path: Path) -> None:
    original, static, geometric = _fixture(tmp_path)
    metadata = json.loads((geometric / "arm/rl_run.json").read_text())
    metadata["learning_rate"] = 2
    (geometric / "arm/rl_run.json").write_text(json.dumps(metadata))
    with pytest.raises(AssertionError, match="learning_rate"):
        analyze(original, static, geometric)


def test_factorial_rejects_incomplete_query_inventory(tmp_path: Path) -> None:
    original, static, geometric = _fixture(tmp_path)
    diagnostics = geometric / "eval_airv32/step_50/evaluators/ARC/candidate_diagnostics.json"
    diagnostics.write_text(json.dumps({"queries": _queries()[:-1]}))
    with pytest.raises(AssertionError):
        analyze(original, static, geometric)
