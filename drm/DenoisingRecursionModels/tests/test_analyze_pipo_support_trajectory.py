from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.analyze_pipo_support_trajectory import analyze


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _arm(tmp_path: Path, name: str, step: int, ranks: list[int | None]) -> dict:
    metrics = tmp_path / name / "metrics.json"
    candidates = tmp_path / name / "candidate_diagnostics.json"
    _write(
        metrics,
        {"metrics": {"all": {"accuracy": 0.8 + step / 1000, "shape_accuracy": 0.7}}},
    )
    names = [
        "arc15_hard100::one::support_loo_0",
        "arc15_hard100::one::support_loo_1",
        "arc2_full120::two::support_loo_0",
        "arc2_full120::two::support_loo_1",
    ]
    _write(
        candidates,
        {
            "queries": [
                {"task_name": task, "correct_rank": rank}
                for task, rank in zip(names, ranks, strict=True)
            ]
        },
    )
    return {
        "name": name,
        "trajectory_step": step,
        "metrics_path": str(metrics),
        "candidates_path": str(candidates),
    }


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    manifest = tmp_path / "manifest.json"
    _write(
        manifest,
        {
            "contains_query_labels": False,
            "held_pair_excluded_from_context": True,
            "additional_ttt_permitted": False,
            "pseudo_task_count": 4,
            "source_task_count": 2,
        },
    )
    protocol = tmp_path / "protocol.json"
    _write(
        protocol,
        {
            "split_seed": 7,
            "arms": [
                _arm(tmp_path, "source", 0, [1, None, 1, None]),
                _arm(tmp_path, "step25", 25, [1, 1, 1, None]),
                _arm(tmp_path, "step50", 50, [1, 1, 1, 1]),
            ],
        },
    )
    return protocol, manifest


def test_analyzes_original_task_macro_checkpoint_trajectory(tmp_path: Path) -> None:
    protocol, manifest = _fixture(tmp_path)
    result = analyze(protocol, manifest)

    assert [row["trajectory_step"] for row in result["arms"]] == [0, 25, 50]
    assert [row["task_macro_exact"] for row in result["arms"]] == [0.5, 0.75, 1.0]
    assert [row["pseudoquery_exact"] for row in result["arms"]] == [0.5, 0.75, 1.0]
    assert result["transitions"][0]["adjacent_task_macro_delta"] == 0.25
    assert result["transitions"][1]["rolling_window_task_macro_delta"] == 0.375
    assert result["closed_loop_training_authorized"] is False
    assert result["contains_query_labels"] is False


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("contains_query_labels", True, "contains_query_labels=false"),
        ("held_pair_excluded_from_context", False, "not excluded"),
        ("additional_ttt_permitted", True, "forbid additional TTT"),
    ],
)
def test_rejects_invalid_label_or_adaptation_contract(
    tmp_path: Path, field: str, value: bool, message: str
) -> None:
    protocol, manifest = _fixture(tmp_path)
    payload = json.loads(manifest.read_text())
    payload[field] = value
    _write(manifest, payload)
    with pytest.raises(ValueError, match=message):
        analyze(protocol, manifest)


def test_rejects_missing_or_duplicate_pseudoqueries(tmp_path: Path) -> None:
    protocol, manifest = _fixture(tmp_path)
    payload = json.loads(protocol.read_text())
    candidate_path = Path(payload["arms"][0]["candidates_path"])
    candidates = json.loads(candidate_path.read_text())
    candidates["queries"] = candidates["queries"][:-1]
    _write(candidate_path, candidates)
    with pytest.raises(ValueError, match="pseudoqueries; expected 4"):
        analyze(protocol, manifest)
