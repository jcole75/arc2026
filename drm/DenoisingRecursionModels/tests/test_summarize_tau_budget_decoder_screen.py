from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.summarize_tau_budget_decoder_screen import (
    CHECKPOINTS,
    DECODERS,
    PASS_KS,
    read_arm,
    summarize,
)


def _queries(correct_rank: int | None = None) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for task in range(30):
        query_count = 2 if task < 20 else 1
        for query_index in range(query_count):
            candidates = [
                {
                    "rank": rank,
                    "prediction_hash": f"{task:02d}-{query_index}-{rank}",
                    "vote_count": 1,
                    "is_correct": correct_rank == rank,
                }
                for rank in range(1, 4)
            ]
            rows.append(
                {
                    "task_name": f"arc2_holdout30::task{task:02d}",
                    "task_group": "arc2_holdout30",
                    "query_index": query_index,
                    "candidate_count": 33,
                    "correct_rank": correct_rank,
                    "ranked_candidates": candidates,
                }
            )
    return rows


def _write_arm(
    root: Path,
    checkpoint: str,
    step: int,
    decoder: str,
    *,
    correct_rank: int | None = None,
) -> None:
    result = root / "evals" / checkpoint / decoder / f"step_{step}"
    candidate_dir = result / "evaluators" / "ARC"
    candidate_dir.mkdir(parents=True)
    pass_values = {
        k: float(correct_rank is not None and correct_rank <= k) for k in PASS_KS
    }
    metrics = {
        "step": step,
        "metrics": {
            **{
                f"ARC/arc2_holdout30/pass@{k}": pass_values[k]
                for k in PASS_KS
            },
            "all": {
                "accuracy": 0.2,
                "exact_accuracy": pass_values[1],
                "shape_accuracy": 0.3,
                "lm_loss": 1.5,
            },
        },
    }
    diagnostics = {
        "format_version": 2,
        "pass_Ks": list(PASS_KS),
        "queries": _queries(correct_rank),
    }
    (result / "metrics.json").write_text(json.dumps(metrics))
    (candidate_dir / "candidate_diagnostics.json").write_text(
        json.dumps(diagnostics)
    )


def test_read_arm_reconstructs_task_macro_and_hashes_artifacts(tmp_path: Path) -> None:
    _write_arm(tmp_path, "source", 1_600_000, "tau07", correct_rank=2)
    row = read_arm(tmp_path, "source", 1_600_000, "tau07")
    assert row["pass@1"] == 0
    assert row["pass@2"] == 1
    assert row["coverage"]["tasks"] == 30
    assert row["coverage"]["queries"] == 50
    assert row["coverage"]["total_sampled_outputs"] == 1650
    assert row["coverage"]["query_local_unique_candidate_outputs"] == 1650
    assert row["coverage"]["mean_unique_candidates_per_query"] == 33
    assert row["coverage"]["stored_ranked_candidates"] == 150
    assert row["coverage"]["mean_top_vote_share"] == pytest.approx(1 / 33)
    assert len(row["metrics_sha256"]) == 64
    assert len(row["candidate_diagnostics_sha256"]) == 64


def test_read_arm_rejects_incomplete_query_coverage(tmp_path: Path) -> None:
    _write_arm(tmp_path, "source", 1_600_000, "tau07")
    path = (
        tmp_path
        / "evals/source/tau07/step_1600000/evaluators/ARC/candidate_diagnostics.json"
    )
    payload = json.loads(path.read_text())
    payload["queries"].pop()
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="coverage mismatch"):
        read_arm(tmp_path, "source", 1_600_000, "tau07")


def test_read_arm_rejects_metric_candidate_disagreement(tmp_path: Path) -> None:
    _write_arm(tmp_path, "source", 1_600_000, "tau07", correct_rank=2)
    path = tmp_path / "evals/source/tau07/step_1600000/metrics.json"
    payload = json.loads(path.read_text())
    payload["metrics"]["ARC/arc2_holdout30/pass@2"] = 0.5
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="reconstruction mismatch"):
        read_arm(tmp_path, "source", 1_600_000, "tau07")


def test_summarize_requires_all_matched_arms_and_uses_exact_first(tmp_path: Path) -> None:
    for checkpoint, step in CHECKPOINTS:
        for decoder in DECODERS:
            rank = 2 if decoder == "tau08" else None
            _write_arm(tmp_path, checkpoint, step, decoder, correct_rank=rank)
    payload = summarize(tmp_path)
    assert len(payload["rows"]) == len(CHECKPOINTS) * len(DECODERS)
    assert payload["best_decoder"] == {
        "source": "tau08",
        "input_denoising_lite": "tau08",
    }
    assert payload["status"] == "complete"
