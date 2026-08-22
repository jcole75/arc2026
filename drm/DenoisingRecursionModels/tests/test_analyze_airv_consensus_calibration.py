import json
from pathlib import Path

import pytest

from scripts.analyze_airv_consensus_calibration import analyze_arm, analyze_pair


def _write(
    path: Path,
    rows: list[tuple[list[int], int | None]],
    *,
    format_version: int = 1,
) -> Path:
    queries = []
    for index, (votes, correct_rank) in enumerate(rows):
        queries.append(
            {
                "task_name": f"arc2_full120::task_{index}",
                "task_group": "arc2_full120",
                "query_index": 0,
                "correct_rank": correct_rank,
                "ranked_candidates": [
                    {
                        "rank": rank,
                        "prediction_hash": f"query_{index}_candidate_{rank}",
                        "vote_count": vote,
                        "mean_score": float(len(votes) - rank),
                        "is_correct": rank == correct_rank,
                    }
                    for rank, vote in enumerate(votes, start=1)
                ],
            }
        )
    path.write_text(
        json.dumps(
            {
                "format_version": format_version,
                "pass_Ks": [1, 2],
                "submission_K": 2,
                "queries": queries,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_consensus_auc_recognizes_calibrated_top1(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "diagnostics.json",
        [([8, 1, 1], 1), ([7, 2, 1], 1), ([4, 3, 3], None), ([3, 3, 4], None)],
    )

    result = analyze_arm(path)

    assert result["queries"] == 4
    assert result["top1_correct_queries"] == 2
    assert result["query_level"]["auc"]["top1_vote_share"] == 1.0
    assert result["query_level"]["auc"]["top1_vote_margin"] == 1.0
    assert result["candidate_level"]["correct_candidates"] == 2


def test_consensus_handles_no_exact_candidates(tmp_path: Path) -> None:
    path = _write(tmp_path / "diagnostics.json", [([1, 1], None), ([2, 1], None)])

    result = analyze_arm(path)

    assert result["query_level"]["auc"]["top1_vote_share"] is None
    assert result["candidate_level"]["auc"]["vote_count"] is None
    assert result["oracle_covered_queries"] == 0


def test_consensus_accepts_grid_materializing_format_two(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "diagnostics_v2.json",
        [([3, 1], 1), ([1, 1], None)],
        format_version=2,
    )

    result = analyze_arm(path)

    assert result["queries"] == 2
    assert result["top1_correct_queries"] == 1


def test_consensus_rejects_correct_rank_mismatch(tmp_path: Path) -> None:
    path = _write(tmp_path / "diagnostics.json", [([2, 1], 1)])
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["queries"][0]["ranked_candidates"][0]["is_correct"] = False
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="correct_rank disagrees"):
        analyze_arm(path)


def test_cross_budget_consensus_requires_same_top1_and_vote_floor(
    tmp_path: Path,
) -> None:
    left = _write(
        tmp_path / "left.json",
        [([8, 1, 1], 1), ([7, 2, 1], 1), ([4, 3, 3], None)],
    )
    right = _write(
        tmp_path / "right.json",
        [([7, 2, 1], 1), ([3, 6, 1], 2), ([5, 3, 2], None)],
    )
    right_payload = json.loads(right.read_text(encoding="utf-8"))
    right_payload["queries"][1]["ranked_candidates"][0]["prediction_hash"] = (
        "different_top1"
    )
    right.write_text(json.dumps(right_payload), encoding="utf-8")

    result = analyze_pair(left, right)

    assert result["queries"] == 3
    assert result["matching_top1_queries"] == 2
    assert result["correct_matching_top1_queries"] == 1
    row = next(
        row
        for row in result["minimum_vote_share_thresholds"]
        if row["threshold"] == 0.5
    )
    assert row["selected"] == 1
    assert row["precision"] == 1.0
