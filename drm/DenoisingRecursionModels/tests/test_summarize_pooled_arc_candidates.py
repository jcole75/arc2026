import json
from pathlib import Path

from scripts.summarize_pooled_arc_candidates import _parse_inputs, summarize


def _payload(first_correct: bool, second_correct: bool) -> dict:
    return {
        "queries": [
            {
                "task_name": "task_a",
                "query_index": 0,
                "ranked_candidates": [
                    {
                        "prediction_hash": "a",
                        "vote_count": 1,
                        "mean_score": 0.9,
                        "is_correct": first_correct,
                    },
                    {
                        "prediction_hash": "b",
                        "vote_count": 1,
                        "mean_score": 0.1,
                        "is_correct": second_correct,
                    },
                ],
            }
        ]
    }


def test_pooled_summary_keeps_vote_q_and_oracle_separate(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps(_payload(False, True)), encoding="utf-8")
    second.write_text(json.dumps(_payload(True, False)), encoding="utf-8")

    payload = summarize(
        _parse_inputs([f"first={first}", f"second={second}"]),
        pass_ks=(1, 2),
    )

    assert payload["trajectory_count"] == 2
    assert payload["pass_metrics"]["oracle"]["pass@1"] == 1.0
    # Tied vote count uses mean Q, selecting ``a``; Q intentionally agrees.
    assert payload["pass_metrics"]["vote"]["pass@1"] == 1.0
    assert payload["pass_metrics"]["q"]["pass@1"] == 1.0
