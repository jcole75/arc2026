from scripts.analyze_codet5_legacy_metadata import _evaluate, _records

from src.modules.legacy_output_metadata import extract_legacy_output_metadata


def test_posthoc_policy_promotes_consistent_candidate_and_tracks_retention():
    wrong = [[9, 9], [9, 9]]
    correct = [[1, 2], [2, 1]]
    wrong_text = "99 3 3 9 99 99."
    correct_text = "5 2 2 12 12 21."
    report = {
        "scoring_results": {
            "vote_metadata": {
                "task_0": {
                    "all_unique_grids": [wrong, correct],
                    "vote_counts": {str(wrong): 1, str(correct): 1},
                    "sample_metadata": {
                        str(wrong): {
                            "samples": [
                                {
                                    "raw_text": wrong_text,
                                    "legacy_output_metadata": extract_legacy_output_metadata(wrong_text),
                                }
                            ]
                        },
                        str(correct): {
                            "samples": [
                                {
                                    "raw_text": correct_text,
                                    "legacy_output_metadata": extract_legacy_output_metadata(correct_text),
                                }
                            ]
                        },
                    },
                }
            }
        }
    }
    records = _records(report, {"task": [correct]})
    result = _evaluate(
        records,
        {"name": "strict", "weights": {"strict": 2.0}, "hard": "none"},
    )

    assert result["top1"] == 1.0
    assert result["correct_retention"] == 1.0
    assert result["generated_correct_items"] == 1
