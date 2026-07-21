from scripts.analyze_arc_submission import analyze


def test_submission_analysis_separates_shape_and_cell_quality() -> None:
    submission = {
        "cohort::task": [
            {
                "attempt_1": [[1, 0], [0, 0]],
                "attempt_2": [[1, 0, 0]],
            }
        ]
    }
    solutions = {"task": [[[1, 0], [0, 1]]]}

    report = analyze(submission, solutions, {"task": 1})

    assert report["query_count"] == 1
    assert report["attempt_1_shape_accuracy"] == 1.0
    assert report["attempt_2_shape_accuracy"] == 0.0
    assert report["top2_shape_coverage"] == 1.0
    assert report["top2_exact"] == 0.0
    assert report["mean_best_aligned_cell_accuracy"] == 0.75
    assert report["rows"][0]["rule_class"] == 1


def test_submission_analysis_accepts_prefixed_solution_keys() -> None:
    submission = {
        "cohort::task": [
            {
                "attempt_1": [[1, 2]],
                "attempt_2": [[0, 0]],
            }
        ]
    }
    solutions = {"cohort::task": [[[1, 2]]]}

    report = analyze(submission, solutions)

    assert report["top2_exact"] == 1.0
    assert report["mean_best_aligned_cell_accuracy"] == 1.0
