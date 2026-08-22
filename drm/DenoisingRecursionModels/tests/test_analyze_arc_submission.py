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


def test_submission_analysis_accepts_test_puzzles_and_reports_group_shape_bias() -> None:
    full = [[0] * 30 for _ in range(30)]
    submission = {
        "group_a::one": [
            {"attempt_1": full, "attempt_2": [[1, 2]]},
        ],
        "group_b::two": [
            {"attempt_1": [[3]], "attempt_2": full},
        ],
    }
    puzzles = {
        "group_a::one": {"test": [{"input": [[9]], "output": [[1, 2]]}]},
        "group_b::two": {"test": [{"input": [[8]], "output": full}]},
    }

    report = analyze(submission, puzzles)

    assert report["query_count"] == 2
    assert report["target_full_canvas_fraction"] == 0.5
    assert report["attempt_1_full_canvas_fraction"] == 0.5
    assert report["attempt_2_full_canvas_fraction"] == 0.5
    assert report["top2_shape_coverage"] == 1.0
    assert report["groups"]["group_a"]["attempt_1_shape_accuracy"] == 0.0
    assert report["groups"]["group_a"]["attempt_2_shape_accuracy"] == 1.0
    assert report["groups"]["group_b"]["target_full_canvas_fraction"] == 1.0
