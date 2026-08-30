from scripts.summarize_rma_router_robustness import summarize_cells


def _payload(correct: float, shuffled: float, no_read: float, exact: dict) -> dict:
    arm = "test_arm"
    return {
        "evaluations": {
            f"{arm}_correct": {"lm_loss": correct, "correct_candidates": exact["correct"]},
            f"{arm}_shuffled": {"lm_loss": shuffled, "correct_candidates": exact["shuffled"]},
            f"{arm}_no_read": {"lm_loss": no_read, "correct_candidates": exact["no_read"]},
        },
        "code_geometry": {
            "checkpoints": {
                arm: {
                    "geometry": {
                        "centered_effective_rank": 1.2,
                        "selection_effective_atoms": 2.0,
                        "unique_topk_signatures": 4,
                    }
                }
            }
        },
    }


def test_summarize_cells_reports_signs_and_unique_exact_tasks() -> None:
    solved = lambda task, rank: {"task": task, "rank": rank}
    first = _payload(
        1.0,
        1.2,
        1.1,
        {
            "correct": [solved("a", 2), solved("b", 8)],
            "shuffled": [solved("a", 3)],
            "no_read": [solved("a", 4)],
        },
    )
    second = _payload(
        1.1,
        1.0,
        1.2,
        {
            "correct": [solved("a", 2)],
            "shuffled": [solved("a", 2)],
            "no_read": [solved("a", 2)],
        },
    )

    result = summarize_cells([("one", first), ("two", second)], "test_arm")

    assert result["aggregate"]["shuffled_minus_correct"]["positive_cells"] == 1
    assert result["aggregate"]["exact_noninferior_to_shuffled_cells"] == 2
    assert result["aggregate"]["exact_strictly_better_than_shuffled_cells"] == 1
    assert result["aggregate"]["correct_only_vs_shuffled_tasks"] == ["b"]
