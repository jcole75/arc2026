from scripts.analyze_rma_family_cv import audit_folds


def _summary(gaps: dict[str, tuple[float, float]]) -> dict:
    evaluations = {}
    for arm, (shuffled_gap, no_read_gap) in gaps.items():
        evaluations[f"{arm}_correct"] = {"lm_loss": 1.0, "correct_candidates": []}
        evaluations[f"{arm}_shuffled"] = {
            "lm_loss": 1.0 + shuffled_gap,
            "correct_candidates": [],
        }
        evaluations[f"{arm}_no_read"] = {
            "lm_loss": 1.0 + no_read_gap,
            "correct_candidates": [],
        }
    return {"evaluations": evaluations}


def test_audit_folds_requires_every_fold_and_control() -> None:
    folds = {
        "a": _summary({"stable": (0.2, 0.1), "unstable": (0.2, -0.1)}),
        "b": _summary({"stable": (0.3, 0.1), "unstable": (0.3, 0.1)}),
    }

    audit = audit_folds(folds)
    rows = {row["arm"]: row for row in audit["rows"]}

    assert rows["stable"]["promote"] is True
    assert rows["unstable"]["promote"] is False
    assert audit["promoted_arms"] == ["stable"]
    assert audit["heldout_evaluation_authorized"] is True
