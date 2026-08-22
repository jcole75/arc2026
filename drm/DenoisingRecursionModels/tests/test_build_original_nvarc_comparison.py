from scripts.build_original_nvarc_comparison import _exclude_holdout_parent_lineage


def _row(task_id: str) -> tuple[str, dict, str]:
    return task_id, {"train": [], "test": []}, "source"


def test_parent_lineage_filter_uses_exact_identifier_components() -> None:
    rows = [
        _row("holdout01_generated"),
        _row("other_holdout02"),
        _row("prefixholdout01_generated"),
        _row("clean_generated"),
    ]

    kept, excluded = _exclude_holdout_parent_lineage(rows, {"holdout01", "holdout02"})

    assert [row[0] for row in kept] == [
        "prefixholdout01_generated",
        "clean_generated",
    ]
    assert excluded == ["holdout01_generated", "other_holdout02"]
