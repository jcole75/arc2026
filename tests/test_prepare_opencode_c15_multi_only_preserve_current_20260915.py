from scripts.prepare_opencode_c15_multi_only_preserve_current_20260915 import (
    empty_baseline,
    select_panel,
)


def test_select_panel_retains_source_multi_then_all_three_then_fills_two():
    tasks = {
        "source_two": {"test": [{}, {}]},
        "source_single": {"test": [{}]},
        "single": {"test": [{}]},
        "two_a": {"test": [{}, {}]},
        "three_a": {"test": [{}, {}, {}]},
        "three_b": {"test": [{}, {}, {}]},
        "two_b": {"test": [{}, {}]},
    }
    source = {
        "source_single": tasks["source_single"],
        "source_two": tasks["source_two"],
        "three_b": tasks["three_b"],
    }
    ids, selected = select_panel(tasks, source, count=5)
    assert ids == ["source_two", "three_b", "three_a", "two_a", "two_b"]
    assert all(len(task["test"]) >= 2 for task in selected.values())


def test_empty_baseline_matches_every_query_with_fresh_placeholders():
    baseline = empty_baseline({"x": {"test": [{}, {}, {}]}})
    assert len(baseline["x"]) == 3
    assert all(row == {"attempt_1": [[0]], "attempt_2": [[0]]} for row in baseline["x"])
    assert baseline["x"][0] is not baseline["x"][1]
