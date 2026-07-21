from __future__ import annotations

import numpy as np
from dataset.build_hf_arc_mixture import (
    SourceSpec,
    allocate_weighted_counts,
    collect_source_families,
    plan_stratified_windows,
    parse_arc_json_row,
    parse_digit_grid,
    parse_messages_row,
)


def test_allocate_exact_80_15_5_counts() -> None:
    assert allocate_weighted_counts(50_000, [0.80, 0.15, 0.05]) == [40_000, 7_500, 2_500]
    assert allocate_weighted_counts(7, [0.80, 0.15, 0.05]) == [6, 1, 0]


def test_parse_digit_grid() -> None:
    grid = parse_digit_grid("012\n345")
    np.testing.assert_array_equal(
        grid,
        np.asarray([[0, 1, 2], [3, 4, 5]], dtype=np.uint8),
    )


def test_parse_messages_row_pairs_alternating_turns() -> None:
    row = {
        "messages": [
            {"role": "user", "content": "01\n10"},
            {"role": "assistant", "content": "2\n2"},
            {"role": "user", "content": "3"},
            {"role": "assistant", "content": "45"},
        ]
    }
    pairs = parse_messages_row(row)
    assert len(pairs) == 2
    assert pairs[0][0].shape == (2, 2)
    assert pairs[1][1].shape == (1, 2)


def test_parse_arc_json_combines_train_and_test() -> None:
    row = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3, 3]], "output": [[4], [4]]}],
    }
    pairs = parse_arc_json_row(row)
    assert [pair[0].shape for pair in pairs] == [(1, 1), (1, 2)]
    assert [pair[1].shape for pair in pairs] == [(1, 1), (2, 1)]


def test_collect_skips_invalid_rows_and_reaches_requested_count() -> None:
    source = SourceSpec("fake", "unused", "deadbeef", 1.0, "messages")
    valid = {
        "puzzle_name": "ok",
        "messages": [
            {"role": "user", "content": "1"},
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": "3"},
            {"role": "assistant", "content": "4"},
        ],
    }
    families, skipped = collect_source_families(
        source,
        1,
        seed=1,
        shuffle_buffer=0,
        rows=[{"messages": []}, valid],
    )
    assert len(families) == 1
    assert skipped == 1
    assert families[0][0] == "fake:ok"


def test_stratified_window_plan_is_exact_unique_and_deterministic() -> None:
    kwargs = dict(start=100, rows=10_000, quota=1_777, seed=17, label="component")
    first = plan_stratified_windows(**kwargs)
    second = plan_stratified_windows(**kwargs)
    changed = plan_stratified_windows(**{**kwargs, "seed": 18})

    assert first == second
    assert first != changed
    indices = [
        index
        for window in first
        for index in range(window["start"], window["start"] + window["count"])
    ]
    assert len(indices) == 1_777
    assert len(set(indices)) == 1_777
    assert min(indices) >= 100
    assert max(indices) < 10_100
