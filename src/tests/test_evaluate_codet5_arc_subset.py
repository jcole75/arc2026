from scripts.evaluate_codet5_arc_subset import prepare_generation_inputs, score_rows


def test_prepare_generation_inputs_removes_only_token_type_ids():
    inputs = {
        "input_ids": [1, 2],
        "attention_mask": [1, 1],
        "token_type_ids": [0, 0],
    }

    assert prepare_generation_inputs(inputs) == {
        "input_ids": [1, 2],
        "attention_mask": [1, 1],
    }


def test_score_rows_reports_canonical_and_any_view_accuracy_separately():
    rows = [
        {
            "task_key": "a",
            "source_identifier": "a",
            "is_canonical": True,
            "correct_answer": " 2 1 2 12 12.",
        },
        {
            "task_key": "a",
            "source_identifier": "a|||t0|||0123456789",
            "is_canonical": False,
            "correct_answer": " 2 1 2 12 12.",
        },
        {
            "task_key": "b",
            "source_identifier": "b",
            "is_canonical": True,
            "correct_answer": " 1 1 1 3 3.",
        },
    ]
    predictions = ["invalid", "2 1 2 12 12.", "1 1 1 3 3."]

    metrics, records = score_rows(rows, predictions)

    assert [record["exact"] for record in records] == [False, True, True]
    assert metrics == {
        "view_exact": 2,
        "view_total": 3,
        "view_accuracy": 2 / 3,
        "canonical_exact": 1,
        "canonical_total": 2,
        "canonical_accuracy": 0.5,
        "task_any_view_exact": 2,
        "task_total": 2,
        "task_any_view_accuracy": 1.0,
    }
