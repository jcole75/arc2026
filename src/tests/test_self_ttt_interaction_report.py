from pathlib import Path
import json
import sys

try:
    from src.main_self_ttt_interaction_report import (
        _after_comparison_key,
        _amount_interaction_summary,
        _functional_key,
        _infer_items_per_task_from_label,
        _interaction_matrix,
        _parse_report_spec,
        _summarize_records,
        build_sweep_summary,
        load_sweep_data,
    )
except ModuleNotFoundError:  # pragma: no cover - direct invocation fallback
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.main_self_ttt_interaction_report import (  # type: ignore
        _after_comparison_key,
        _amount_interaction_summary,
        _functional_key,
        _infer_items_per_task_from_label,
        _interaction_matrix,
        _parse_report_spec,
        _summarize_records,
        build_sweep_summary,
        load_sweep_data,
    )


def test_parse_report_spec_supports_label_equals_path():
    label, path = _parse_report_spec("2 items/task=test_reports/report.json")

    assert label == "2 items/task"
    assert path == "test_reports/report.json"


def test_infer_items_per_task_from_label():
    assert _infer_items_per_task_from_label("2 items/task") == 2
    assert _infer_items_per_task_from_label("8 item task rerun") == 8
    assert _infer_items_per_task_from_label("no amount") is None


def test_functional_keys_collapse_disabled_rows_and_after_subset():
    disabled_before = {"enabled": False, "position": "before", "allow_incorrect": False}
    disabled_after = {"enabled": False, "position": "after", "allow_incorrect": True}
    enabled_after_allow = {"enabled": True, "position": "after", "allow_incorrect": True}

    assert _functional_key(disabled_before) == "off"
    assert _functional_key(disabled_after) == "off"
    assert _after_comparison_key(disabled_before) is None
    assert _after_comparison_key(disabled_after) == "off_after"
    assert _after_comparison_key(enabled_after_allow) == "after_allow"


def test_interaction_matrix_uses_enabled_rows_only():
    records = [
        {"enabled": False, "position": "after", "allow_incorrect": False, "top2": 0.40},
        {"enabled": True, "position": "before", "allow_incorrect": False, "top2": 0.31},
        {"enabled": True, "position": "before", "allow_incorrect": False, "top2": 0.33},
        {"enabled": True, "position": "after", "allow_incorrect": True, "top2": 0.37},
    ]

    matrix, counts = _interaction_matrix(records, "top2")

    assert counts == [[2, 0], [0, 1]]
    assert matrix[0][0] == 0.32
    assert matrix[0][1] is None
    assert matrix[1][0] is None
    assert matrix[1][1] == 0.37


def test_amount_interaction_summary_groups_by_items_position_and_allow():
    summary = {
        "label": "synthetic",
        "records": [
            {
                "enabled": True,
                "items_per_task": 4,
                "position": "before",
                "allow_incorrect": False,
                "top2": 0.34,
                "top1": 0.26,
                "pixel2": 0.84,
                "pixel1": 0.76,
            },
            {
                "enabled": True,
                "items_per_task": 4,
                "position": "before",
                "allow_incorrect": False,
                "top2": 0.38,
                "top1": 0.30,
                "pixel2": 0.88,
                "pixel1": 0.80,
            },
            {
                "enabled": False,
                "items_per_task": 4,
                "position": "before",
                "allow_incorrect": False,
                "top2": 0.50,
                "top1": 0.40,
                "pixel2": 0.90,
                "pixel1": 0.85,
            },
        ],
    }

    amount_summary = _amount_interaction_summary([summary])

    assert amount_summary[4]["before_strict"]["n"] == 2
    assert amount_summary[4]["before_strict"]["top2"] == 0.36
    assert "before_allow" not in amount_summary[4]


def test_load_sweep_data_infers_enabled_and_label_item_count(tmp_path):
    report_path = tmp_path / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "title": "synthetic",
                "generated": "now",
                "combinations": [
                    {
                        "combination_id": 0,
                        "run_id": "run_a",
                        "status": "success",
                        "parameters_used": {
                            "training.self_ttt.position": "before",
                            "training.self_ttt.allow_incorrect_answers": False,
                        },
                        "score": {
                            "top2_score": 0.34,
                            "top1_score": 0.26,
                            "pixel_acc_top2": 0.84,
                            "pixel_acc_top1": 0.76,
                        },
                    },
                    {
                        "combination_id": 1,
                        "run_id": "run_b",
                        "status": "failed",
                        "parameters_used": {
                            "training.self_ttt.position": "before",
                            "training.self_ttt.allow_incorrect_answers": False,
                        },
                        "score": {
                            "top2_score": 0.99,
                            "top1_score": 0.99,
                            "pixel_acc_top2": 0.99,
                            "pixel_acc_top1": 0.99,
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    sweep = load_sweep_data(str(report_path), label="4 items/task")
    summary = build_sweep_summary(sweep)

    assert len(sweep.records) == 1
    assert sweep.records[0]["enabled"] is True
    assert sweep.records[0]["items_per_task"] == 4
    assert summary["functional"]["before_strict"]["top2"] == 0.34


def test_summarize_records_returns_metric_means_and_counts():
    summary = _summarize_records(
        [
            {"top2": 0.30, "top1": 0.20, "pixel2": 0.80, "pixel1": 0.70},
            {"top2": 0.40, "top1": 0.30, "pixel2": 0.90, "pixel1": 0.80},
        ]
    )

    assert summary["n"] == 2
    assert summary["top2"] == 0.35
    assert summary["top1"] == 0.25
    assert round(summary["pixel2"], 6) == 0.85
    assert round(summary["pixel1"], 6) == 0.75
