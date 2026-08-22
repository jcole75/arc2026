from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from summarize_qwen35_arc_text_lora import build_report, cap_stats_from_log, summarize_split


def _result(prediction, *, exact_tasks=0, hit_token_cap=None):
    detail = {"prediction": prediction, "target": [[1, 2], [3, 4]]}
    if hit_token_cap is not None:
        detail["hit_token_cap"] = hit_token_cap
    return {
        "rows": 1,
        "exact_rows": int(prediction == [[1, 2], [3, 4]]),
        "parse_rows": int(prediction is not None),
        "tasks": 1,
        "exact_tasks": exact_tasks,
        "elapsed_seconds": 2.0,
        "generated_tokens": 10,
        "rows_detail": [detail],
    }


def test_summarize_split_counts_partial_and_shape_mismatch_cells():
    result = summarize_split(_result([[1, 2, 9]]))
    assert result["cell_correct"] == 2
    assert result["cell_total"] == 4
    assert result["cell_accuracy"] == 0.5
    assert result["shape_accuracy"] == 0.0
    assert result["tokens_per_second"] == 5.0
    assert result["capped_queries"] is None


def test_summarize_split_reports_cap_rate_when_metadata_exists():
    result = summarize_split(_result([[1, 2], [3, 4]], exact_tasks=1, hit_token_cap=True))
    assert result["capped_queries"] == 1
    assert result["cap_rate"] == 1.0


def test_cap_stats_reconstructs_per_query_counts_only_when_complete(tmp_path):
    log = tmp_path / "run.log"
    log.write_text(
        "[base-dev] 1/3 queries elapsed=1 gen_tokens=10 tok/s=10\n"
        "[base-dev] 2/3 queries elapsed=2 gen_tokens=2058 tok/s=10\n"
        "[base-dev] 3/3 queries elapsed=3 gen_tokens=2063 tok/s=10\n"
    )
    result = cap_stats_from_log(log, "base-dev", 3, 2048)
    assert result["capped_queries"] == 1
    assert result["cap_rate"] == 1 / 3
    assert cap_stats_from_log(log, "base-dev", 4, 2048) is None


def test_build_report_uses_dev_for_improvement_flag_not_holdout():
    run = {
        "status": "complete",
        "base_dev": _result([[1, 9], [3, 4]], exact_tasks=0),
        "dev": _result([[1, 2], [3, 4]], exact_tasks=1),
        "base_holdout30": _result([[1, 2], [3, 4]], exact_tasks=1),
        "holdout30": _result(None, exact_tasks=0),
    }
    report = build_report(run, Path("run.json"))
    assert report["dev_improved_exact_tasks"] is True
    assert report["comparisons"]["dev"]["exact_tasks_delta"] == 1
    assert report["comparisons"]["holdout30"]["exact_tasks_delta"] == -1
    assert "dev only" in report["selection_contract"]
