from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from compare_qwen35_arc_lora_runs import build_comparison, paired_split


def _split(predictions):
    rows = []
    for index, prediction in enumerate(predictions):
        target = [[index + 1]]
        rows.append(
            {
                "task_id": f"t{index}",
                "test_index": 0,
                "view": 0,
                "prediction": prediction,
                "target": target,
                "exact": prediction == target,
                "parsed": prediction is not None,
            }
        )
    return {
        "rows": len(rows),
        "exact_rows": sum(row["exact"] for row in rows),
        "parse_rows": sum(row["parsed"] for row in rows),
        "tasks": len(rows),
        "exact_tasks": sum(row["exact"] for row in rows),
        "elapsed_seconds": 1.0,
        "generated_tokens": 1,
        "rows_detail": rows,
    }


def test_paired_split_reports_directional_exact_and_cell_changes():
    base = _split([[[1]], [[9]], [[3]]])
    candidate = _split([[[8]], [[2]], [[3]]])
    result = paired_split(base, candidate)
    assert result["query_transitions"] == {
        "both_exact": 1,
        "base_only": 1,
        "candidate_only": 1,
        "neither": 0,
    }
    assert result["exact_task_delta"] == 0
    assert result["cell_accuracy_delta"] == 0.0
    assert result["changed_predictions"] == 2


def test_build_comparison_selects_on_dev_not_holdout():
    base = {"status": "complete", "dev": _split([[[9]]]), "holdout30": _split([[[1]]])}
    candidate = {"status": "complete", "dev": _split([[[1]]]), "holdout30": _split([[[9]]])}
    report = build_comparison(base, candidate, Path("r16.json"), Path("r32.json"))
    assert report["selection"] == "candidate"
    assert report["holdout_used_for_selection"] is False


def test_paired_split_rejects_different_targets_or_keys():
    base = _split([[[1]]])
    candidate = _split([[[1]]])
    candidate["rows_detail"][0]["task_id"] = "different"
    with pytest.raises(ValueError, match="keys differ"):
        paired_split(base, candidate)
