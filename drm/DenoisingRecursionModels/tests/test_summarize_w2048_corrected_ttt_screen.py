import json

import pytest

from scripts.summarize_w2048_corrected_ttt_screen import DEFAULT_ARMS, summarize


def _row(arm: str, p2: float) -> dict:
    return {
        "status": "complete",
        "arm": arm,
        "source_sha256": "abc",
        "batch": 32,
        "optimizer_steps": 414,
        "train_seed": 0,
        "effective_examples": 12510,
        "protocol": "dynamic online complete-task leave-one-out; fresh augmentation; no replay",
        "query_labels_loaded_by_ttt": False,
        "combined": {"pass@1": p2 - 0.01, "pass@2": p2, "pass@8": p2 + 0.01},
        "arc2_holdout30": {"pass@2": p2 / 2},
        "cell_accuracy": 0.8,
    }


def _screen(tmp_path):
    for index, arm in enumerate(DEFAULT_ARMS):
        root = tmp_path / arm
        root.mkdir()
        (root / "COMPLETE").touch()
        (root / "summary.json").write_text(json.dumps(_row(arm, 0.1 + index / 100)))


def test_selects_combined_top2_winner_and_reports_baseline_delta(tmp_path):
    _screen(tmp_path)
    result = summarize(tmp_path)
    assert result["winner"]["arm"] == "muon_0020"
    assert result["selection_uses_query_labels"] is True
    rows = {row["arm"]: row for row in result["rows"]}
    assert rows["adamatan_6e5"]["delta_vs_adamatan_6e5"]["pass@2"] == 0


def test_rejects_incomplete_or_mismatched_screen(tmp_path):
    _screen(tmp_path)
    (tmp_path / "muon_0020" / "COMPLETE").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        summarize(tmp_path)

    (tmp_path / "muon_0020" / "COMPLETE").touch()
    path = tmp_path / "muon_0020" / "summary.json"
    row = json.loads(path.read_text())
    row["batch"] = 64
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="not source/batch/step/seed matched"):
        summarize(tmp_path)
