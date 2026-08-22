import json

import pytest

from scripts import run_qwen4b_original_nvarc_mix_confirmation as confirmation
from scripts.run_qwen4b_original_nvarc_mix_confirmation import CONFIRM_STEPS, SEEDS


def test_confirmation_has_two_independent_seeds_and_longer_budget() -> None:
    assert SEEDS == (43, 44)
    assert CONFIRM_STEPS > 300


def test_confirmation_requires_full_original_corpus(tmp_path, monkeypatch) -> None:
    manifest = {
        "status": "complete",
        "version": "drm-qwen4b-original-nvarc-v1-parent-clean",
        "source": {
            "expected_total_rows": 3_255_481,
            "historical_color_permutation_bug_preserved": True,
        },
        "lineage_filter": {
            "rows_before": 3_255_481,
            "eligible_rows": 2_816_728,
            "rows_parent_excluded": 438_753,
        },
        "selection": {"algorithm": "all_eligible", "max_families": None},
        "total_families": 2_816_728,
    }
    (tmp_path / "mixture_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(confirmation, "ORIGINAL", tmp_path)

    assert confirmation.full_original_data_gate()["total_families"] == 2_816_728

    manifest["selection"]["max_families"] = 262_144
    (tmp_path / "mixture_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="all eligible"):
        confirmation.full_original_data_gate()
