from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_gh200_nvarc_qwen2b_groupwise_support_strata_frontier.sh"


def test_driver_waits_for_verified_long_run_and_verified_horizon() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert '"${LONG_ROOT}/verification/VERIFY_COMPLETE"' in source
    assert 'assert x["status"] == "verified"' in source
    assert '"selection_sha256":digest(os.environ["SELECTION"])' in source
    assert '"verified_long_run_sha256":digest(os.environ["LONG_VERIFICATION"])' in source
    assert '"${VERIFIER}" --root' in source
    assert 'touch "${RUN_ROOT}/verification/VERIFY_COMPLETE"' in source


def test_driver_has_matched_model_and_id_arms() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for arm in (
        "original_no_id",
        "continued_no_id",
        "continued_factorized_model_no_id",
        "continued_factorized_fresh_projected_ids",
    ):
        assert f"run_strata {arm} " in source
    assert "scaled_lr" in source
    assert "--train-views 4" in source
    assert "--views 128" in source


def test_driver_preserves_prediction_only_boundary() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "export -n SOLUTIONS" in source
    assert "env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH" in source
    assert 'touch "${RUN_ROOT}/FRONTIER_COMPLETE"' in source
    marker = source.index('touch "${RUN_ROOT}/FRONTIER_COMPLETE"')
    scoring = source.index('"${ANALYZER}" --root')
    assert marker < scoring
