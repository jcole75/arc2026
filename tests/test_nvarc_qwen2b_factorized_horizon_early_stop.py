from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = (ROOT / "scripts/finalize_nvarc_qwen2b_factorized_horizon_early_stop_s512.sh").read_text()
VERIFIER = (ROOT / "scripts/verify_nvarc_qwen2b_factorized_horizon_early_stop_s512.py").read_text()


def test_early_stop_is_label_free_and_requires_zero_valid_s512_decode() -> None:
    assert "solutions_not_opened_or_hashed':True" in RUNNER
    assert "a512['valid_decode_views'] == 0" in RUNNER
    assert "EARLY_STOP_PREDICTIONS_FROZEN" in RUNNER
    assert RUNNER.index('touch "${ROOT}/EARLY_STOP_PREDICTIONS_FROZEN"') < RUNNER.index(
        '"${PYTHON}" "${ANALYZER}"'
    )


def test_verifier_recomputes_scores_and_requires_aborted_s1024() -> None:
    assert "score_submission" in VERIFIER
    assert 'not (root / "factorized_lora2e3_plr3e2_ps128_s1024" / "COMPLETE").exists()' in VERIFIER
    assert 'decision.get("s512_valid_decode_views") == 0' in VERIFIER
    assert "solutions_opened_only_after_early_stop_predictions_frozen" in VERIFIER
