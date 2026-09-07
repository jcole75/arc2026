from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = (ROOT / "scripts/run_local_nvarc_qwen2b_factorized_group30_adaptive_horizon.sh").read_text()
VERIFIER = (ROOT / "scripts/verify_nvarc_qwen2b_factorized_group30_adaptive_horizon.py").read_text()


def test_extension_runs_only_for_winning_128_endpoint() -> None:
    assert "factorized_lora2e3_plr3e2_ps8_s128" in RUNNER
    assert "EXTENSION_NOT_REQUIRED" in RUNNER
    assert "run_arm 160" in RUNNER and "run_arm 192" in RUNNER and "run_arm 256" in RUNNER
    assert "--prompt-steps 8" in RUNNER
    assert "env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH" in RUNNER
    assert 'touch "${RUN_ROOT}/FRONTIER_COMPLETE"' in RUNNER


def test_verifier_preserves_prediction_first_bracketing() -> None:
    assert "verified_prediction_only" in VERIFIER
    assert "verified_exact_schedule_prefix" in VERIFIER
    assert "score_submission" in VERIFIER
    assert 'result.get("score") is None' in VERIFIER
    assert '"solutions_opened_after_all_extension_predictions_frozen": True' in VERIFIER
    assert "endpoint_bracketed = int(selected[\"steps\"]) < 256" in VERIFIER
