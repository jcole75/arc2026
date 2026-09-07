from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = (ROOT / "scripts/run_local_nvarc_qwen2b_factorized_group30_refined_horizon.sh").read_text()
VERIFIER = (ROOT / "scripts/verify_nvarc_qwen2b_factorized_group30_refined_horizon.py").read_text()


def test_refined_horizon_fills_gap_above_verified_s64() -> None:
    assert "candidate_steps':[80,96,128]" in RUNNER
    assert "run_arm 80\nrun_arm 96\nrun_arm 128" in RUNNER
    assert "--prompt-steps 8" in RUNNER
    assert "--task-group-size 30 --views 128" in RUNNER
    assert "env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH" in RUNNER
    assert RUNNER.index('touch "${RUN_ROOT}/FRONTIER_COMPLETE"') < RUNNER.index('"${PYTHON}" "${ANALYZER}"')


def test_verifier_selects_across_parent_s64_and_new_arms() -> None:
    assert 'BASELINE = "factorized_lora2e3_plr3e2_ps8_s64"' in VERIFIER
    assert "score_submission" in VERIFIER
    assert "solutions_opened_after_new_predictions_frozen" in VERIFIER
    assert "schedule_s64_s80.json" in VERIFIER
