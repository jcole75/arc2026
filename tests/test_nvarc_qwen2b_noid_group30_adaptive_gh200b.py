from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = (ROOT / "scripts/run_gh200b_nvarc_qwen2b_noid_group30_adaptive.sh").read_text()
VERIFIER = (ROOT / "scripts/verify_nvarc_qwen2b_noid_group30_adaptive_gh200b.py").read_text()


def test_runner_is_conditional_prediction_first_and_gh200_compatible() -> None:
    assert '"endpoint_extension_required"' in RUNNER
    assert "EXTENSION_NOT_REQUIRED" in RUNNER
    assert "_gh200_compat.py" in RUNNER
    assert "--disable-prompt --prompt-steps 0" in RUNNER
    assert "run_arm 2048" in RUNNER
    assert "if [[ ${run4096} == true ]]" in RUNNER
    assert "env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH" in RUNNER
    assert 'touch "${RUN_ROOT}/FRONTIER_COMPLETE"' in RUNNER


def test_verifier_recomputes_scores_and_bracketing() -> None:
    assert "score_submission" in VERIFIER
    assert "verified_prediction_only" in VERIFIER
    assert "verified_exact_schedule_prefix" in VERIFIER
    assert 'result.get("score") is None' in VERIFIER
    assert '"solutions_opened_only_after_each_candidate_was_frozen": True' in VERIFIER
    assert '"endpoint_bracketed": endpoint' in VERIFIER
