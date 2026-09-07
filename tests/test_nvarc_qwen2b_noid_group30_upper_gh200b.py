from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = (ROOT / "scripts/run_gh200b_nvarc_qwen2b_noid_group30_upper.sh").read_text()
VERIFIER = (ROOT / "scripts/verify_nvarc_qwen2b_noid_group30_upper_gh200b.py").read_text()


def test_runner_is_a_prediction_first_matched_no_id_frontier() -> None:
    assert "candidate_steps':[256,512,1024]" in RUNNER
    assert "--task-group-size 30" in RUNNER
    assert "--views 128 --train-views 4" in RUNNER
    assert "--decode-batch-size 64" in RUNNER
    assert "--lora-learning-rate 0.002" in RUNNER
    assert "--disable-prompt --prompt-steps 0" in RUNNER
    assert "env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH" in RUNNER
    assert RUNNER.index('touch "${RUN_ROOT}/FRONTIER_COMPLETE"') < RUNNER.index(
        '"${PYTHON}" "${ANALYZER}"'
    )
    assert RUNNER.count('env PYTHONPATH="${ROOT}/python-packages:${REPO}"') == 2


def test_runner_waits_for_accelerator_gate_and_audits_exact_schedules() -> None:
    assert 'while [[ ! -f "${PRIOR_GATE}/VERIFY_COMPLETE" ]]' in RUNNER
    assert '[[ ! -f "${PRIOR_GATE}/FAILED" ]]' in RUNNER
    assert "schedule_s256_s512.json" in RUNNER
    assert "schedule_s512_s1024.json" in RUNNER
    assert 'touch "${RUN_ROOT}/SCHEDULE_AUDITS_COMPLETE"' in RUNNER
    assert 'touch "${RUN_ROOT}/FAILED"' in RUNNER
    assert "local steps=$1\n  local label=no_id_lora2e3_s${steps}\n  local output=${RUN_ROOT}/${label}" in RUNNER


def test_verifier_recomputes_scores_and_enforces_no_id_contract() -> None:
    assert "score_submission" in VERIFIER
    assert 'result.get("prompt_enabled") is False' in VERIFIER
    assert 'int(result.get("prompt_steps",-1))==0' in VERIFIER
    assert 'result.get("score") is None' in VERIFIER
    assert 'audit.get("status")=="verified_prediction_only"' in VERIFIER
    assert "solutions_opened_after_predictions_frozen" in VERIFIER
    assert "endpoint_extension_required" in VERIFIER
