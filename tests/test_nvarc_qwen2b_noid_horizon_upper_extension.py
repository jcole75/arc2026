from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = (ROOT / "scripts/run_local_nvarc_qwen2b_noid_horizon_group30_upper_extension.sh").read_text()
VERIFIER = (ROOT / "scripts/verify_nvarc_qwen2b_noid_horizon_group30_upper_extension.py").read_text()
ADAPTIVE_WAITER = (ROOT / "scripts/wait_run_nvarc_qwen2b_factorized_horizon_group30_adaptive_extension.sh").read_text()
STAGE_WAITER = (ROOT / "scripts/wait_stage_nvarc_qwen2b_adaptive_horizon_to_gh200.sh").read_text()
ADAPTIVE_RUNNER = (ROOT / "scripts/run_local_nvarc_qwen2b_noid_horizon_group30_adaptive_extension.sh").read_text()
ADAPTIVE_VERIFIER = (ROOT / "scripts/verify_nvarc_qwen2b_noid_horizon_group30_adaptive_extension.py").read_text()


def test_noid_horizon_is_independent_and_extends_best_endpoint() -> None:
    assert "no_id_lora2e3_s256" in RUNNER
    assert "no_id_lora2e3_s512" in RUNNER
    assert "no_id_lora2e3_s1024" in RUNNER
    assert "--disable-prompt" in RUNNER
    assert "--prompt-steps 0" in RUNNER
    assert "solutions_not_opened_or_hashed" in RUNNER
    assert "noid_horizon_prefix_s128_s256.json" in RUNNER
    assert 'touch "${RUN_ROOT}/FAILED"' in RUNNER


def test_noid_verifier_recomputes_scores_and_detects_unbracketed_endpoint() -> None:
    assert "score_submission" in VERIFIER
    assert "solutions_opened_after_frontier_complete" in VERIFIER
    assert "endpoint_extension_required" in VERIFIER
    assert 'result.get("prompt_enabled") is False' in VERIFIER
    assert 'result.get("score") is None' in VERIFIER


def test_follow_on_gpu_jobs_wait_for_noid_frontier() -> None:
    assert '"${NOID}/VERIFY_COMPLETE"' in ADAPTIVE_WAITER
    assert '"test -f \'${NOID_REMOTE}/VERIFY_COMPLETE\'"' in STAGE_WAITER
    assert "INDEPENDENT_GROUPWISE_HORIZON_EXTENSION_REQUIRED" in STAGE_WAITER


def test_noid_adaptive_extension_is_conditional_and_fail_closed() -> None:
    assert "no_id_lora2e3_s2048" in ADAPTIVE_RUNNER
    assert "no_id_lora2e3_s4096" in ADAPTIVE_RUNNER
    assert "if [[ ${extend} == true ]]" in ADAPTIVE_RUNNER
    assert "--disable-prompt" in ADAPTIVE_RUNNER
    assert "endpoint_bracketed" in ADAPTIVE_VERIFIER
    assert "quality(score2048) > quality(previous)" in ADAPTIVE_VERIFIER
    assert 'touch "${RUN_ROOT}/FAILED"' in ADAPTIVE_RUNNER


def test_handoff_checks_noid_before_waiting_on_factorized_adaptive() -> None:
    assert STAGE_WAITER.index('"test -f \'${NOID_REMOTE}/VERIFY_COMPLETE\'"') < STAGE_WAITER.index(
        'while [[ ! -f "${ID_ROOT}/VERIFY_COMPLETE"'
    )
