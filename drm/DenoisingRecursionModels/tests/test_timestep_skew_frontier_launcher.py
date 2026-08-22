from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / "scripts/run_gh200_w2048_timestep_skew_frontier.sh"
)


def test_timestep_frontier_is_support_selected_and_full_suite_evaluated() -> None:
    text = SCRIPT.read_text()
    assert "PSN_FORMAL_TERMINAL" in text
    assert "--prompts 94" in text
    assert "arc15_hard100=47,arc2_full120=47" in text
    assert "--max-prompts-per-task 3" in text
    assert "query_labels_loaded'] is False" in text
    for skew in ("0.5", "1", "2", "3", "4"):
        assert f"vocab_max:{skew}" in text
    assert "diffusion_inference_timestep_skew_exponent" in text
    assert "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising" in text
    assert 'evaluate_skew skew2 2 32' in text
    assert 'evaluate_skew "$SELECTED_ARM" "$SELECTED_SKEW" 32' in text
    assert "open_matched_airv128" in text


def test_timestep_frontier_preflights_before_cuda_work() -> None:
    text = SCRIPT.read_text()
    assert "DRM_PREFLIGHT_ONLY" in text
    assert "tests/test_diffusion_scheduler.py" in text
    assert "tests/test_rollout_temperature_frontier.py" in text
    assert "--throughput-screen-batches 4,8,16" in text
    assert "recommended_inference_batch" in text
