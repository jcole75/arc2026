from pathlib import Path


def test_consensus_monitor_is_posthoc_and_covers_every_airv32_arm() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "monitor_gh200_w2048_conjoint_consensus_calibration.sh"
    ).read_text(encoding="utf-8")

    assert "CONJOINT_50K_FULL_EVAL_COMPLETE" in launcher
    assert "analyze_airv_consensus_calibration.py" in launcher
    assert "consensus_calibration_airv32.json" in launcher
    assert "CONSENSUS_CALIBRATION_COMPLETE" in launcher
    for arm in (
        "source_ttt0:zero_shot:source:1600000",
        "control_ttt0:zero_shot:matched_control:1650000",
        "conjoint_ttt0:zero_shot:input_denoising_lite:1650000",
        "source_post_ttt:post_ttt:source:6250",
        "control_post_ttt:post_ttt:matched_control:6250",
        "conjoint_clean_post_ttt:post_ttt:input_denoising_lite_no_aux:6250",
        "conjoint_annealed_post_ttt:post_ttt:input_denoising_lite_annealed_aux:6250",
        "conjoint_fixed_post_ttt:post_ttt:input_denoising_lite_continued_aux:6250",
    ):
        assert arm in launcher


def test_consensus_monitor_conditionally_matches_airv128_arms() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "monitor_gh200_w2048_conjoint_consensus_calibration.sh"
    ).read_text(encoding="utf-8")

    assert "airv128_decision.json" in launcher
    assert "consensus_calibration_airv128.json" in launcher
    airv128 = launcher.split("run_calibration 128", 1)[1]
    assert "control_post_ttt" in airv128
    assert "conjoint_clean_post_ttt" in airv128
    assert "conjoint_annealed_post_ttt" in airv128
    assert "conjoint_fixed_post_ttt" in airv128
    assert "consensus_calibration_cross_budget.json" in launcher
    assert "--pair control=control32,control128" in launcher
    assert "--pair conjoint_annealed=annealed32,annealed128" in launcher
