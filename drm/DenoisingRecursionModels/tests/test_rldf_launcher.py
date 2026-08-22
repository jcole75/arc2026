from pathlib import Path


def test_rldf_fullsuite_launcher_is_serialized_matched_and_auditable() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint_rldf_fullsuite.sh"
    ).read_text(encoding="utf-8")

    assert "DPS_FULLSUITE_TERMINAL" in source
    assert "ARMS=(weighted_action rldf_threshold02 rldf_threshold06)" in source
    assert "--gradient-boundary-selection rldf_weighted" in source
    assert "--rldf-sampling-temperature 1.0" in source
    assert "train_arm weighted_action 0.0 0.2" in source
    assert "train_arm rldf_threshold02 1.0 0.2" in source
    assert "train_arm rldf_threshold06 1.0 0.6" in source
    assert "--optimizer adamw --learning-rate 1e-6" in source
    assert "arc15_hard100_arc2_full120_aug0" in source
    assert "arc15_hard100_arc2_full120_aug32" in source
    assert "arc15_hard100_arc2_full120_aug128" in source
    assert "selection_uses_query_labels':True" in source
    assert "RLDF_FULLSUITE_TERMINAL" in source


def test_rldf_launcher_records_paper_and_released_config_difference() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint_rldf_fullsuite.sh"
    ).read_text(encoding="utf-8")

    assert "paper_training_timesteps=16" in source
    assert "drm_retained_boundaries=4" in source
    assert "paper_probability_threshold=0.2" in source
    assert "released_config_probability_threshold=0.6" in source
    assert "7abd99b79f20175aff3f5082501eb5b43333bad9" in source
    assert "not masked-CTMC exact" in source
