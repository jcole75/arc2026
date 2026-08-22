from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "monitor_gh200_w2048_conjoint_zero_shot_ensemble.sh"
)


def test_monitor_is_cpu_only_matched_and_fail_closed() -> None:
    source = SCRIPT.read_text()
    assert "source/airv32/step_1600000" in source
    assert "matched_control/airv32/step_1650000" in source
    assert "input_denoising_lite/airv32/step_1650000" in source
    assert "len(queries)==272" in source
    assert "'arc15_hard100': 100" in source
    assert "'arc2_full120': 172" in source
    assert "--expected-task-count 220 --expected-query-count 272" in source
    assert "primary_prespecified_method" in source
    assert "equal_source_vote" in source
    assert "--source-top-k 2" in source
    assert "nvidia-smi" not in source
    assert "CUDA_VISIBLE_DEVICES" not in source


def test_monitor_never_claims_grid_materialization() -> None:
    source = SCRIPT.read_text()
    assert "does not" in source
    assert "materialize a new submission" in source
