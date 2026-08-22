from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_gh200_w2048_gempo_transform_pool_replication.sh"


def test_transform_pool_is_equal_rollout_compute_and_reduced() -> None:
    text = SCRIPT.read_text()
    assert "--prompt-batch-size 8 --group-size 4" in text
    assert "--augmentation-views 2 --augmentation-view-mode row_aligned" in text
    assert "--view-credit-mode transform_pooled" in text
    assert '"gempo_population_group_size":8' in text
    assert '"rollout_rows_per_update":64' in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "fullsuite" not in text.lower() and "AIRV-8" in text


def test_transform_pool_freezes_gempo_and_symmetry_contract() -> None:
    text = SCRIPT.read_text()
    assert "--token-objective gempo" in text
    assert "--gempo-temperature 2 --gempo-negative-floor 0" in text
    assert "--generalization-advantage-coef 0 --local-advantage-coef 1" in text
    assert "seed in {820244,820245}" in text
    assert "color/horizontal transform-pooled" in text
