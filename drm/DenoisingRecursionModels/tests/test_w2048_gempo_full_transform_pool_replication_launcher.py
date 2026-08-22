from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_gh200_w2048_gempo_full_transform_pool_replication.sh"


def test_full_transform_pool_is_matched_and_reduced() -> None:
    text = SCRIPT.read_text()
    assert "--prompt-batch-size 8 --group-size 4" in text
    assert "--augmentation-views 2 --augmentation-view-mode full" in text
    assert "--view-credit-mode transform_pooled" in text
    assert '"gempo_population_group_size":8' in text
    assert '"rollout_rows_per_update":64' in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "fullsuite" not in text.lower() and "AIRV-8" in text


def test_full_transform_pool_requires_positive_confirmation() -> None:
    text = SCRIPT.read_text()
    assert "TRANSFORM_POOL_CONFIRMED" in text
    assert 'x["advance_full_transform_pool"] is True' in text
    assert "seed in {820246,820247,820249,820250}" in text
    assert "--gempo-temperature 2 --gempo-negative-floor 0" in text
