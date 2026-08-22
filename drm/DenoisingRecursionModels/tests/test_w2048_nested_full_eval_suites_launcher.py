from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1] / "scripts/build_w2048_nested_full_eval_suites.sh"
)


def test_nested_suite_builder_is_versioned_atomic_and_audited() -> None:
    text = SCRIPT.read_text()
    assert "nestedv1_aug32" in text or 'nestedv1"' in text
    assert "partial.$$" in text
    for budget in (8, 16, 32, 64, 128):
        assert f'build_suite {budget} "$OUT{budget}"' in text
    assert 'augmentation_rng_mode"] == "per_puzzle_v1"' in text
    assert 'nested_prefix_groups"] == 220' in text
    assert "audit_dataset_identifier_prefixes" in text


def test_nested_suite_builder_does_not_touch_gpu() -> None:
    text = SCRIPT.read_text()
    assert "evaluate_checkpoint.py" not in text
    assert "train_drm" not in text
