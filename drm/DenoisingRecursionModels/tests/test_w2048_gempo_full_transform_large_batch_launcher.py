from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts/run_gh200_w2048_gempo_full_transform_large_batch.sh"


def test_large_batch_launcher_is_compute_matched_and_full_transform() -> None:
    text = SCRIPT.read_text()
    assert '--steps 33' in text
    assert '--prompt-batch-size 12' in text
    assert '--group-size 4' in text
    assert '--augmentation-views 2' in text
    assert '--augmentation-view-mode full' in text
    assert '--view-credit-mode transform_pooled' in text
    assert '--learning-rate 1.5e-6' in text
    assert "'total_rollout_rows':3168" in text
    assert "'baseline_total_rollout_rows':3200" in text
    assert "batch16_preflight" in text


def test_large_batch_launcher_preserves_protocol_and_evidence() -> None:
    text = SCRIPT.read_text()
    assert 'adaptive_support_leave_one_out_dev50_aug0_seed20260811' in text
    assert 'arc15_hard20_arc2_holdout30_aug8_seed20260810' in text
    assert '+evaluators.0.save_view_diagnostics=true' in text
    assert 'compare_arc_candidate_ranks.py' in text
    assert 'checkpoint_sha256' in text
    assert '820251|820252' in text
