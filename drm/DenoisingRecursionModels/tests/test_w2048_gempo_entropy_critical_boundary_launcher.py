from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts/run_gh200_w2048_gempo_entropy_critical_boundary.sh"


def test_critical_boundary_is_the_only_training_change() -> None:
    text = SCRIPT.read_text()
    for flag in (
        '--steps 50', '--prompt-batch-size 8', '--group-size 4',
        '--augmentation-views 2', '--augmentation-view-mode full',
        '--view-credit-mode transform_pooled', '--learning-rate 1e-6',
        '--token-objective gempo', '--gradient-boundaries 1',
        '--gradient-boundary-selection entropy_topk',
    ):
        assert flag in text
    assert "'total_rollout_rows':3200" in text


def test_critical_boundary_launcher_preserves_protocol_and_evidence() -> None:
    text = SCRIPT.read_text()
    assert 'adaptive_support_leave_one_out_dev50_aug0_seed20260811' in text
    assert 'arc15_hard20_arc2_holdout30_aug8_seed20260810' in text
    assert '+evaluators.0.save_view_diagnostics=true' in text
    assert 'compare_arc_candidate_ranks.py' in text
    assert 'checkpoint_sha256' in text
    assert '820253|820254' in text
