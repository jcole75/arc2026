from pathlib import Path


def test_spatial_frontier_launcher_is_compute_matched_and_dev50() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts/run_gh200_w2048_spatial_frontier_screen.sh"
    ).read_text(encoding="utf-8")
    assert "for mode in random historical_confidence spatial_frontier" in launcher
    assert 'arch.diffusion_inference_spatial_frontier="$frontier"' in launcher
    assert 'arch.diffusion_inference_confidence_masking="$confidence"' in launcher
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in launcher
    assert "arc15_hard20_arc2_holdout30_aug32_seed20260810" in launcher
    assert 'len(diagnostics["queries"]) == 70' in launcher
    assert 'len(submission) == 50' in launcher
    assert '"arc15_hard20": 20' in launcher
    assert '"arc2_holdout30": 50' in launcher
    assert '"equal_model_forward_count": True' in launcher
    assert '"zero_update": True' in launcher
    assert '"selection_uses_query_labels": True' in launcher
    assert 'evaluate_mode random 32' in launcher
    assert 'evaluate_mode spatial_frontier 32' in launcher
    assert "SPATIAL_FRONTIER_SCREEN_COMPLETE" in launcher


def test_spatial_frontier_launcher_audits_symmetry_implementation() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts/run_gh200_w2048_spatial_frontier_screen.sh"
    ).read_text(encoding="utf-8")
    assert "connected_component_confidence_seeds" in launcher
    assert "spatial_frontier_keep_mask" in launcher
    assert "8-connected seeds plus Chebyshev dilation" in launcher
    assert "diffusion_inference_spatial_frontier" in launcher
    assert 'WAIT_MARKER="${DRM_WAIT_MARKER:-}"' in launcher
    assert "predecessor complete; waiting for its CUDA context to exit" in launcher
    assert "drm_w2048_inference_batch_screen_20260810" in launcher
    assert '"recommended_inference_batch"' in launcher
