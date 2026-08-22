from pathlib import Path


def test_delta_launcher_is_support_only_zero_update_and_serialized() -> None:
    root = Path(__file__).parents[1]
    launcher = (root / "scripts" / "run_local_w2048_delta_token_credit.sh").read_text(
        encoding="utf-8"
    )
    assert "SELF_REWARDING_SMC_DIAGNOSTIC_COMPLETE" in launcher
    assert "diagnose_delta_token_credit.py" in launcher
    assert "--max-prompts 94" in launcher
    assert "--group-size 4" in launcher
    assert "--rollout-inference-steps 16" in launcher
    assert '"query_labels_loaded": False' in launcher
    assert '"optimizer_updates": 0' in launcher
    assert '94 * 4 * 16' in launcher
    assert "WANDB_MODE=disabled" in launcher
    assert "DELTA_TOKEN_CREDIT_DIAGNOSTIC_COMPLETE" in launcher


def test_delta_launcher_uses_external_artifact_roots() -> None:
    launcher = (
        Path(__file__).parents[1]
        / "scripts"
        / "run_local_w2048_delta_token_credit.sh"
    ).read_text(encoding="utf-8")
    assert "/media/jcole75/8T" in launcher
    assert "findmnt" in launcher
    assert "arc2026-runs/drm_w2048_delta_token_credit_20260810" in launcher
    assert "arc2026-cache" in launcher
