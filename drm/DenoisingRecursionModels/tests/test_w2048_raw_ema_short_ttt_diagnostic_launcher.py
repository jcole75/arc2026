from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_raw_ema_short_ttt_diagnostic.sh"


def test_raw_ema_diagnostic_extracts_before_curve_cleanup() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    extraction = text.index("scripts/extract_raw_ttt_checkpoint.py")
    terminal_wait = text.index('CURVE/TTT_EXPOSURE_CURVE_TERMINAL')
    assert extraction < terminal_wait
    assert "training_state_step_800.pt" in text
    assert "step_800_raw" in text
    assert 'raw["ema"] is False' in text


def test_raw_ema_diagnostic_uses_reduced_airv8_and_cleans_loser() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert 'evaluators.0.pass_Ks=[1,2,5,8]' in text
    assert "global_batch_size=192" in text
    assert 'raw_outperforms_cross_lr_best' in text
    assert 'rm -f "$RAW"' in text
    assert "NONWINNING_RAW_CHECKPOINT_CLEANED" in text
