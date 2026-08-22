from pathlib import Path


def test_rltt_launcher_is_matched_and_gated() -> None:
    launcher = Path("scripts/run_gh200_w2048_rltt.sh").read_text()
    assert "test -f \"$PREREQUISITE\"" in launcher
    assert "--latent-loop-credit-coef 1" in launcher
    assert "--latent-loop-weighting uniform" in launcher
    assert "--steps \"$RL_STEP\" --prompt-batch-size 8 --group-size 4" in launcher
    assert "--augmentation-views 2 --augmentation-view-mode full" in launcher
    assert "--optimizer adamw --learning-rate 1e-6 --sft-coef 0.25" in launcher
    assert "CONTROL_METRICS=\"$FACTORIAL_RUN/evals/matched_control" in launcher
    assert "arc15_hard100" in launcher and "arc2_full120" in launcher
    assert "touch \"$RUN_ROOT/RLTT_COMPLETE\"" in launcher
