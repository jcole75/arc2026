from __future__ import annotations

from pathlib import Path
import subprocess


def test_confidence_reference_launcher_is_conditional_and_causally_paired() -> None:
    launcher = (
        Path(__file__).parents[1]
        / "scripts"
        / "run_gh200_w2048_confidence_reference_scheduler_rl.sh"
    )
    source = launcher.read_text(encoding="utf-8")

    subprocess.run(["bash", "-n", str(launcher)], check=True)
    assert "REVOCABLE_SCHEDULER_RL_COMPLETE" in source
    assert "REMEDI_SCHEDULER_RL_COMPLETE" in source
    assert "LATENT_UPM_SCHEDULER_RL_COMPLETE" in source
    assert "no prior learned scheduler strictly beats confidence" in source
    assert "--confidence-reference-temperature" in source
    assert "--reference-kl-coef" in source
    assert "train_arm beta0 0" in source
    assert "train_arm beta1e4" in source
    assert "--save-initial-checkpoint" in source
    assert "torch.testing.assert_close" in source
    assert "stochastic_reference" in source
    assert "deterministic_confidence" in source
    assert "CONFIDENCE_REFERENCE_SCHEDULER_COMPLETE" in source


def test_confidence_reference_monitor_restarts_until_terminal_marker() -> None:
    monitor = (
        Path(__file__).parents[1]
        / "scripts"
        / "monitor_w2048_confidence_reference_scheduler.sh"
    )
    source = monitor.read_text(encoding="utf-8")

    subprocess.run(["bash", "-n", str(monitor)], check=True)
    assert "CONFIDENCE_REFERENCE_SCHEDULER_COMPLETE" in source
    assert "retrying in 60s" in source
    assert "run_gh200_w2048_confidence_reference_scheduler_rl.sh" in source
