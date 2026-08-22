from scripts.summarize_conjoint_training_history import (
    fetch_wandb_history,
    summarize_history,
    wandb_history_keys,
)


def _row(step: int, accuracy: float, loss: float) -> dict[str, float]:
    return {
        "_step": step,
        "train/input_denoising_reconstruction_accuracy": accuracy,
        "train/input_denoising_reconstruction_loss": loss,
        "train/input_denoising_reconstruction_weight": 0.03,
    }


def test_summarize_history_uses_fixed_milestone_boundaries() -> None:
    report = summarize_history(
        [
            _row(100, 0.1, 1.0),
            _row(5_000, 0.5, 0.5),
            _row(5_100, 0.7, 0.3),
            _row(7_000, 0.9, 0.1),
        ],
        start_step=0,
        milestone_steps=5_000,
        trailing_steps=1_000,
    )

    first, second = report["milestones"]
    assert first["complete"] is True
    assert first["logged_points"] == 2
    assert first["means"]["train/input_denoising_reconstruction_accuracy"] == 0.3
    assert second["complete"] is False
    assert second["target_end_step"] == 10_000
    assert second["logged_points"] == 2
    assert report["early_window"]["logged_points"] == 1
    assert report["late_window"]["logged_points"] == 1


def test_summarize_history_filters_precontinuation_and_nonfinite_values() -> None:
    report = summarize_history(
        [
            _row(1_599_950, 1.0, 0.0),
            _row(1_600_050, float("nan"), 1.2),
            _row(1_600_100, 0.4, 0.8),
        ],
        start_step=1_600_000,
    )

    assert report["logged_points"] == 2
    means = report["milestones"][0]["means"]
    assert means["train/input_denoising_reconstruction_accuracy"] == 0.4
    assert means["train/input_denoising_reconstruction_loss"] == 1.0
    assert means["train/input_denoising_weighted_aux_loss"] == 0.03


def test_wandb_history_keys_exclude_locally_derived_metrics() -> None:
    keys = wandb_history_keys()
    assert "train/input_denoising_reconstruction_loss" in keys
    assert "train/input_denoising_weighted_aux_loss" not in keys


def test_summarize_history_can_stop_at_an_exact_checkpoint() -> None:
    report = summarize_history(
        [_row(4_950, 0.5, 0.5), _row(5_000, 0.6, 0.4), _row(5_050, 0.9, 0.1)],
        start_step=0,
        end_step=5_000,
    )
    assert report["latest_step"] == 5_000
    assert report["logged_points"] == 2
    assert len(report["milestones"]) == 1
    assert report["milestones"][0]["complete"] is True


def test_wandb_history_falls_back_when_arm_specific_keys_are_absent() -> None:
    class FakeRun:
        def __init__(self) -> None:
            self.calls = []

        def history(self, **kwargs):
            self.calls.append(kwargs)
            if "keys" in kwargs:
                return []
            return [{"_step": 1_605_000, "train/accuracy": 0.9}]

    run = FakeRun()
    rows = fetch_wandb_history(run, samples=100_000)

    assert rows == [{"_step": 1_605_000, "train/accuracy": 0.9}]
    assert run.calls[0]["keys"] == wandb_history_keys()
    assert "keys" not in run.calls[1]
