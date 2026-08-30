import json
from pathlib import Path

from scripts.run_rma_reconstruction_calibration import build_command


def test_build_command_uses_fixed_query_blind_protocol(tmp_path: Path) -> None:
    report = tmp_path / "stage" / "finetune_report.json"
    report.parent.mkdir()
    report.write_text(
        json.dumps(
            {
                "adaptation": {
                    "config": {"data_paths": str(tmp_path / "data"), "seed": 43}
                }
            }
        ),
        encoding="utf-8",
    )
    row = {
        "report": str(report),
        "optimizer_steps": 400,
        "result": "result",
        "arm": "arm",
    }

    command = build_command(row, tmp_path / "output", batch_size=64)

    assert "--split" in command
    assert command[command.index("--split") + 1] == "train"
    assert "--skip-evaluators" in command
    assert "global_batch_size=64" in command
    assert "augment_train=false" in command
    assert "eval_seed=4242" in command
    assert "arch.refinement_memory_freeze_updates_at_eval=true" in command
    assert "arch.refinement_memory_suppress_support_prefix=true" in command


def test_build_command_can_save_structural_analysis_payload(tmp_path: Path) -> None:
    report = tmp_path / "stage" / "finetune_report.json"
    report.parent.mkdir()
    report.write_text(
        json.dumps(
            {
                "adaptation": {
                    "config": {"data_paths": str(tmp_path / "data"), "seed": 43}
                }
            }
        ),
        encoding="utf-8",
    )
    row = {
        "report": str(report),
        "optimizer_steps": 400,
        "result": "result",
        "arm": "arm",
    }

    command = build_command(
        row, tmp_path / "output", batch_size=64, save_predictions=True
    )

    assert "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" in command


def test_build_command_applies_memory_intervention(tmp_path: Path) -> None:
    report = tmp_path / "stage" / "finetune_report.json"
    report.parent.mkdir()
    report.write_text(
        json.dumps(
            {
                "adaptation": {
                    "config": {"data_paths": str(tmp_path / "data"), "seed": 143}
                }
            }
        ),
        encoding="utf-8",
    )
    row = {
        "report": str(report),
        "optimizer_steps": 400,
        "result": "result",
        "arm": "arm",
    }

    shuffled = build_command(
        row, tmp_path / "shuffled", batch_size=64, condition="shuffled"
    )
    no_read = build_command(
        row, tmp_path / "no_read", batch_size=64, condition="no_read"
    )

    assert "arch.refinement_memory_shuffle_code_at_eval=true" in shuffled
    assert "arch.refinement_memory_disable_read_at_eval=true" in no_read


def test_build_command_can_save_paired_losses(tmp_path: Path) -> None:
    report = tmp_path / "stage" / "finetune_report.json"
    report.parent.mkdir()
    report.write_text(
        json.dumps(
            {
                "adaptation": {
                    "config": {"data_paths": str(tmp_path / "data"), "seed": 143}
                }
            }
        ),
        encoding="utf-8",
    )
    row = {
        "report": str(report),
        "optimizer_steps": 400,
        "result": "result",
        "arm": "arm",
    }

    command = build_command(
        row, tmp_path / "output", batch_size=64, save_per_example_losses=True
    )

    assert "eval_save_outputs=[per_example_lm_loss,puzzle_identifiers]" in command
