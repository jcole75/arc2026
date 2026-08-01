from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from clockfilm_memory_compute_match import (
    BASELINE_STEP,
    MECHANICS_MODEL_FILES,
    REQUIRED_ARMS,
    ProtocolError,
    _data_tree_sha256,
    _mechanics_code_paths,
    build_protocol,
    build_summary,
    file_sha256,
    nearest_parent_target,
    print_plan_tsv,
    tree_sha256,
    write_or_validate_protocol,
    write_or_validate_summary,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _metrics(accuracy: float) -> dict[str, object]:
    return {
        "metrics": {
            "all": {"accuracy": accuracy, "lm_loss": 1.0 - accuracy},
            "ARC/pass@1": accuracy / 2,
            "ARC/pass@2": accuracy / 1.5,
            "ARC/pass@32": accuracy,
        }
    }


def _report(
    *,
    source: Path,
    initial_step: int,
    final_step: int,
    seconds: float,
    max_steps: int,
) -> dict[str, object]:
    report: dict[str, object] = {
        "source": {"checkpoint": str(source.resolve())},
        "adaptation": {
            "fresh_stage_initial_step": initial_step,
            "optimizer_steps": final_step,
            "config": {
                "global_batch_size": 88,
                "optimizer": "muon",
                "lr": 0.0001,
                "muon_lr": 0.002,
                "muon_momentum": 0.95,
                "lr_warmup_steps": 0,
                "lr_min_ratio": 1.0,
                "seed": 0,
                "ema_rate": 0.999,
                "disable_compile": True,
                "save_optimizer_state": False,
                "epochs": 15000,
                "max_steps": max_steps,
            },
        },
        "runtime_seconds": {
            "training_loop_including_interval_saves": seconds,
        },
    }
    if initial_step:
        report["resume"] = {
            "checkpoint": "unused-for-mechanics-validation",
            "resumed_from_step": initial_step,
            "dataloader_position_exact": True,
        }
    return report


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, float]]:
    repo_root = tmp_path / "repo"
    mechanics_root = tmp_path / "mechanics"
    output_root = tmp_path / "compute"
    data_root = repo_root / "data" / "arc1_easy24_aug32"
    (data_root / "train").mkdir(parents=True)
    (data_root / "train" / "dataset.json").write_text(
        '{"sets": []}\n',
        encoding="utf-8",
    )

    for relative in MECHANICS_MODEL_FILES:
        path = repo_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {relative}\n", encoding="utf-8")
    shell_runner = repo_root / "scripts" / "run_clockfilm_memory_compute_matched.sh"
    shell_runner.parent.mkdir(parents=True, exist_ok=True)
    shell_runner.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    helper = repo_root / "scripts" / "clockfilm_memory_compute_match.py"
    helper.write_text("# helper\n", encoding="utf-8")

    config_names = {arm: f"cfg_{arm}" for arm in REQUIRED_ARMS}
    for name in config_names.values():
        config = repo_root / "configs" / f"{name}.yaml"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text("arch: {}\n", encoding="utf-8")

    dense_source = tmp_path / "dense.pt"
    clock_source = tmp_path / "clock.pt"
    dense_source.write_bytes(b"dense")
    clock_source.write_bytes(b"clock")

    cumulative_seconds = {
        "dense": 100.0,
        "attnres": 150.0,
        "clockfilm": 200.0,
        "clockfilm_attnres": 300.0,
        "clockfilm_predictive": 250.0,
    }
    for arm, cumulative in cumulative_seconds.items():
        source = dense_source if arm in ("dense", "attnres") else clock_source
        stage1 = mechanics_root / arm / "reports" / "finetune_report_step_250.json"
        stage2 = mechanics_root / arm / "reports" / "finetune_report_step_1000.json"
        _write_json(
            stage1,
            _report(
                source=source,
                initial_step=0,
                final_step=250,
                seconds=cumulative / 4,
                max_steps=250,
            ),
        )
        _write_json(
            stage2,
            _report(
                source=source,
                initial_step=250,
                final_step=1000,
                seconds=cumulative * 3 / 4,
                max_steps=1000,
            ),
        )
        state = mechanics_root / arm / "training_state_step_1000.pt"
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_bytes(f"state:{arm}".encode())
        _write_json(
            mechanics_root
            / arm
            / "eval_step_1000"
            / "step_1000"
            / "metrics.json",
            _metrics(0.4),
        )

    protocol = {
        "mechanics_batch": 88,
        "stage_steps": [250, 1000],
        "arms": list(REQUIRED_ARMS),
        "config_names": config_names,
        "dense_source_checkpoint": str(dense_source.resolve()),
        "dense_source_sha256": file_sha256(dense_source),
        "clock_source_checkpoint": str(clock_source.resolve()),
        "clock_source_sha256": file_sha256(clock_source),
        "data_path": str(data_root.resolve()),
        "data_tree_sha256": _data_tree_sha256(data_root),
        "adapt_epochs": 15000,
        "optimizer": "muon",
        "base_lr": 0.0001,
        "muon_lr": 0.002,
        "muon_momentum": 0.95,
        "seed": 0,
    }
    protocol["model_and_runner_tree_sha256"] = tree_sha256(
        _mechanics_code_paths(repo_root, config_names),
        repo_root,
    )
    _write_json(mechanics_root / "protocol.json", protocol)
    return repo_root, mechanics_root, output_root, cumulative_seconds


def test_nearest_parent_target_uses_deterministic_half_up_rounding() -> None:
    target, ideal, mismatch = nearest_parent_target(150.05, 100.0)
    assert target == 1501
    assert ideal == pytest.approx(1500.5)
    assert mismatch == pytest.approx(0.05)

    target, _, _ = nearest_parent_target(90.0, 100.0)
    assert target == BASELINE_STEP


def test_protocol_uses_cumulative_realized_times_and_exact_states(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_root, mechanics_root, output_root, _ = _fixture(tmp_path)
    protocol = build_protocol(
        repo_root=repo_root,
        mechanics_root=mechanics_root,
        output_root=output_root,
        expected_data_path=repo_root / "data" / "arc1_easy24_aug32",
    )

    targets = {
        row["name"]: row["parent_target_step"]
        for row in protocol["comparisons"]
    }
    assert targets == {
        "attnres_vs_dense": 1500,
        "clockfilm_attnres_vs_clockfilm": 1500,
        "clockfilm_predictive_vs_clockfilm": 1250,
    }
    for row in protocol["comparisons"]:
        state = Path(row["parent_training_state"])
        assert state.name == "training_state_step_1000.pt"
        assert state.is_file()

    print_plan_tsv(protocol)
    plan_lines = capsys.readouterr().out.splitlines()
    assert len(plan_lines) == 4
    assert all(
        len(line.split("\t")) == len(plan_lines[0].split("\t"))
        for line in plan_lines
    )

    protocol_path = write_or_validate_protocol(output_root, protocol)
    assert protocol_path.is_file()
    assert write_or_validate_protocol(output_root, protocol) == protocol_path

    changed = dict(protocol)
    changed["eval_batch"] = 1
    with pytest.raises(ProtocolError, match="protocol mismatch"):
        write_or_validate_protocol(output_root, changed)


def test_summary_reports_actual_time_mismatch_and_is_write_once(
    tmp_path: Path,
) -> None:
    repo_root, mechanics_root, output_root, _ = _fixture(tmp_path)
    protocol = build_protocol(
        repo_root=repo_root,
        mechanics_root=mechanics_root,
        output_root=output_root,
    )
    write_or_validate_protocol(output_root, protocol)

    extension_seconds = {
        "attnres_vs_dense": 49.8,
        "clockfilm_attnres_vs_clockfilm": 101.0,
        "clockfilm_predictive_vs_clockfilm": 49.0,
    }
    for comparison in protocol["comparisons"]:
        name = comparison["name"]
        target = comparison["parent_target_step"]
        output_dir = Path(comparison["output_dir"])
        output_dir.mkdir(parents=True)
        (output_dir / f"step_{target}").write_bytes(b"checkpoint")
        (output_dir / f"training_state_step_{target}.pt").write_bytes(b"state")
        report = _report(
            source=Path(comparison["parent_source_checkpoint"]),
            initial_step=1000,
            final_step=target,
            seconds=extension_seconds[name],
            max_steps=target,
        )
        report["resume"] = {
            "checkpoint": comparison["parent_training_state"],
            "resumed_from_step": 1000,
            "dataloader_position_exact": True,
        }
        _write_json(output_dir / "finetune_report.json", report)
        _write_json(
            Path(comparison["eval_dir"])
            / f"step_{target}"
            / "metrics.json",
            _metrics(0.5),
        )

    rows = build_summary(protocol)
    first = next(row for row in rows if row["comparison"] == "attnres_vs_dense")
    assert first["parent_total_training_seconds"] == pytest.approx(149.8)
    assert first["actual_time_mismatch_seconds"] == pytest.approx(-0.2)
    assert first["candidate_minus_parent_accuracy"] == pytest.approx(-0.1)

    json_path, tsv_path = write_or_validate_summary(output_root, rows)
    assert json_path.is_file()
    assert "actual_time_mismatch_seconds" in tsv_path.read_text(encoding="utf-8")
    assert write_or_validate_summary(output_root, rows) == (json_path, tsv_path)

    tsv_path.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ProtocolError, match="refusing to overwrite"):
        write_or_validate_summary(output_root, rows)


def test_protocol_rejects_non_b88_mechanics(tmp_path: Path) -> None:
    repo_root, mechanics_root, output_root, _ = _fixture(tmp_path)
    path = mechanics_root / "protocol.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    protocol["mechanics_batch"] = 64
    _write_json(path, protocol)

    with pytest.raises(ProtocolError, match="batch 88"):
        build_protocol(
            repo_root=repo_root,
            mechanics_root=mechanics_root,
            output_root=output_root,
        )
