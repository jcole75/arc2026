from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from dense_prior_compute_match import (
    BASELINE_STEP,
    COMPUTE_MATCH_CODE_FILES,
    MECHANICS_MODEL_FILES,
    ProtocolError,
    _composed_config_sha256,
    _data_tree_sha256,
    _mechanics_code_paths,
    _metric_values,
    build_protocol,
    build_summary,
    file_sha256,
    nearest_dense_target,
    print_plan_tsv,
    tree_sha256,
    write_or_validate_protocol,
    write_or_validate_summary,
)
from experiment_runtime_fingerprint import build_runtime_fingerprint


ARMS = ("dense", "grid", "edit", "fusion", "fast")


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
            "ARC/pass@2": accuracy * 0.75,
            "ARC/pass@32": accuracy,
        }
    }


def test_metric_values_excludes_reserved_padding_views(tmp_path: Path) -> None:
    metrics_path = tmp_path / "step_1000" / "metrics.json"
    _write_json(metrics_path, _metrics(0.99))
    predictions_path = metrics_path.parent / "predictions" / "all_preds.pt"
    predictions_path.parent.mkdir(parents=True)
    torch.save(
        {
            "preds": torch.tensor([[2, 2], [2, 3]]),
            "labels": torch.tensor([[2, 2], [2, 2]]),
            "puzzle_identifiers": torch.tensor([0, 17]),
        },
        predictions_path,
    )

    values = _metric_values(metrics_path)

    assert values["accuracy"] == pytest.approx(0.5)
    assert values["lm_loss"] == pytest.approx(0.01)


def _config(*, max_steps: int) -> dict[str, object]:
    return {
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
    }


def _report(
    *,
    source: Path,
    initial_step: int,
    final_step: int,
    seconds: float,
    resume_state: Path | None = None,
    intermediate_recovery_save_seconds: float = 0.0,
) -> dict[str, object]:
    recovery_snapshots: list[dict[str, object]] = []
    if intermediate_recovery_save_seconds:
        recovery_snapshots.append(
            {
                "optimizer_step": initial_step + (final_step - initial_step) // 2,
                "save_seconds": intermediate_recovery_save_seconds,
            }
        )
    recovery_snapshots.append(
        {
            "optimizer_step": final_step,
            "save_seconds": 0.01,
        }
    )
    timing_window_seconds = seconds + intermediate_recovery_save_seconds
    report: dict[str, object] = {
        "source": {"checkpoint": str(source.resolve())},
        "adaptation": {
            "fresh_stage_initial_step": initial_step,
            "optimizer_steps": final_step,
            "config": _config(max_steps=final_step),
            "recovery_snapshots": recovery_snapshots,
        },
        "timing_window": {
            "seconds": timing_window_seconds,
            "start_optimizer_step": initial_step,
            "measured_optimizer_steps": final_step - initial_step,
            "warmup_optimizer_steps": 0,
            "synchronized_at_boundaries": True,
            "includes_dataloader_wait": True,
            "includes_interval_saves": True,
        },
        "runtime_seconds": {
            "training_loop_including_interval_saves": (timing_window_seconds + 0.01),
        },
    }
    if resume_state is not None:
        report["resume"] = {
            "checkpoint": str(resume_state.resolve()),
            "resumed_from_step": initial_step,
            "dataloader_position_exact": True,
        }
    return report


def _fixture(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path, dict[str, float]]:
    repo_root = tmp_path / "repo"
    mechanics_root = tmp_path / "mechanics"
    output_root = tmp_path / "compute"
    data_root = repo_root / "data" / "arc1_easy24_aug32"
    (data_root / "train").mkdir(parents=True)
    (data_root / "train" / "dataset.json").write_text(
        '{"sets": []}\n',
        encoding="utf-8",
    )

    all_code_files = set(MECHANICS_MODEL_FILES) | set(COMPUTE_MATCH_CODE_FILES)
    for relative in all_code_files:
        path = repo_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative == "scripts/experiment_runtime_fingerprint.py":
            source = (
                Path(__file__).resolve().parents[1]
                / "scripts"
                / "experiment_runtime_fingerprint.py"
            )
            path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            path.write_text(f"# {relative}\n", encoding="utf-8")

    config_names = {arm: f"cfg_{arm}" for arm in ARMS}
    for index, name in enumerate(config_names.values()):
        config = repo_root / "configs" / f"{name}.yaml"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(f"arm_index: {index}\n", encoding="utf-8")

    dense_source = tmp_path / "dense.pt"
    dense_source.write_bytes(b"dense-source")
    cumulative_seconds = {
        "dense": 100.0,
        "grid": 150.0,
        "edit": 150.0,
        "fusion": 125.05,
        "fast": 90.0,
    }
    accuracies = {
        "dense": 0.4,
        "grid": 0.5,
        "edit": 0.45,
        "fusion": 0.55,
        "fast": 0.35,
    }
    for arm, cumulative in cumulative_seconds.items():
        arm_root = mechanics_root / arm
        state250 = arm_root / "training_state_step_250.pt"
        state1000 = arm_root / "training_state_step_1000.pt"
        checkpoint1000 = arm_root / "step_1000"
        state250.parent.mkdir(parents=True, exist_ok=True)
        state250.write_bytes(f"state250:{arm}".encode())
        state1000.write_bytes(f"state1000:{arm}".encode())
        checkpoint1000.write_bytes(f"checkpoint:{arm}".encode())
        _write_json(
            arm_root / "reports" / "finetune_report_step_250.json",
            _report(
                source=dense_source,
                initial_step=0,
                final_step=250,
                seconds=cumulative / 4,
            ),
        )
        _write_json(
            arm_root / "reports" / "finetune_report_step_1000.json",
            _report(
                source=dense_source,
                initial_step=250,
                final_step=1000,
                seconds=cumulative * 3 / 4,
                resume_state=state250,
            ),
        )
        _write_json(
            arm_root / "eval_step_1000" / "step_1000" / "metrics.json",
            _metrics(accuracies[arm]),
        )

    protocol = {
        "schema_version": 2,
        "arms": list(ARMS),
        "config_names": config_names,
        "composed_config_sha256": _composed_config_sha256(repo_root, config_names),
        "dense_source_checkpoint": str(dense_source.resolve()),
        "dense_source_sha256": file_sha256(dense_source),
        "data_path": str(data_root.resolve()),
        "data_tree_sha256": _data_tree_sha256(data_root),
        "mechanics_batch": 88,
        "eval_batch": 256,
        "stage_steps": [250, 1000],
        "adapt_epochs": 15000,
        "checkpoint_every": 250,
        "recovery_keep": 5,
        "run_eval": True,
        "optimizer": "muon",
        "base_lr": 0.0001,
        "muon_lr": 0.002,
        "muon_momentum": 0.95,
        "seed": 0,
        "runtime_fingerprint": build_runtime_fingerprint(
            repo_root,
            require_muon=True,
        ),
    }
    protocol["model_and_runner_tree_sha256"] = tree_sha256(
        _mechanics_code_paths(repo_root, config_names),
        repo_root,
    )
    _write_json(mechanics_root / "protocol.json", protocol)
    return repo_root, mechanics_root, output_root, dense_source, cumulative_seconds


def test_nearest_dense_target_is_half_up_and_reachable() -> None:
    target, ideal, mismatch = nearest_dense_target(150.05, 100.0)
    assert target == 1501
    assert ideal == pytest.approx(1500.5)
    assert mismatch == pytest.approx(0.05)

    target, ideal, mismatch = nearest_dense_target(90.0, 100.0)
    assert target == BASELINE_STEP
    assert ideal == pytest.approx(900.0)
    assert mismatch == pytest.approx(10.0)


def test_recovery_save_overhead_does_not_change_compute_target(
    tmp_path: Path,
) -> None:
    repo_root, mechanics_root, output_root, _, _ = _fixture(tmp_path)
    before = build_protocol(
        repo_root=repo_root,
        mechanics_root=mechanics_root,
        output_root=output_root,
        candidate_arms=["grid"],
    )
    before_row = before["comparisons"][0]

    added_save_seconds = 9.0
    for step, intermediate_step in ((250, 125), (1000, 625)):
        report_path = mechanics_root / "grid" / "reports" / f"finetune_report_step_{step}.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["adaptation"]["recovery_snapshots"].insert(
            0,
            {
                "optimizer_step": intermediate_step,
                "save_seconds": added_save_seconds,
            },
        )
        report["timing_window"]["seconds"] += added_save_seconds
        report["runtime_seconds"]["training_loop_including_interval_saves"] += added_save_seconds
        _write_json(report_path, report)

    after = build_protocol(
        repo_root=repo_root,
        mechanics_root=mechanics_root,
        output_root=output_root,
        candidate_arms=["grid"],
    )
    after_row = after["comparisons"][0]
    assert after_row["dense_target_step"] == before_row["dense_target_step"]
    assert after_row["candidate_cumulative_compute_seconds"] == pytest.approx(
        before_row["candidate_cumulative_compute_seconds"]
    )
    assert after_row["candidate_cumulative_timing_window_seconds"] == pytest.approx(
        before_row["candidate_cumulative_timing_window_seconds"] + 2 * added_save_seconds
    )
    assert after_row["candidate_intermediate_recovery_save_seconds"] == pytest.approx(2 * added_save_seconds)


def test_protocol_dynamically_plans_all_candidates_and_reuses_targets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_root, mechanics_root, output_root, _, _ = _fixture(tmp_path)
    protocol = build_protocol(
        repo_root=repo_root,
        mechanics_root=mechanics_root,
        output_root=output_root,
        expected_data_path=repo_root / "data" / "arc1_easy24_aug32",
    )

    assert protocol["candidate_arms"] == ["grid", "edit", "fusion", "fast"]
    rows = {row["candidate_arm"]: row for row in protocol["comparisons"]}
    assert {arm: row["dense_target_step"] for arm, row in rows.items()} == {
        "grid": 1500,
        "edit": 1500,
        "fusion": 1251,
        "fast": 1000,
    }
    assert rows["grid"]["output_dir"] == rows["edit"]["output_dir"]
    assert Path(rows["fast"]["output_dir"]) == mechanics_root / "dense"
    assert Path(rows["grid"]["dense_training_state"]).name == ("training_state_step_1000.pt")
    assert protocol["eval_seed"] == 1000

    print_plan_tsv(protocol)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5
    assert all(len(line.split("\t")) == len(lines[0].split("\t")) for line in lines)

    protocol_path = write_or_validate_protocol(output_root, protocol)
    assert protocol_path.is_file()
    assert write_or_validate_protocol(output_root, protocol) == protocol_path


def test_candidate_selection_is_dynamic_and_validated(tmp_path: Path) -> None:
    repo_root, mechanics_root, output_root, _, _ = _fixture(tmp_path)
    protocol = build_protocol(
        repo_root=repo_root,
        mechanics_root=mechanics_root,
        output_root=output_root,
        candidate_arms=["fusion", "grid"],
    )
    assert protocol["candidate_arms"] == ["fusion", "grid"]
    assert [row["candidate_arm"] for row in protocol["comparisons"]] == ["fusion", "grid"]

    with pytest.raises(ProtocolError, match="cannot be a candidate"):
        build_protocol(
            repo_root=repo_root,
            mechanics_root=mechanics_root,
            output_root=output_root,
            candidate_arms=["dense"],
        )
    with pytest.raises(ProtocolError, match="absent"):
        build_protocol(
            repo_root=repo_root,
            mechanics_root=mechanics_root,
            output_root=output_root,
            candidate_arms=["unknown"],
        )


def test_protocol_rejects_nonexact_mechanics_resume(tmp_path: Path) -> None:
    repo_root, mechanics_root, output_root, _, _ = _fixture(tmp_path)
    report_path = mechanics_root / "grid" / "reports" / "finetune_report_step_1000.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["resume"]["dataloader_position_exact"] = False
    _write_json(report_path, report)

    with pytest.raises(ProtocolError, match="dataloader resume was not exact"):
        build_protocol(
            repo_root=repo_root,
            mechanics_root=mechanics_root,
            output_root=output_root,
            candidate_arms=["grid"],
        )


def test_protocol_requires_provenance_complete_mechanics_schema(
    tmp_path: Path,
) -> None:
    repo_root, mechanics_root, output_root, _, _ = _fixture(tmp_path)
    protocol_path = mechanics_root / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol["schema_version"] = 1
    _write_json(protocol_path, protocol)

    with pytest.raises(ProtocolError, match="mechanics protocol schema 2"):
        build_protocol(
            repo_root=repo_root,
            mechanics_root=mechanics_root,
            output_root=output_root,
            candidate_arms=["grid"],
        )


def test_protocol_rejects_runtime_change(tmp_path: Path) -> None:
    repo_root, mechanics_root, output_root, _, _ = _fixture(tmp_path)
    protocol_path = mechanics_root / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol["runtime_fingerprint"]["python"]["version"] = "changed"
    _write_json(protocol_path, protocol)

    with pytest.raises(ProtocolError, match="runtime changed"):
        build_protocol(
            repo_root=repo_root,
            mechanics_root=mechanics_root,
            output_root=output_root,
            candidate_arms=["grid"],
        )


def test_summary_reports_pass_at_1_2_32_and_actual_time(
    tmp_path: Path,
) -> None:
    repo_root, mechanics_root, output_root, dense_source, _ = _fixture(tmp_path)
    protocol = build_protocol(
        repo_root=repo_root,
        mechanics_root=mechanics_root,
        output_root=output_root,
    )
    write_or_validate_protocol(output_root, protocol)

    extension_seconds = {1500: 49.8, 1251: 25.1}
    seen_targets: set[int] = set()
    for comparison in protocol["comparisons"]:
        target = int(comparison["dense_target_step"])
        if target == 1000 or target in seen_targets:
            continue
        seen_targets.add(target)
        output_dir = Path(comparison["output_dir"])
        output_dir.mkdir(parents=True)
        (output_dir / f"step_{target}").write_bytes(b"checkpoint")
        (output_dir / f"training_state_step_{target}.pt").write_bytes(b"state")
        report = _report(
            source=dense_source,
            initial_step=1000,
            final_step=target,
            seconds=extension_seconds[target],
            resume_state=Path(comparison["dense_training_state"]),
        )
        _write_json(output_dir / "finetune_report.json", report)
        _write_json(
            Path(comparison["eval_dir"]) / f"step_{target}" / "metrics.json",
            _metrics(0.6 if target == 1500 else 0.52),
        )

    rows = build_summary(protocol)
    grid = next(row for row in rows if row["candidate_arm"] == "grid")
    assert grid["dense_total_compute_seconds"] == pytest.approx(149.8)
    assert grid["actual_compute_mismatch_seconds"] == pytest.approx(-0.2)
    assert grid["candidate_minus_dense_pass_at_1"] == pytest.approx(-0.05)
    assert grid["candidate_minus_dense_pass_at_2"] == pytest.approx(-0.075)
    assert grid["candidate_minus_dense_pass_at_32"] == pytest.approx(-0.1)

    fast = next(row for row in rows if row["candidate_arm"] == "fast")
    assert fast["dense_target_step"] == 1000
    assert fast["dense_extension_compute_seconds"] == 0
    assert fast["dense_total_compute_seconds"] == pytest.approx(100.0)

    json_path, tsv_path = write_or_validate_summary(output_root, rows)
    assert json_path.is_file()
    header = tsv_path.read_text(encoding="utf-8").splitlines()[0]
    assert "candidate_pass_at_1" in header
    assert "candidate_pass_at_2" in header
    assert "candidate_pass_at_32" in header
    assert write_or_validate_summary(output_root, rows) == (
        json_path,
        tsv_path,
    )

    tsv_path.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ProtocolError, match="refusing to overwrite"):
        write_or_validate_summary(output_root, rows)


def test_written_protocol_is_immutable(tmp_path: Path) -> None:
    repo_root, mechanics_root, output_root, _, _ = _fixture(tmp_path)
    protocol = build_protocol(
        repo_root=repo_root,
        mechanics_root=mechanics_root,
        output_root=output_root,
        candidate_arms=["grid"],
    )
    write_or_validate_protocol(output_root, protocol)
    changed = dict(protocol)
    changed["eval_batch"] = 1
    with pytest.raises(ProtocolError, match="protocol mismatch"):
        write_or_validate_protocol(output_root, changed)


def test_shell_launcher_has_valid_bash_syntax() -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            "bash",
            "-n",
            str(root / "scripts" / "run_dense_prior_compute_matched.sh"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_shell_dry_run_deduplicates_shared_dense_targets(
    tmp_path: Path,
) -> None:
    repo_root, mechanics_root, output_root, _, _ = _fixture(tmp_path)
    source_root = Path(__file__).resolve().parents[1]
    for relative in (
        "scripts/dense_prior_compute_match.py",
        "scripts/run_dense_prior_compute_matched.sh",
        "scripts/experiment_runtime_fingerprint.py",
    ):
        source = source_root / relative
        destination = repo_root / relative
        destination.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        destination.chmod(0o755)

    environment = {
        **os.environ,
        "ROOT_DIR": str(repo_root),
        "PYTHON_BIN": sys.executable,
        "DRM_MEMORY_MECHANICS_ROOT": str(mechanics_root),
        "DRM_DENSE_PRIOR_COMPUTE_MATCH_ROOT": str(output_root),
        "DRM_DENSE_PRIOR_COMPUTE_MATCH_DATA_PATH": str(repo_root / "data" / "arc1_easy24_aug32"),
        "DRM_DENSE_PRIOR_COMPUTE_MATCH_ARMS": "grid edit fast",
        "DRM_DRY_RUN": "1",
    }
    result = subprocess.run(
        [
            str(repo_root / "scripts" / "run_dense_prior_compute_matched.sh"),
            "run",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("--max-steps 1500") == 1
    assert "eval_seed=1000" in result.stdout
    assert "reuse shared target=1500 candidate=edit" in result.stdout
    assert "reuse mechanics dense step=1000 candidate=fast" in result.stdout
    assert not output_root.exists()
