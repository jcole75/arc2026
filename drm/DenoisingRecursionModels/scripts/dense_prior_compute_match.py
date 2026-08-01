#!/usr/bin/env python3
"""Plan and validate dynamic dense-prior compute-matched comparisons.

Every selected candidate is held at its completed mechanics step 1,000.  The
dense control from that *same* mechanics namespace is resumed from its exact
step-1,000 training state to the nearest whole optimizer step implied by the
candidate's realized cumulative synchronized update compute time, excluding
recovery-checkpoint serialization.

This module only plans and validates work.  Accelerator launches live in
``run_dense_prior_compute_matched.sh``.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from decimal import ROUND_FLOOR, Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

from experiment_runtime_fingerprint import build_runtime_fingerprint
from experiment_runtime_fingerprint import (
    differing_fields as differing_runtime_fields,
)
import torch


SCHEMA_VERSION = 3
STAGE1_STEP = 250
BASELINE_STEP = 1_000
COMPARISON_EVAL_SEED = BASELINE_STEP
DENSE_ARM = "dense"
MECHANICS_MODEL_FILES = (
    "finetune_checkpoint.py",
    "evaluate_checkpoint.py",
    "pretrain.py",
    "drm_optimizers.py",
    "puzzle_dataset.py",
    "scripts/run_clockfilm_memory_architecture_screen.sh",
    "scripts/run_dense_prior_architecture_screen.sh",
    "scripts/experiment_runtime_fingerprint.py",
)
COMPUTE_MATCH_CODE_FILES = (
    *MECHANICS_MODEL_FILES,
    "drm_optimizers.py",
    "puzzle_dataset.py",
    "scripts/dense_prior_compute_match.py",
    "scripts/run_dense_prior_compute_matched.sh",
)
REQUIRED_CONFIG_FIELDS = (
    "optimizer",
    "lr",
    "muon_lr",
    "muon_momentum",
    "lr_warmup_steps",
    "lr_min_ratio",
    "seed",
    "ema_rate",
    "disable_compile",
)


class ProtocolError(RuntimeError):
    """Raised when an input or output violates the immutable protocol."""


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ProtocolError(f"required JSON file is missing: {path}") from error
    except json.JSONDecodeError as error:
        raise ProtocolError(f"invalid JSON file: {path}: {error}") from error
    if not isinstance(value, dict):
        raise ProtocolError(f"expected a JSON object: {path}")
    return value


def file_sha256(path: Path) -> str:
    if not path.is_file():
        raise ProtocolError(f"required file is missing: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(paths: Iterable[Path], base: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(path.resolve() for path in paths if path.is_file()):
        try:
            relative = path.relative_to(base).as_posix()
        except ValueError:
            relative = str(path)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _data_tree_sha256(data_root: Path) -> str:
    return tree_sha256(
        (path for path in data_root.rglob("*") if path.is_file()),
        data_root,
    )


def _finite_positive(value: Any, *, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ProtocolError(f"{label} must be numeric, found {value!r}") from error
    if not math.isfinite(result) or result <= 0:
        raise ProtocolError(f"{label} must be finite and positive, found {result}")
    return result


def nearest_dense_target(
    candidate_seconds: float,
    dense_seconds: float,
    *,
    baseline_steps: int = BASELINE_STEP,
) -> tuple[int, float, float]:
    """Return nearest reachable whole dense step, ideal step, and mismatch.

    Decimal conversion from the report spelling plus explicit half-up rounding
    avoids Python's binary-float and bankers'-rounding edge cases.  A completed
    mechanics run cannot be rewound, so the reachable target is at least 1,000.
    """

    candidate = Decimal(
        str(
            _finite_positive(
                candidate_seconds,
                label="candidate cumulative compute seconds",
            )
        )
    )
    dense = Decimal(
        str(
            _finite_positive(
                dense_seconds,
                label="dense cumulative compute seconds",
            )
        )
    )
    baseline = Decimal(baseline_steps)
    ideal = candidate * baseline / dense
    rounded = int((ideal + Decimal("0.5")).to_integral_value(rounding=ROUND_FLOOR))
    target = max(baseline_steps, rounded)
    projected_seconds = Decimal(target) * dense / baseline
    return target, float(ideal), float(projected_seconds - candidate)


def _report_path(mechanics_root: Path, arm: str, step: int) -> Path:
    return mechanics_root / arm / "reports" / f"finetune_report_step_{step}.json"


def _metrics_path(mechanics_root: Path, arm: str, step: int) -> Path:
    return mechanics_root / arm / f"eval_step_{step}" / f"step_{step}" / "metrics.json"


def _checkpoint_path(mechanics_root: Path, arm: str, step: int) -> Path:
    return mechanics_root / arm / f"step_{step}"


def _state_path(mechanics_root: Path, arm: str, step: int) -> Path:
    return mechanics_root / arm / f"training_state_step_{step}.pt"


def _validate_stage_report(
    path: Path,
    *,
    expected_source: Path,
    expected_batch: int,
    expected_initial_step: int,
    expected_step: int,
    expected_resume_state: Path | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    report = _load_json(path)
    adaptation = report.get("adaptation")
    if not isinstance(adaptation, Mapping):
        raise ProtocolError(f"{path}: missing adaptation object")
    actual_initial = int(adaptation.get("fresh_stage_initial_step", -1))
    actual_step = int(adaptation.get("optimizer_steps", -1))
    if actual_initial != expected_initial_step or actual_step != expected_step:
        raise ProtocolError(
            f"{path}: expected step interval {expected_initial_step}->{expected_step}, "
            f"found {actual_initial}->{actual_step}"
        )
    if actual_step <= actual_initial:
        raise ProtocolError(f"{path}: stage has no optimizer updates")
    config = adaptation.get("config")
    if not isinstance(config, Mapping):
        raise ProtocolError(f"{path}: missing effective adaptation config")
    if int(config.get("global_batch_size", -1)) != expected_batch:
        raise ProtocolError(
            f"{path}: expected global batch {expected_batch}, found {config.get('global_batch_size')!r}"
        )
    source = report.get("source")
    if not isinstance(source, Mapping) or "checkpoint" not in source:
        raise ProtocolError(f"{path}: missing source checkpoint")
    actual_source = Path(str(source["checkpoint"])).resolve()
    if actual_source != expected_source.resolve():
        raise ProtocolError(f"{path}: source mismatch {actual_source} != {expected_source.resolve()}")
    if expected_resume_state is not None:
        resume = report.get("resume")
        if not isinstance(resume, Mapping):
            raise ProtocolError(f"{path}: missing resume metadata")
        actual_resume_state = Path(str(resume.get("checkpoint", ""))).resolve()
        if actual_resume_state != expected_resume_state.resolve():
            raise ProtocolError(
                f"{path}: resumed from {actual_resume_state}, expected {expected_resume_state.resolve()}"
            )
        if int(resume.get("resumed_from_step", -1)) != expected_initial_step:
            raise ProtocolError(f"{path}: did not resume from step {expected_initial_step}")
        if resume.get("dataloader_position_exact") is not True:
            raise ProtocolError(f"{path}: dataloader resume was not exact")
    timing = _compute_timing(
        report,
        path=path,
        expected_initial_step=expected_initial_step,
        expected_step=expected_step,
    )
    return report, timing


def _compute_timing(
    report: Mapping[str, Any],
    *,
    path: Path,
    expected_initial_step: int,
    expected_step: int,
) -> dict[str, float]:
    """Extract update compute time while excluding recovery-save overhead.

    ``timing_window.seconds`` is synchronized and includes dataloader wait, but
    it also includes recovery snapshots taken strictly inside the measured
    optimizer-step interval.  The final recovery snapshot is taken after the
    timing boundary and therefore must not be subtracted.
    """

    timing_window = report.get("timing_window")
    if not isinstance(timing_window, Mapping):
        raise ProtocolError(f"{path}: missing timing_window")
    expected_updates = expected_step - expected_initial_step
    timing_expectations = {
        "start_optimizer_step": expected_initial_step,
        "measured_optimizer_steps": expected_updates,
        "warmup_optimizer_steps": 0,
        "synchronized_at_boundaries": True,
        "includes_dataloader_wait": True,
        "includes_interval_saves": True,
    }
    for key, expected in timing_expectations.items():
        if timing_window.get(key) != expected:
            raise ProtocolError(f"{path}: timing_window.{key}={timing_window.get(key)!r}, expected {expected!r}")
    timing_window_seconds = _finite_positive(
        timing_window.get("seconds"),
        label=f"{path} synchronized timing-window seconds",
    )

    adaptation = report.get("adaptation")
    assert isinstance(adaptation, Mapping)
    raw_recovery = adaptation.get("recovery_snapshots")
    if not isinstance(raw_recovery, list):
        raise ProtocolError(f"{path}: missing adaptation.recovery_snapshots list")
    intermediate_recovery_save_seconds = 0.0
    for index, snapshot in enumerate(raw_recovery):
        if not isinstance(snapshot, Mapping):
            raise ProtocolError(f"{path}: recovery snapshot {index} is not an object")
        try:
            optimizer_step = int(snapshot["optimizer_step"])
        except (KeyError, TypeError, ValueError) as error:
            raise ProtocolError(f"{path}: recovery snapshot {index} has no valid optimizer_step") from error
        save_seconds = _finite_positive(
            snapshot.get("save_seconds"),
            label=f"{path} recovery snapshot {index} save seconds",
        )
        if expected_initial_step < optimizer_step < expected_step:
            intermediate_recovery_save_seconds += save_seconds

    compute_seconds = timing_window_seconds - intermediate_recovery_save_seconds
    if not math.isfinite(compute_seconds) or compute_seconds <= 0:
        raise ProtocolError(
            f"{path}: nonpositive compute seconds after excluding "
            f"{intermediate_recovery_save_seconds} recovery-save seconds"
        )

    runtime = report.get("runtime_seconds")
    if not isinstance(runtime, Mapping):
        raise ProtocolError(f"{path}: missing runtime_seconds")
    training_loop_seconds = _finite_positive(
        runtime.get("training_loop_including_interval_saves"),
        label=f"{path} training-loop seconds",
    )
    return {
        "compute_seconds": compute_seconds,
        "timing_window_seconds": timing_window_seconds,
        "intermediate_recovery_save_seconds": intermediate_recovery_save_seconds,
        "training_loop_including_interval_saves_seconds": training_loop_seconds,
    }


def _metric_values(path: Path) -> dict[str, float]:
    payload = _load_json(path)
    metrics = payload.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ProtocolError(f"{path}: missing metrics object")
    aggregate = metrics.get("all")
    if not isinstance(aggregate, Mapping):
        raise ProtocolError(f"{path}: missing aggregate metrics")
    accuracy = aggregate.get("accuracy")
    predictions_path = path.parent / "predictions" / "all_preds.pt"
    if predictions_path.is_file():
        predictions = torch.load(
            predictions_path,
            map_location="cpu",
            weights_only=False,
        )
        if isinstance(predictions, Mapping) and "puzzle_identifiers" in predictions:
            labels = predictions["labels"]
            preds = predictions["preds"]
            valid = labels != -100
            valid_views = predictions["puzzle_identifiers"] != 0
            if bool(valid_views.any()):
                per_view_accuracy = ((preds == labels) & valid).sum(dim=1).to(torch.float32) / valid.sum(
                    dim=1
                ).clamp_min(1)
                accuracy = per_view_accuracy[valid_views].mean().item()
    requested = {
        "accuracy": accuracy,
        "lm_loss": aggregate.get("lm_loss"),
        "pass_at_1": metrics.get("ARC/pass@1"),
        "pass_at_2": metrics.get("ARC/pass@2"),
        "pass_at_32": metrics.get("ARC/pass@32"),
    }
    values: dict[str, float] = {}
    for name, raw_value in requested.items():
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as error:
            raise ProtocolError(f"{path}: metric {name} must be numeric, found {raw_value!r}") from error
        if not math.isfinite(value):
            raise ProtocolError(f"{path}: metric {name} is not finite")
        values[name] = value
    return values


def _mechanics_code_paths(
    repo_root: Path,
    config_names: Mapping[str, Any],
) -> list[Path]:
    paths = [
        *(repo_root / relative for relative in MECHANICS_MODEL_FILES),
        *(repo_root / "configs" / f"{config_names[arm]}.yaml" for arm in config_names),
    ]
    for directory in (
        "models",
        "dataset",
        "diffusion",
        "evaluators",
        "utils",
    ):
        paths.extend((repo_root / directory).rglob("*.py"))
    return paths


def _current_code_paths(
    repo_root: Path,
    config_names: Mapping[str, Any],
) -> list[Path]:
    paths = [
        *(repo_root / relative for relative in COMPUTE_MATCH_CODE_FILES),
        *(repo_root / "configs" / f"{config_names[arm]}.yaml" for arm in config_names),
    ]
    for directory in (
        "models",
        "dataset",
        "diffusion",
        "evaluators",
        "utils",
    ):
        paths.extend((repo_root / directory).rglob("*.py"))
    return paths


def _composed_config_sha256(
    repo_root: Path,
    config_names: Mapping[str, Any],
) -> dict[str, str]:
    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
    except ImportError as error:
        raise ProtocolError("Hydra and OmegaConf are required to validate composed configs") from error

    result: dict[str, str] = {}
    with initialize_config_dir(
        config_dir=str((repo_root / "configs").resolve()),
        version_base=None,
    ):
        for arm, raw_name in config_names.items():
            name = str(raw_name)
            try:
                rendered = OmegaConf.to_yaml(
                    compose(config_name=name),
                    resolve=True,
                    sort_keys=True,
                )
            except Exception as error:  # Hydra's exception hierarchy is broad.
                raise ProtocolError(f"could not compose mechanics config {name!r} for {arm}") from error
            result[arm] = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    return result


def _protocol_difference(
    existing: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> list[str]:
    return sorted(key for key in set(existing) | set(expected) if existing.get(key) != expected.get(key))


def _write_once_or_equal(path: Path, value: Any, *, namespace: str) -> None:
    rendered = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != rendered:
            raise ProtocolError(f"refusing to overwrite changed {namespace}: {path}")
        return
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(rendered, encoding="utf-8")
    os.replace(temporary, path)


def _candidate_arms(
    protocol_arms: Sequence[Any],
    requested: Sequence[str] | None,
) -> list[str]:
    arms = [str(arm) for arm in protocol_arms]
    if len(set(arms)) != len(arms):
        raise ProtocolError("mechanics protocol contains duplicate arms")
    if DENSE_ARM not in arms:
        raise ProtocolError("mechanics protocol is missing the dense control")
    candidates = [str(arm) for arm in requested] if requested else [arm for arm in arms if arm != DENSE_ARM]
    if not candidates:
        raise ProtocolError("at least one non-dense candidate arm is required")
    if len(set(candidates)) != len(candidates):
        raise ProtocolError("candidate arm selection contains duplicates")
    if DENSE_ARM in candidates:
        raise ProtocolError("dense is the control and cannot be a candidate")
    missing = sorted(set(candidates) - set(arms))
    if missing:
        raise ProtocolError(f"candidate arms are absent from mechanics protocol: {missing}")
    return candidates


def _validate_effective_config(
    *,
    path: Path,
    config: Mapping[str, Any],
    mechanics_protocol: Mapping[str, Any],
) -> None:
    protocol_expectations = {
        "optimizer": mechanics_protocol.get("optimizer"),
        "lr": mechanics_protocol.get("base_lr"),
        "muon_lr": mechanics_protocol.get("muon_lr"),
        "muon_momentum": mechanics_protocol.get("muon_momentum"),
        "seed": mechanics_protocol.get("seed"),
        "epochs": mechanics_protocol.get("adapt_epochs"),
    }
    for key, expected in protocol_expectations.items():
        if config.get(key) != expected:
            raise ProtocolError(
                f"{path}: effective {key}={config.get(key)!r} does not match mechanics protocol {expected!r}"
            )
    fixed_expectations = {
        "lr_warmup_steps": 0,
        "lr_min_ratio": 1.0,
        "disable_compile": True,
        "save_optimizer_state": False,
    }
    for key, expected in fixed_expectations.items():
        if config.get(key) != expected:
            raise ProtocolError(f"{path}: expected effective {key}={expected!r}, found {config.get(key)!r}")


def build_protocol(  # noqa: PLR0912, PLR0915
    *,
    repo_root: Path,
    mechanics_root: Path,
    output_root: Path,
    candidate_arms: Sequence[str] | None = None,
    expected_batch: int = 88,
    expected_data_path: Path | None = None,
    eval_batch: int = 256,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    mechanics_root = mechanics_root.resolve()
    output_root = output_root.resolve()
    mechanics_protocol_path = mechanics_root / "protocol.json"
    mechanics_protocol = _load_json(mechanics_protocol_path)

    if int(mechanics_protocol.get("schema_version", -1)) != 2:
        raise ProtocolError(
            "compute matching requires mechanics protocol schema 2"
        )
    if int(mechanics_protocol.get("mechanics_batch", -1)) != expected_batch:
        raise ProtocolError(
            "compute matching requires mechanics batch "
            f"{expected_batch}; protocol has "
            f"{mechanics_protocol.get('mechanics_batch')!r}"
        )
    if list(mechanics_protocol.get("stage_steps", ())) != [
        STAGE1_STEP,
        BASELINE_STEP,
    ]:
        raise ProtocolError("compute matching requires mechanics stages [250, 1000]")
    if mechanics_protocol.get("run_eval") is not True:
        raise ProtocolError("compute matching requires completed mechanics evaluation")
    protocol_arms = mechanics_protocol.get("arms")
    if not isinstance(protocol_arms, list):
        raise ProtocolError("mechanics protocol has no arms list")
    selected_candidates = _candidate_arms(protocol_arms, candidate_arms)
    required_arms = [DENSE_ARM, *selected_candidates]

    raw_config_names = mechanics_protocol.get("config_names")
    if not isinstance(raw_config_names, Mapping):
        raise ProtocolError("mechanics protocol has no config_names object")
    config_names = {str(key): str(value) for key, value in raw_config_names.items()}
    if any(arm not in config_names for arm in protocol_arms):
        raise ProtocolError("mechanics protocol is missing arm configs")

    data_root = Path(str(mechanics_protocol.get("data_path", ""))).resolve()
    if not data_root.is_dir():
        raise ProtocolError(f"mechanics data directory is missing: {data_root}")
    if expected_data_path is not None and data_root != expected_data_path.resolve():
        raise ProtocolError(f"mechanics data mismatch {data_root} != {expected_data_path.resolve()}")
    current_data_hash = _data_tree_sha256(data_root)
    if current_data_hash != mechanics_protocol.get("data_tree_sha256"):
        raise ProtocolError("mechanics data tree changed since the 1k runs completed")

    mechanics_code_hash = tree_sha256(
        _mechanics_code_paths(repo_root, config_names),
        repo_root,
    )
    if mechanics_code_hash != mechanics_protocol.get("model_and_runner_tree_sha256"):
        raise ProtocolError("model/config/evaluation code changed since the mechanics protocol was created")
    composed_hashes = _composed_config_sha256(repo_root, config_names)
    if composed_hashes != mechanics_protocol.get("composed_config_sha256"):
        raise ProtocolError("composed configs changed since the mechanics protocol was created")

    recorded_runtime = mechanics_protocol.get("runtime_fingerprint")
    if not isinstance(recorded_runtime, Mapping):
        raise ProtocolError(
            "mechanics protocol has no runtime_fingerprint; rerun mechanics "
            "under the provenance-complete protocol"
        )
    current_runtime = build_runtime_fingerprint(
        repo_root,
        require_muon=mechanics_protocol.get("optimizer") == "muon",
    )
    if current_runtime != recorded_runtime:
        changed = differing_runtime_fields(
            dict(recorded_runtime),
            current_runtime,
        )
        raise ProtocolError(
            "runtime changed since the mechanics protocol was created; "
            f"changed fields={changed}"
        )

    dense_source = Path(str(mechanics_protocol.get("dense_source_checkpoint", ""))).resolve()
    expected_source_hash = str(mechanics_protocol.get("dense_source_sha256", ""))
    actual_source_hash = file_sha256(dense_source)
    if actual_source_hash != expected_source_hash:
        raise ProtocolError(f"dense source checkpoint hash changed: {dense_source}")

    report_data: dict[str, dict[str, Any]] = {}
    input_artifacts: dict[str, str] = {
        str(mechanics_protocol_path): file_sha256(mechanics_protocol_path),
        str(dense_source): actual_source_hash,
    }
    for arm in required_arms:
        stage1_path = _report_path(mechanics_root, arm, STAGE1_STEP)
        baseline_path = _report_path(mechanics_root, arm, BASELINE_STEP)
        stage1_state = _state_path(mechanics_root, arm, STAGE1_STEP)
        baseline_state = _state_path(mechanics_root, arm, BASELINE_STEP)
        baseline_checkpoint = _checkpoint_path(mechanics_root, arm, BASELINE_STEP)
        metrics_path = _metrics_path(mechanics_root, arm, BASELINE_STEP)
        stage1_report, stage1_timing = _validate_stage_report(
            stage1_path,
            expected_source=dense_source,
            expected_batch=expected_batch,
            expected_initial_step=0,
            expected_step=STAGE1_STEP,
        )
        baseline_report, baseline_timing = _validate_stage_report(
            baseline_path,
            expected_source=dense_source,
            expected_batch=expected_batch,
            expected_initial_step=STAGE1_STEP,
            expected_step=BASELINE_STEP,
            expected_resume_state=stage1_state,
        )
        stage1_config = stage1_report["adaptation"]["config"]
        baseline_config = baseline_report["adaptation"]["config"]
        comparable_stage1 = dict(stage1_config)
        comparable_baseline = dict(baseline_config)
        comparable_stage1.pop("max_steps", None)
        comparable_baseline.pop("max_steps", None)
        if comparable_stage1 != comparable_baseline:
            changed = _protocol_difference(
                comparable_stage1,
                comparable_baseline,
            )
            raise ProtocolError(f"{arm} effective config changed between mechanics stages: {changed}")
        _validate_effective_config(
            path=baseline_path,
            config=baseline_config,
            mechanics_protocol=mechanics_protocol,
        )
        missing_config = [key for key in REQUIRED_CONFIG_FIELDS if key not in baseline_config]
        if missing_config:
            raise ProtocolError(f"{baseline_path}: missing effective config fields {missing_config}")
        _metric_values(metrics_path)
        for artifact in (
            stage1_path,
            baseline_path,
            stage1_state,
            baseline_state,
            baseline_checkpoint,
            metrics_path,
        ):
            input_artifacts[str(artifact.resolve())] = file_sha256(artifact)
        report_data[arm] = {
            "stage1_timing": stage1_timing,
            "stage2_timing": baseline_timing,
            "cumulative_compute_seconds": (stage1_timing["compute_seconds"] + baseline_timing["compute_seconds"]),
            "cumulative_timing_window_seconds": (
                stage1_timing["timing_window_seconds"] + baseline_timing["timing_window_seconds"]
            ),
            "cumulative_intermediate_recovery_save_seconds": (
                stage1_timing["intermediate_recovery_save_seconds"]
                + baseline_timing["intermediate_recovery_save_seconds"]
            ),
            "cumulative_training_loop_seconds": (
                stage1_timing["training_loop_including_interval_saves_seconds"]
                + baseline_timing["training_loop_including_interval_saves_seconds"]
            ),
            "training_state": str(baseline_state.resolve()),
            "checkpoint": str(baseline_checkpoint.resolve()),
            "metrics": str(metrics_path.resolve()),
            "effective_config": baseline_config,
        }

    dense_seconds = float(report_data[DENSE_ARM]["cumulative_compute_seconds"])
    dense_config = report_data[DENSE_ARM]["effective_config"]
    dense_training_config = {key: dense_config[key] for key in REQUIRED_CONFIG_FIELDS}
    comparisons: list[dict[str, Any]] = []
    for candidate_arm in selected_candidates:
        candidate_seconds = float(report_data[candidate_arm]["cumulative_compute_seconds"])
        target, ideal_target, projected_mismatch = nearest_dense_target(
            candidate_seconds,
            dense_seconds,
        )
        if target == BASELINE_STEP:
            dense_run_id = "dense_step_1000"
            output_dir = Path(str(report_data[DENSE_ARM]["checkpoint"])).parent
            eval_dir = mechanics_root / DENSE_ARM / f"eval_step_{BASELINE_STEP}"
        else:
            dense_run_id = f"dense_to_{target}"
            output_dir = output_root / "runs" / dense_run_id
            eval_dir = output_dir / f"eval_step_{target}"
        comparisons.append(
            {
                "name": f"{candidate_arm}_vs_dense",
                "candidate_arm": candidate_arm,
                "candidate_step": BASELINE_STEP,
                "candidate_cumulative_compute_seconds": candidate_seconds,
                "candidate_cumulative_timing_window_seconds": report_data[candidate_arm][
                    "cumulative_timing_window_seconds"
                ],
                "candidate_intermediate_recovery_save_seconds": report_data[candidate_arm][
                    "cumulative_intermediate_recovery_save_seconds"
                ],
                "candidate_cumulative_training_loop_seconds": report_data[candidate_arm][
                    "cumulative_training_loop_seconds"
                ],
                "candidate_metrics": report_data[candidate_arm]["metrics"],
                "dense_arm": DENSE_ARM,
                "dense_baseline_step": BASELINE_STEP,
                "dense_baseline_compute_seconds": dense_seconds,
                "dense_baseline_timing_window_seconds": report_data[DENSE_ARM]["cumulative_timing_window_seconds"],
                "dense_baseline_intermediate_recovery_save_seconds": report_data[DENSE_ARM][
                    "cumulative_intermediate_recovery_save_seconds"
                ],
                "dense_baseline_training_loop_seconds": report_data[DENSE_ARM]["cumulative_training_loop_seconds"],
                "dense_compute_seconds_per_step": dense_seconds / BASELINE_STEP,
                "ideal_dense_target_step": ideal_target,
                "dense_target_step": target,
                "dense_extension_steps": target - BASELINE_STEP,
                "projected_dense_total_compute_seconds": (target * dense_seconds / BASELINE_STEP),
                "projected_compute_mismatch_seconds": projected_mismatch,
                "dense_training_state": report_data[DENSE_ARM]["training_state"],
                "dense_config_name": config_names[DENSE_ARM],
                "dense_source_checkpoint": str(dense_source),
                "dense_source_sha256": actual_source_hash,
                "dense_run_id": dense_run_id,
                "effective_training_config": dense_training_config,
                "output_dir": str(output_dir.resolve()),
                "eval_dir": str(eval_dir.resolve()),
            }
        )

    current_code_hash = tree_sha256(
        _current_code_paths(repo_root, config_names),
        repo_root,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": "dense_prior_compute_matched_continuations",
        "timing_basis": (
            "sum(timing_window.seconds - save_seconds for recovery snapshots "
            "strictly inside each synchronized measured optimizer-step interval) "
            "for mechanics steps 0->250 and 250->1000; includes dataloader wait "
            "and excludes checkpoint/recovery serialization"
        ),
        "target_rule": ("max(1000, floor(candidate_seconds / (dense_seconds / 1000) + 0.5))"),
        "repo_root": str(repo_root),
        "mechanics_root": str(mechanics_root),
        "output_root": str(output_root),
        "mechanics_protocol_sha256": file_sha256(mechanics_protocol_path),
        "mechanics_model_and_runner_tree_sha256": mechanics_code_hash,
        "mechanics_composed_config_sha256": composed_hashes,
        "compute_match_code_tree_sha256": current_code_hash,
        "runtime_fingerprint": current_runtime,
        "input_artifact_sha256": dict(sorted(input_artifacts.items())),
        "dense_source_checkpoint": str(dense_source),
        "dense_source_sha256": actual_source_hash,
        "data_path": str(data_root),
        "data_tree_sha256": current_data_hash,
        "mechanics_batch": expected_batch,
        "eval_batch": eval_batch,
        "eval_seed": COMPARISON_EVAL_SEED,
        "baseline_stage_steps": [STAGE1_STEP, BASELINE_STEP],
        "candidate_arms": selected_candidates,
        "adapt_epochs": int(mechanics_protocol["adapt_epochs"]),
        "recovery_keep": 1,
        "wandb_mode": "disabled",
        "comparisons": comparisons,
    }


def write_or_validate_protocol(
    output_root: Path,
    protocol: Mapping[str, Any],
) -> Path:
    output_root = output_root.resolve()
    protocol_path = output_root / "protocol.json"
    if protocol_path.exists():
        existing = _load_json(protocol_path)
        if existing != protocol:
            changed = _protocol_difference(existing, protocol)
            raise ProtocolError(
                f"compute-match protocol mismatch for {protocol_path}; "
                f"changed fields={changed}. Choose a new "
                "DRM_DENSE_PRIOR_COMPUTE_MATCH_ID."
            )
        return protocol_path
    if output_root.exists() and any(output_root.iterdir()):
        raise ProtocolError(f"refusing to attach a protocol to nonempty namespace: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    _write_once_or_equal(
        protocol_path,
        protocol,
        namespace="compute-match protocol",
    )
    return protocol_path


def _validate_extension_report(
    report_path: Path,
    *,
    comparison: Mapping[str, Any],
    expected_batch: int,
) -> dict[str, float]:
    report = _load_json(report_path)
    adaptation = report.get("adaptation")
    if not isinstance(adaptation, Mapping):
        raise ProtocolError(f"{report_path}: missing adaptation object")
    initial = int(adaptation.get("fresh_stage_initial_step", -1))
    target = int(adaptation.get("optimizer_steps", -1))
    expected_target = int(comparison["dense_target_step"])
    if initial != BASELINE_STEP or target != expected_target:
        raise ProtocolError(
            f"{report_path}: expected extension {BASELINE_STEP}->{expected_target}, found {initial}->{target}"
        )
    config = adaptation.get("config")
    if not isinstance(config, Mapping):
        raise ProtocolError(f"{report_path}: missing effective config")
    if int(config.get("global_batch_size", -1)) != expected_batch:
        raise ProtocolError(f"{report_path}: batch mismatch")
    expected_config = comparison["effective_training_config"]
    if not isinstance(expected_config, Mapping):
        raise ProtocolError(f"{comparison['name']}: missing frozen config")
    changed = [key for key, expected in expected_config.items() if config.get(key) != expected]
    if changed:
        raise ProtocolError(f"{report_path}: frozen training config changed: {changed}")
    source = report.get("source")
    if not isinstance(source, Mapping):
        raise ProtocolError(f"{report_path}: missing source metadata")
    if Path(str(source.get("checkpoint", ""))).resolve() != Path(str(comparison["dense_source_checkpoint"])).resolve():
        raise ProtocolError(f"{report_path}: source checkpoint mismatch")
    resume = report.get("resume")
    if not isinstance(resume, Mapping):
        raise ProtocolError(f"{report_path}: missing resume metadata")
    expected_state = Path(str(comparison["dense_training_state"])).resolve()
    actual_state = Path(str(resume.get("checkpoint", ""))).resolve()
    if actual_state != expected_state:
        raise ProtocolError(f"{report_path}: resumed from {actual_state}, expected {expected_state}")
    if int(resume.get("resumed_from_step", -1)) != BASELINE_STEP or resume.get("dataloader_position_exact") is not True:
        raise ProtocolError(f"{report_path}: resume was not exact")
    return _compute_timing(
        report,
        path=report_path,
        expected_initial_step=BASELINE_STEP,
        expected_step=expected_target,
    )


def build_summary(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    batch = int(protocol["mechanics_batch"])
    for comparison in protocol["comparisons"]:
        target = int(comparison["dense_target_step"])
        candidate_seconds = float(comparison["candidate_cumulative_compute_seconds"])
        dense_baseline_seconds = float(comparison["dense_baseline_compute_seconds"])
        if target == BASELINE_STEP:
            extension_timing = {
                "compute_seconds": 0.0,
                "timing_window_seconds": 0.0,
                "intermediate_recovery_save_seconds": 0.0,
                "training_loop_including_interval_saves_seconds": 0.0,
            }
            checkpoint_path = Path(str(comparison["output_dir"])) / (f"step_{BASELINE_STEP}")
            state_path = Path(str(comparison["dense_training_state"]))
            dense_metrics_path = Path(str(comparison["eval_dir"])) / f"step_{BASELINE_STEP}" / "metrics.json"
        else:
            output_dir = Path(str(comparison["output_dir"]))
            checkpoint_path = output_dir / f"step_{target}"
            state_path = output_dir / f"training_state_step_{target}.pt"
            if not checkpoint_path.is_file() or not state_path.is_file():
                raise ProtocolError(f"{comparison['name']}: missing final checkpoint/training state")
            extension_timing = _validate_extension_report(
                output_dir / "finetune_report.json",
                comparison=comparison,
                expected_batch=batch,
            )
            dense_metrics_path = Path(str(comparison["eval_dir"])) / f"step_{target}" / "metrics.json"
        if not checkpoint_path.is_file() or not state_path.is_file():
            raise ProtocolError(f"{comparison['name']}: missing dense checkpoint/training state")
        candidate_metrics_path = Path(str(comparison["candidate_metrics"]))
        candidate_metrics = _metric_values(candidate_metrics_path)
        dense_metrics = _metric_values(dense_metrics_path)
        extension_seconds = extension_timing["compute_seconds"]
        dense_total_seconds = dense_baseline_seconds + extension_seconds
        mismatch = dense_total_seconds - candidate_seconds
        row: dict[str, Any] = {
            "comparison": comparison["name"],
            "candidate_arm": comparison["candidate_arm"],
            "candidate_step": comparison["candidate_step"],
            "candidate_compute_seconds": candidate_seconds,
            "candidate_timing_window_seconds": comparison["candidate_cumulative_timing_window_seconds"],
            "candidate_intermediate_recovery_save_seconds": comparison["candidate_intermediate_recovery_save_seconds"],
            "candidate_training_loop_seconds": comparison["candidate_cumulative_training_loop_seconds"],
            "candidate_metrics": str(candidate_metrics_path.resolve()),
            "dense_arm": comparison["dense_arm"],
            "dense_target_step": target,
            "dense_baseline_compute_seconds": dense_baseline_seconds,
            "dense_extension_compute_seconds": extension_seconds,
            "dense_total_compute_seconds": dense_total_seconds,
            "dense_extension_timing_window_seconds": extension_timing["timing_window_seconds"],
            "dense_extension_intermediate_recovery_save_seconds": (
                extension_timing["intermediate_recovery_save_seconds"]
            ),
            "dense_extension_training_loop_seconds": extension_timing["training_loop_including_interval_saves_seconds"],
            "projected_compute_mismatch_seconds": comparison["projected_compute_mismatch_seconds"],
            "actual_compute_mismatch_seconds": mismatch,
            "absolute_compute_mismatch_seconds": abs(mismatch),
            "actual_compute_mismatch_fraction": mismatch / candidate_seconds,
            "dense_checkpoint": str(checkpoint_path.resolve()),
            "dense_training_state": str(state_path.resolve()),
            "dense_metrics": str(dense_metrics_path.resolve()),
        }
        for name, value in candidate_metrics.items():
            row[f"candidate_{name}"] = value
        for name, value in dense_metrics.items():
            row[f"dense_{name}"] = value
            row[f"candidate_minus_dense_{name}"] = candidate_metrics[name] - value
        rows.append(row)
    return rows


SUMMARY_COLUMNS = (
    "comparison",
    "candidate_arm",
    "candidate_step",
    "candidate_compute_seconds",
    "candidate_timing_window_seconds",
    "candidate_intermediate_recovery_save_seconds",
    "candidate_training_loop_seconds",
    "dense_arm",
    "dense_target_step",
    "dense_baseline_compute_seconds",
    "dense_extension_compute_seconds",
    "dense_total_compute_seconds",
    "dense_extension_timing_window_seconds",
    "dense_extension_intermediate_recovery_save_seconds",
    "dense_extension_training_loop_seconds",
    "projected_compute_mismatch_seconds",
    "actual_compute_mismatch_seconds",
    "absolute_compute_mismatch_seconds",
    "actual_compute_mismatch_fraction",
    "candidate_accuracy",
    "dense_accuracy",
    "candidate_minus_dense_accuracy",
    "candidate_lm_loss",
    "dense_lm_loss",
    "candidate_minus_dense_lm_loss",
    "candidate_pass_at_1",
    "dense_pass_at_1",
    "candidate_minus_dense_pass_at_1",
    "candidate_pass_at_2",
    "dense_pass_at_2",
    "candidate_minus_dense_pass_at_2",
    "candidate_pass_at_32",
    "dense_pass_at_32",
    "candidate_minus_dense_pass_at_32",
    "candidate_metrics",
    "dense_checkpoint",
    "dense_training_state",
    "dense_metrics",
)


def write_or_validate_summary(
    output_root: Path,
    rows: list[dict[str, Any]],
) -> tuple[Path, Path]:
    output_root = output_root.resolve()
    json_path = output_root / "summary.json"
    tsv_path = output_root / "summary.tsv"
    json_rendered = json.dumps(rows, indent=2, sort_keys=True) + "\n"
    lines = ["\t".join(SUMMARY_COLUMNS)]
    for row in rows:
        lines.append("\t".join(str(row.get(column, "")) for column in SUMMARY_COLUMNS))
    tsv_rendered = "\n".join(lines) + "\n"
    for path, rendered in ((json_path, json_rendered), (tsv_path, tsv_rendered)):
        if path.exists() and path.read_text(encoding="utf-8") != rendered:
            raise ProtocolError(f"refusing to overwrite changed compute-match summary: {path}")
    if not json_path.exists():
        temporary = json_path.with_name(f".{json_path.name}.tmp-{os.getpid()}")
        temporary.write_text(json_rendered, encoding="utf-8")
        os.replace(temporary, json_path)
    if not tsv_path.exists():
        temporary = tsv_path.with_name(f".{tsv_path.name}.tmp-{os.getpid()}")
        temporary.write_text(tsv_rendered, encoding="utf-8")
        os.replace(temporary, tsv_path)
    return json_path, tsv_path


PLAN_COLUMNS = (
    "name",
    "candidate_arm",
    "dense_arm",
    "dense_target_step",
    "ideal_dense_target_step",
    "dense_extension_steps",
    "candidate_cumulative_compute_seconds",
    "dense_baseline_compute_seconds",
    "projected_dense_total_compute_seconds",
    "projected_compute_mismatch_seconds",
    "dense_training_state",
    "dense_config_name",
    "dense_source_checkpoint",
    "output_dir",
    "eval_dir",
    "optimizer",
    "lr",
    "muon_lr",
    "muon_momentum",
    "lr_warmup_steps",
    "lr_min_ratio",
    "seed",
    "ema_rate",
    "disable_compile",
    "data_path",
    "mechanics_batch",
    "eval_batch",
    "eval_seed",
    "adapt_epochs",
)


def print_plan_tsv(protocol: Mapping[str, Any]) -> None:
    print("\t".join(PLAN_COLUMNS))
    for comparison in protocol["comparisons"]:
        config = comparison["effective_training_config"]
        flattened = {
            **comparison,
            **config,
            "data_path": protocol["data_path"],
            "mechanics_batch": protocol["mechanics_batch"],
            "eval_batch": protocol["eval_batch"],
            "eval_seed": protocol["eval_seed"],
            "adapt_epochs": protocol["adapt_epochs"],
        }
        values = [str(flattened[column]) for column in PLAN_COLUMNS]
        if any("\t" in value or "\n" in value for value in values):
            raise ProtocolError("plan values may not contain tabs or newlines")
        print("\t".join(values))


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "summary"):
        subparser = subparsers.add_parser(name)
        subparser.add_argument("--repo-root", type=Path, required=True)
        subparser.add_argument("--mechanics-root", type=Path, required=True)
        subparser.add_argument("--output-root", type=Path, required=True)
        subparser.add_argument(
            "--candidate-arm",
            action="append",
            dest="candidate_arms",
            help=("Candidate arm from the mechanics protocol; repeat as needed. Default: every non-dense arm."),
        )
        subparser.add_argument("--expected-batch", type=_positive_int, default=88)
        subparser.add_argument("--expected-data-path", type=Path)
        subparser.add_argument("--eval-batch", type=_positive_int, default=256)
        if name == "plan":
            subparser.add_argument("--write-protocol", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    protocol = build_protocol(
        repo_root=args.repo_root,
        mechanics_root=args.mechanics_root,
        output_root=args.output_root,
        candidate_arms=args.candidate_arms,
        expected_batch=args.expected_batch,
        expected_data_path=args.expected_data_path,
        eval_batch=args.eval_batch,
    )
    if args.command == "plan":
        if args.write_protocol:
            path = write_or_validate_protocol(args.output_root, protocol)
            print(f"# protocol={path}")
        print_plan_tsv(protocol)
        return 0

    protocol_path = args.output_root.resolve() / "protocol.json"
    existing = _load_json(protocol_path)
    if existing != protocol:
        changed = _protocol_difference(existing, protocol)
        raise ProtocolError(f"compute-match protocol mismatch before summary; changed fields={changed}")
    rows = build_summary(protocol)
    json_path, tsv_path = write_or_validate_summary(args.output_root, rows)
    print(f"summary_json={json_path}")
    print(f"summary_tsv={tsv_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ProtocolError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
