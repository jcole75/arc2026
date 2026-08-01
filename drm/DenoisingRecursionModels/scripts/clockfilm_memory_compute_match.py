#!/usr/bin/env python3
"""Plan and validate ClockFiLM-memory compute-matched comparisons.

The source of truth is the completed 250/1,000-step mechanics namespace.  A
candidate's realized cumulative training time is compared with its parent's
realized cumulative training time, and the parent target is the nearest whole
optimizer step under the parent's observed average seconds per step.

This module deliberately does not launch accelerator work.  The companion
shell runner uses its immutable plan and asks it to validate final artifacts.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from decimal import ROUND_FLOOR, Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


SCHEMA_VERSION = 1
STAGE1_STEP = 250
BASELINE_STEP = 1_000
PAIRINGS = (
    ("attnres_vs_dense", "attnres", "dense"),
    (
        "clockfilm_attnres_vs_clockfilm",
        "clockfilm_attnres",
        "clockfilm",
    ),
    (
        "clockfilm_predictive_vs_clockfilm",
        "clockfilm_predictive",
        "clockfilm",
    ),
)
REQUIRED_ARMS = (
    "dense",
    "attnres",
    "clockfilm",
    "clockfilm_attnres",
    "clockfilm_predictive",
)
MECHANICS_MODEL_FILES = (
    "finetune_checkpoint.py",
    "evaluate_checkpoint.py",
    "models/loop_residual_memory.py",
    "models/routed_loop_controller.py",
    "models/losses.py",
    "models/recursive_reasoning/rm.py",
)
COMPUTE_MATCH_CODE_FILES = (
    *MECHANICS_MODEL_FILES,
    "pretrain.py",
    "drm_optimizers.py",
    "puzzle_dataset.py",
    "scripts/clockfilm_memory_compute_match.py",
    "scripts/run_clockfilm_memory_compute_matched.sh",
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


def nearest_parent_target(
    candidate_seconds: float,
    parent_seconds: float,
    *,
    baseline_steps: int = BASELINE_STEP,
) -> tuple[int, float, float]:
    """Return nearest whole parent step, ideal fractional step, and mismatch.

    Decimal conversion from the report's decimal spelling makes half-up
    rounding deterministic instead of relying on binary-float or bankers'
    rounding behavior.
    """

    candidate = Decimal(str(_finite_positive(
        candidate_seconds,
        label="candidate cumulative training seconds",
    )))
    parent = Decimal(str(_finite_positive(
        parent_seconds,
        label="parent cumulative training seconds",
    )))
    baseline = Decimal(baseline_steps)
    ideal = candidate * baseline / parent
    rounded = int((ideal + Decimal("0.5")).to_integral_value(
        rounding=ROUND_FLOOR
    ))
    target = max(baseline_steps, rounded)
    projected_parent_seconds = Decimal(target) * parent / baseline
    mismatch = projected_parent_seconds - candidate
    return target, float(ideal), float(mismatch)


def _mechanics_report_path(
    mechanics_root: Path,
    arm: str,
    step: int,
) -> Path:
    return mechanics_root / arm / "reports" / f"finetune_report_step_{step}.json"


def _mechanics_metrics_path(
    mechanics_root: Path,
    arm: str,
    step: int = BASELINE_STEP,
) -> Path:
    return (
        mechanics_root
        / arm
        / f"eval_step_{step}"
        / f"step_{step}"
        / "metrics.json"
    )


def _training_state_path(
    mechanics_root: Path,
    arm: str,
    step: int = BASELINE_STEP,
) -> Path:
    return mechanics_root / arm / f"training_state_step_{step}.pt"


def _validate_stage_report(
    path: Path,
    *,
    arm: str,
    expected_source: Path,
    expected_batch: int,
    expected_initial_step: int,
    expected_step: int,
) -> tuple[dict[str, Any], float]:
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
    invocation_steps = actual_step - actual_initial
    if invocation_steps <= 0:
        raise ProtocolError(f"{path}: stage has no optimizer updates")
    config = adaptation.get("config")
    if not isinstance(config, Mapping):
        raise ProtocolError(f"{path}: missing effective adaptation config")
    if int(config.get("global_batch_size", -1)) != expected_batch:
        raise ProtocolError(
            f"{path}: expected global batch {expected_batch}, "
            f"found {config.get('global_batch_size')!r}"
        )
    source = report.get("source")
    if not isinstance(source, Mapping) or "checkpoint" not in source:
        raise ProtocolError(f"{path}: missing source checkpoint")
    actual_source = Path(str(source["checkpoint"])).resolve()
    if actual_source != expected_source.resolve():
        raise ProtocolError(
            f"{path}: source mismatch {actual_source} != {expected_source.resolve()}"
        )
    if expected_initial_step:
        resume = report.get("resume")
        if not isinstance(resume, Mapping):
            raise ProtocolError(f"{path}: missing resume metadata")
        if int(resume.get("resumed_from_step", -1)) != expected_initial_step:
            raise ProtocolError(
                f"{path}: did not resume from step {expected_initial_step}"
            )
        if resume.get("dataloader_position_exact") is not True:
            raise ProtocolError(f"{path}: dataloader resume was not exact")
    runtime = report.get("runtime_seconds")
    if not isinstance(runtime, Mapping):
        raise ProtocolError(f"{path}: missing runtime_seconds")
    seconds = _finite_positive(
        runtime.get("training_loop_including_interval_saves"),
        label=f"{path} training seconds",
    )
    return report, seconds


def _metric_values(path: Path) -> dict[str, float]:
    payload = _load_json(path)
    metrics = payload.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ProtocolError(f"{path}: missing metrics object")
    aggregate = metrics.get("all")
    if not isinstance(aggregate, Mapping):
        raise ProtocolError(f"{path}: missing aggregate metrics")
    requested = {
        "accuracy": aggregate.get("accuracy"),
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
            raise ProtocolError(
                f"{path}: metric {name} must be numeric, found {raw_value!r}"
            ) from error
        if not math.isfinite(value):
            raise ProtocolError(f"{path}: metric {name} is not finite")
        values[name] = value
    return values


def _arm_source(
    mechanics_protocol: Mapping[str, Any],
    arm: str,
) -> tuple[Path, str]:
    prefix = "dense" if arm in ("dense", "attnres") else "clock"
    path_key = f"{prefix}_source_checkpoint"
    hash_key = f"{prefix}_source_sha256"
    try:
        return (
            Path(str(mechanics_protocol[path_key])).resolve(),
            str(mechanics_protocol[hash_key]),
        )
    except KeyError as error:
        raise ProtocolError(
            f"mechanics protocol is missing {error.args[0]}"
        ) from error


def _runtime_fingerprint() -> dict[str, Any]:
    runtime: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        import torch
    except ImportError:
        runtime["torch"] = None
        return runtime
    runtime.update(
        torch=torch.__version__,
        cuda_runtime=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
    )
    driver = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    runtime["nvidia_driver"] = (
        driver.stdout.splitlines()[0].strip()
        if driver.returncode == 0 and driver.stdout.strip()
        else None
    )
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        runtime["gpu"] = {
            "name": properties.name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": properties.total_memory,
        }
    return runtime


def _mechanics_code_paths(
    repo_root: Path,
    config_names: Mapping[str, Any],
) -> list[Path]:
    return [
        *(repo_root / relative for relative in MECHANICS_MODEL_FILES),
        *(
            repo_root / "configs" / f"{config_names[arm]}.yaml"
            for arm in config_names
        ),
    ]


def _current_code_paths(
    repo_root: Path,
    config_names: Mapping[str, Any],
) -> list[Path]:
    paths = [
        *(repo_root / relative for relative in COMPUTE_MATCH_CODE_FILES),
        *(
            repo_root / "configs" / f"{config_names[arm]}.yaml"
            for arm in config_names
        ),
    ]
    for directory in ("models", "dataset", "diffusion", "utils"):
        paths.extend((repo_root / directory).rglob("*.py"))
    return paths


def _protocol_difference(
    existing: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> list[str]:
    return sorted(
        key
        for key in set(existing) | set(expected)
        if existing.get(key) != expected.get(key)
    )


def _write_once_or_equal(path: Path, value: Any, *, namespace: str) -> None:
    rendered = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != rendered:
            raise ProtocolError(
                f"refusing to overwrite changed {namespace}: {path}"
            )
        return
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(rendered, encoding="utf-8")
    os.replace(temporary, path)


def build_protocol(  # noqa: PLR0912, PLR0915
    *,
    repo_root: Path,
    mechanics_root: Path,
    output_root: Path,
    expected_batch: int = 88,
    expected_data_path: Path | None = None,
    eval_batch: int = 256,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    mechanics_root = mechanics_root.resolve()
    output_root = output_root.resolve()
    mechanics_protocol_path = mechanics_root / "protocol.json"
    mechanics_protocol = _load_json(mechanics_protocol_path)

    if int(mechanics_protocol.get("mechanics_batch", -1)) != expected_batch:
        raise ProtocolError(
            "compute matching requires the completed mechanics batch "
            f"{expected_batch}; protocol has "
            f"{mechanics_protocol.get('mechanics_batch')!r}"
        )
    if list(mechanics_protocol.get("stage_steps", ())) != [
        STAGE1_STEP,
        BASELINE_STEP,
    ]:
        raise ProtocolError(
            "compute matching requires mechanics stages [250, 1000]"
        )
    protocol_arms = mechanics_protocol.get("arms")
    if not isinstance(protocol_arms, list):
        raise ProtocolError("mechanics protocol has no arms list")
    missing_arms = sorted(set(REQUIRED_ARMS) - set(protocol_arms))
    if missing_arms:
        raise ProtocolError(
            f"mechanics protocol is missing required arms: {missing_arms}"
        )
    config_names = mechanics_protocol.get("config_names")
    if not isinstance(config_names, Mapping):
        raise ProtocolError("mechanics protocol has no config_names object")
    if any(arm not in config_names for arm in REQUIRED_ARMS):
        raise ProtocolError("mechanics protocol is missing required arm configs")

    data_root = Path(str(mechanics_protocol.get("data_path", ""))).resolve()
    if not data_root.is_dir():
        raise ProtocolError(f"mechanics data directory is missing: {data_root}")
    if (
        expected_data_path is not None
        and data_root != expected_data_path.resolve()
    ):
        raise ProtocolError(
            f"mechanics data mismatch {data_root} != "
            f"{expected_data_path.resolve()}"
        )
    current_data_hash = _data_tree_sha256(data_root)
    if current_data_hash != mechanics_protocol.get("data_tree_sha256"):
        raise ProtocolError(
            "mechanics data tree changed since the 1k runs completed"
        )

    mechanics_code_hash = tree_sha256(
        _mechanics_code_paths(repo_root, config_names),
        repo_root,
    )
    if mechanics_code_hash != mechanics_protocol.get(
        "model_and_runner_tree_sha256"
    ):
        raise ProtocolError(
            "model/config/evaluation code changed since the mechanics "
            "protocol was created"
        )

    source_hashes: dict[str, str] = {}
    for arm in REQUIRED_ARMS:
        source_path, expected_hash = _arm_source(mechanics_protocol, arm)
        source_key = str(source_path)
        actual_hash = source_hashes.get(source_key)
        if actual_hash is None:
            actual_hash = file_sha256(source_path)
            source_hashes[source_key] = actual_hash
        if actual_hash != expected_hash:
            raise ProtocolError(
                f"{arm} source checkpoint hash changed: {source_path}"
            )

    report_data: dict[str, dict[str, Any]] = {}
    input_artifacts: dict[str, str] = {
        str(mechanics_protocol_path): file_sha256(mechanics_protocol_path)
    }
    for arm in REQUIRED_ARMS:
        source_path, _ = _arm_source(mechanics_protocol, arm)
        stage1_path = _mechanics_report_path(
            mechanics_root,
            arm,
            STAGE1_STEP,
        )
        baseline_path = _mechanics_report_path(
            mechanics_root,
            arm,
            BASELINE_STEP,
        )
        stage1_report, stage1_seconds = _validate_stage_report(
            stage1_path,
            arm=arm,
            expected_source=source_path,
            expected_batch=expected_batch,
            expected_initial_step=0,
            expected_step=STAGE1_STEP,
        )
        baseline_report, baseline_seconds = _validate_stage_report(
            baseline_path,
            arm=arm,
            expected_source=source_path,
            expected_batch=expected_batch,
            expected_initial_step=STAGE1_STEP,
            expected_step=BASELINE_STEP,
        )
        stage1_config = stage1_report["adaptation"]["config"]
        baseline_config = baseline_report["adaptation"]["config"]
        comparable_stage1 = dict(stage1_config)
        comparable_baseline = dict(baseline_config)
        for ignored in ("max_steps",):
            comparable_stage1.pop(ignored, None)
            comparable_baseline.pop(ignored, None)
        if comparable_stage1 != comparable_baseline:
            changed = _protocol_difference(
                comparable_stage1,
                comparable_baseline,
            )
            raise ProtocolError(
                f"{arm} effective config changed between mechanics stages: "
                f"{changed}"
            )
        protocol_config_expectations = {
            "optimizer": mechanics_protocol.get("optimizer"),
            "lr": mechanics_protocol.get("base_lr"),
            "muon_lr": mechanics_protocol.get("muon_lr"),
            "muon_momentum": mechanics_protocol.get("muon_momentum"),
            "seed": mechanics_protocol.get("seed"),
            "epochs": mechanics_protocol.get("adapt_epochs"),
        }
        for key, expected in protocol_config_expectations.items():
            actual = baseline_config.get(key)
            if actual != expected:
                raise ProtocolError(
                    f"{baseline_path}: effective {key}={actual!r} "
                    f"does not match mechanics protocol {expected!r}"
                )
        fixed_expectations = {
            "lr_warmup_steps": 0,
            "lr_min_ratio": 1.0,
            "disable_compile": True,
            "save_optimizer_state": False,
        }
        for key, expected in fixed_expectations.items():
            if baseline_config.get(key) != expected:
                raise ProtocolError(
                    f"{baseline_path}: expected effective {key}={expected!r}, "
                    f"found {baseline_config.get(key)!r}"
                )
        state_path = _training_state_path(mechanics_root, arm)
        metrics_path = _mechanics_metrics_path(mechanics_root, arm)
        _metric_values(metrics_path)
        input_artifacts.update(
            {
                str(stage1_path): file_sha256(stage1_path),
                str(baseline_path): file_sha256(baseline_path),
                str(state_path): file_sha256(state_path),
                str(metrics_path): file_sha256(metrics_path),
            }
        )
        report_data[arm] = {
            "stage1_seconds": stage1_seconds,
            "stage2_seconds": baseline_seconds,
            "cumulative_seconds": stage1_seconds + baseline_seconds,
            "training_state": str(state_path.resolve()),
            "metrics": str(metrics_path.resolve()),
            "effective_config": baseline_config,
        }

    comparisons: list[dict[str, Any]] = []
    for name, candidate_arm, parent_arm in PAIRINGS:
        candidate_seconds = report_data[candidate_arm]["cumulative_seconds"]
        parent_seconds = report_data[parent_arm]["cumulative_seconds"]
        target, ideal_target, projected_mismatch = nearest_parent_target(
            candidate_seconds,
            parent_seconds,
        )
        parent_config = report_data[parent_arm]["effective_config"]
        required_config_values = (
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
        missing = [
            key for key in required_config_values if key not in parent_config
        ]
        if missing:
            raise ProtocolError(
                f"{parent_arm} report is missing effective config values: "
                f"{missing}"
            )
        source_path, source_hash = _arm_source(mechanics_protocol, parent_arm)
        parent_run_id = f"{parent_arm}_to_{target}"
        comparisons.append(
            {
                "name": name,
                "candidate_arm": candidate_arm,
                "candidate_step": BASELINE_STEP,
                "candidate_cumulative_training_seconds": candidate_seconds,
                "candidate_metrics": report_data[candidate_arm]["metrics"],
                "parent_arm": parent_arm,
                "parent_baseline_step": BASELINE_STEP,
                "parent_baseline_training_seconds": parent_seconds,
                "parent_seconds_per_step": parent_seconds / BASELINE_STEP,
                "ideal_parent_target_step": ideal_target,
                "parent_target_step": target,
                "parent_extension_steps": target - BASELINE_STEP,
                "projected_parent_total_training_seconds": (
                    target * parent_seconds / BASELINE_STEP
                ),
                "projected_time_mismatch_seconds": projected_mismatch,
                "parent_training_state": report_data[parent_arm][
                    "training_state"
                ],
                "parent_config_name": str(config_names[parent_arm]),
                "parent_source_checkpoint": str(source_path),
                "parent_source_sha256": source_hash,
                "parent_run_id": parent_run_id,
                "effective_training_config": {
                    key: parent_config[key]
                    for key in required_config_values
                },
                "output_dir": str(
                    (output_root / "runs" / parent_run_id).resolve()
                ),
                "eval_dir": str(
                    (
                        output_root
                        / "runs"
                        / parent_run_id
                        / f"eval_step_{target}"
                    ).resolve()
                ),
            }
        )

    current_code_hash = tree_sha256(
        _current_code_paths(repo_root, config_names),
        repo_root,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": "compute_matched_parent_extensions",
        "timing_basis": (
            "sum(runtime_seconds.training_loop_including_interval_saves) "
            "for mechanics steps 0->250 and 250->1000"
        ),
        "target_rule": (
            "max(1000, floor(candidate_seconds / "
            "(parent_seconds / 1000) + 0.5))"
        ),
        "repo_root": str(repo_root),
        "mechanics_root": str(mechanics_root),
        "output_root": str(output_root),
        "mechanics_protocol_sha256": file_sha256(mechanics_protocol_path),
        "mechanics_model_and_runner_tree_sha256": mechanics_code_hash,
        "compute_match_code_tree_sha256": current_code_hash,
        "input_artifact_sha256": dict(sorted(input_artifacts.items())),
        "source_checkpoint_sha256": dict(sorted(source_hashes.items())),
        "data_path": str(data_root),
        "data_tree_sha256": current_data_hash,
        "mechanics_batch": expected_batch,
        "eval_batch": eval_batch,
        "baseline_stage_steps": [STAGE1_STEP, BASELINE_STEP],
        "adapt_epochs": int(mechanics_protocol["adapt_epochs"]),
        "recovery_keep": 1,
        "wandb_mode": "disabled",
        "runtime": _runtime_fingerprint(),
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
                "DRM_MEMORY_COMPUTE_MATCH_ID."
            )
        return protocol_path
    if output_root.exists() and any(output_root.iterdir()):
        raise ProtocolError(
            "refusing to attach a protocol to a nonempty namespace: "
            f"{output_root}"
        )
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
) -> float:
    report = _load_json(report_path)
    adaptation = report.get("adaptation")
    if not isinstance(adaptation, Mapping):
        raise ProtocolError(f"{report_path}: missing adaptation object")
    initial = int(adaptation.get("fresh_stage_initial_step", -1))
    target = int(adaptation.get("optimizer_steps", -1))
    expected_target = int(comparison["parent_target_step"])
    if initial != BASELINE_STEP or target != expected_target:
        raise ProtocolError(
            f"{report_path}: expected extension "
            f"{BASELINE_STEP}->{expected_target}, found {initial}->{target}"
        )
    config = adaptation.get("config")
    if not isinstance(config, Mapping):
        raise ProtocolError(f"{report_path}: missing effective config")
    if int(config.get("global_batch_size", -1)) != expected_batch:
        raise ProtocolError(f"{report_path}: batch mismatch")
    source = report.get("source")
    if not isinstance(source, Mapping):
        raise ProtocolError(f"{report_path}: missing source metadata")
    if Path(str(source.get("checkpoint", ""))).resolve() != Path(
        str(comparison["parent_source_checkpoint"])
    ).resolve():
        raise ProtocolError(f"{report_path}: source checkpoint mismatch")
    resume = report.get("resume")
    if not isinstance(resume, Mapping):
        raise ProtocolError(f"{report_path}: missing resume metadata")
    expected_state = Path(str(comparison["parent_training_state"])).resolve()
    actual_state = Path(str(resume.get("checkpoint", ""))).resolve()
    if actual_state != expected_state:
        raise ProtocolError(
            f"{report_path}: resumed from {actual_state}, expected "
            f"{expected_state}"
        )
    if (
        int(resume.get("resumed_from_step", -1)) != BASELINE_STEP
        or resume.get("dataloader_position_exact") is not True
    ):
        raise ProtocolError(f"{report_path}: resume was not exact")
    runtime = report.get("runtime_seconds")
    if not isinstance(runtime, Mapping):
        raise ProtocolError(f"{report_path}: missing runtime")
    return _finite_positive(
        runtime.get("training_loop_including_interval_saves"),
        label=f"{report_path} extension training seconds",
    )


def build_summary(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    batch = int(protocol["mechanics_batch"])
    for comparison in protocol["comparisons"]:
        target = int(comparison["parent_target_step"])
        if target <= BASELINE_STEP:
            raise ProtocolError(
                f"{comparison['name']}: candidate did not require a parent "
                "extension; this runner only materializes extended controls"
            )
        output_dir = Path(str(comparison["output_dir"]))
        report_path = output_dir / "finetune_report.json"
        checkpoint_path = output_dir / f"step_{target}"
        state_path = output_dir / f"training_state_step_{target}.pt"
        if not checkpoint_path.is_file() or not state_path.is_file():
            raise ProtocolError(
                f"{comparison['name']}: missing final checkpoint/training state"
            )
        extension_seconds = _validate_extension_report(
            report_path,
            comparison=comparison,
            expected_batch=batch,
        )
        parent_metrics_path = (
            Path(str(comparison["eval_dir"]))
            / f"step_{target}"
            / "metrics.json"
        )
        candidate_metrics = _metric_values(
            Path(str(comparison["candidate_metrics"]))
        )
        parent_metrics = _metric_values(parent_metrics_path)
        candidate_seconds = float(
            comparison["candidate_cumulative_training_seconds"]
        )
        parent_baseline_seconds = float(
            comparison["parent_baseline_training_seconds"]
        )
        parent_total_seconds = parent_baseline_seconds + extension_seconds
        mismatch = parent_total_seconds - candidate_seconds
        row: dict[str, Any] = {
            "comparison": comparison["name"],
            "candidate_arm": comparison["candidate_arm"],
            "candidate_step": comparison["candidate_step"],
            "candidate_training_seconds": candidate_seconds,
            "parent_arm": comparison["parent_arm"],
            "parent_target_step": target,
            "parent_baseline_training_seconds": parent_baseline_seconds,
            "parent_extension_training_seconds": extension_seconds,
            "parent_total_training_seconds": parent_total_seconds,
            "projected_time_mismatch_seconds": comparison[
                "projected_time_mismatch_seconds"
            ],
            "actual_time_mismatch_seconds": mismatch,
            "absolute_time_mismatch_seconds": abs(mismatch),
            "actual_time_mismatch_fraction": mismatch / candidate_seconds,
            "parent_checkpoint": str(checkpoint_path.resolve()),
            "parent_training_state": str(state_path.resolve()),
            "parent_metrics": str(parent_metrics_path.resolve()),
        }
        for name, value in candidate_metrics.items():
            row[f"candidate_{name}"] = value
        for name, value in parent_metrics.items():
            row[f"parent_{name}"] = value
            row[f"candidate_minus_parent_{name}"] = (
                candidate_metrics[name] - value
            )
        rows.append(row)
    return rows


SUMMARY_COLUMNS = (
    "comparison",
    "candidate_arm",
    "candidate_step",
    "candidate_training_seconds",
    "parent_arm",
    "parent_target_step",
    "parent_baseline_training_seconds",
    "parent_extension_training_seconds",
    "parent_total_training_seconds",
    "projected_time_mismatch_seconds",
    "actual_time_mismatch_seconds",
    "absolute_time_mismatch_seconds",
    "actual_time_mismatch_fraction",
    "candidate_accuracy",
    "parent_accuracy",
    "candidate_minus_parent_accuracy",
    "candidate_lm_loss",
    "parent_lm_loss",
    "candidate_minus_parent_lm_loss",
    "candidate_pass_at_1",
    "parent_pass_at_1",
    "candidate_minus_parent_pass_at_1",
    "candidate_pass_at_2",
    "parent_pass_at_2",
    "candidate_minus_parent_pass_at_2",
    "candidate_pass_at_32",
    "parent_pass_at_32",
    "candidate_minus_parent_pass_at_32",
    "parent_checkpoint",
    "parent_training_state",
    "parent_metrics",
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
        lines.append(
            "\t".join(str(row.get(column, "")) for column in SUMMARY_COLUMNS)
        )
    tsv_rendered = "\n".join(lines) + "\n"
    for path, rendered in (
        (json_path, json_rendered),
        (tsv_path, tsv_rendered),
    ):
        if path.exists() and path.read_text(encoding="utf-8") != rendered:
            raise ProtocolError(
                f"refusing to overwrite changed compute-match summary: "
                f"{path}"
            )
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
    "parent_arm",
    "parent_target_step",
    "ideal_parent_target_step",
    "parent_extension_steps",
    "candidate_cumulative_training_seconds",
    "parent_baseline_training_seconds",
    "projected_parent_total_training_seconds",
    "projected_time_mismatch_seconds",
    "parent_training_state",
    "parent_config_name",
    "parent_source_checkpoint",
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
            "--expected-batch",
            type=_positive_int,
            default=88,
        )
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
        raise ProtocolError(
            f"compute-match protocol mismatch before summary; "
            f"changed fields={changed}"
        )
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
