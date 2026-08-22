#!/usr/bin/env python3
"""Confirm each candidate's two fastest safe GH200 batch pilots."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import time

from scripts.run_codet5_compute_matched_finals import (
    ARCGEN,
    BASE,
    CANDIDATES,
    FORGE,
    LARGE_MODEL,
    MEGA,
    NVARC,
    PILOTS,
    PYTHON,
    ROOT,
    SMALL_MODEL,
    START_STEP,
    XFORMERS,
    atomic_json,
    layer_limit,
    max_length,
    model_path,
    source_checkpoint,
    stream_process,
    train_config,
)


CONFIRM_STEPS = int(os.environ.get("DRM_BATCH_CONFIRM_STEPS", "40"))


def microbatch_options(name: str, batch: int, baseline: int) -> tuple[int, ...]:
    """Probe larger encoder chunks where the shallow/small encoder may allow it."""
    values = {baseline}
    if name.startswith("large_fast") or name.startswith("small_"):
        values.add(min(batch, baseline * 2))
    return tuple(sorted(values))


def elapsed_training_seconds(path: Path) -> int | None:
    text = path.read_text(encoding="utf-8", errors="replace")
    clean = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text).replace("\r", "\n")
    rows = re.findall(r"\[(?:(\d+):)?(\d+):(\d+)<00:00", clean)
    if not rows:
        return None
    hours, minutes, seconds = rows[-1]
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)


def peak_reserved_gib(path: Path) -> float | None:
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"CUDA peak memory:[^\n]*reserved=([0-9.]+) GiB", text)
    return float(matches[-1]) if matches else None


def cleanup_checkpoint(path: Path) -> None:
    resolved_root = PILOTS.resolve()
    resolved = path.resolve()
    if resolved_root not in resolved.parents or not resolved.name.startswith("step_"):
        raise RuntimeError(f"refusing unexpected checkpoint cleanup: {resolved}")
    if resolved.is_file():
        resolved.unlink()
    latest = resolved.parent / "latest_checkpoint.json"
    if latest.is_file():
        latest.unlink()


def main() -> None:  # noqa: PLR0912
    while not (PILOTS / "COMPLETE").is_file():
        if (PILOTS / "FAILED").is_file():
            raise RuntimeError(f"batch pilots failed: {PILOTS}")
        time.sleep(30)
    lock = (PILOTS / "batch_confirmation.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    marker = PILOTS / "BATCH_CONFIRMED"
    if marker.is_file():
        return
    payload = json.loads((PILOTS / "summary.json").read_text())
    initial_rows = payload.get("initial_rows", payload["rows"])
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": f"{XFORMERS}:{ROOT}",
            "PYTHONUNBUFFERED": "1",
            "DISABLE_COMPILE": "1",
            "USE_TF": "0",
            "TRANSFORMERS_NO_TF": "1",
            "WANDB_MODE": "disabled",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": str(BASE / "cache/huggingface"),
            "DRM_CODET5_LARGE_MODEL_PATH": str(LARGE_MODEL),
            "DRM_CODET5_MODEL_PATH": str(SMALL_MODEL),
        }
    )
    confirmation_rows: list[dict[str, object]] = []
    for name in CANDIDATES:
        eligible = [
            row
            for row in initial_rows
            if row["candidate"] == name
            and int(row["exit_status"]) == 0
            and float(row["peak_reserved_gib"]) <= 80.0
            and row.get("training_examples_per_second") is not None
        ]
        selected = sorted(
            eligible,
            key=lambda row: (float(row["training_examples_per_second"]), int(row["batch"])),
            reverse=True,
        )[:2]
        if not selected:
            raise RuntimeError(f"no safe pilot batch for {name}")
        for pilot in selected:
            batch = int(pilot["batch"])
            for microbatch in microbatch_options(
                name, batch, int(pilot["encoder_microbatch"])
            ):
                endpoint = START_STEP + CONFIRM_STEPS
                arm = (
                    PILOTS
                    / "confirmations"
                    / name
                    / f"batch_{batch}_micro_{microbatch}"
                )
                checkpoints = arm / "scratch_checkpoints"
                report_path = arm / "confirmation.json"
                checkpoint = checkpoints / f"step_{endpoint}"
                if report_path.is_file():
                    confirmation_rows.append(json.loads(report_path.read_text()))
                    continue
                command = [
                    PYTHON,
                    "-m",
                    "torch.distributed.run",
                    "--nproc-per-node",
                    "1",
                    "--rdzv_backend=c10d",
                    "--rdzv_endpoint=localhost:0",
                    "--nnodes=1",
                    "pretrain.py",
                    "--config-name",
                    train_config(name),
                    f"data_paths=[{NVARC},{MEGA},{ARCGEN},{FORGE}]",
                    "data_sampling_weights=[0.72,0.135,0.045,0.10]",
                    "data_sampling_weight_unit=example",
                    "data_seed_offset=0",
                    "epochs=10",
                    f"global_batch_size={batch}",
                    f"max_steps={endpoint}",
                    f"stop_after_steps={endpoint}",
                    f"load_checkpoint={source_checkpoint(name)}",
                    "resume_checkpoint_state=true",
                    "resume_optimizer_allow_appended_params=false",
                    "save_optimizer_state=true",
                    f"checkpoint_path={checkpoints}",
                    "checkpoint_interval_steps=null",
                    "checkpoint_keep=1",
                    f"arch.support_codet5_model_path={model_path(name)}",
                    f"arch.support_codet5_max_length={max_length(name)}",
                    "arch.support_codet5_truncation_side=left",
                    "arch.support_codet5_sort_by_length=true",
                    "arch.support_codet5_attention_backend=xformers",
                    f"arch.support_codet5_encoder_layer_limit={layer_limit(name)}",
                    f"arch.support_codet5_encoder_microbatch_size={microbatch}",
                    "lr=2.0e-5",
                    "lr_min_ratio=0.3",
                    "lr_warmup_steps=10",
                    f"lr_schedule_offset_step={START_STEP}",
                    "lr_warmup_start_ratio=0.3",
                    "weight_decay=0.1",
                    "support_aux_loss=none",
                    "support_aux_weight=0.0",
                    f"run_name=compute-match-confirm-{name}-b{batch}",
                    "project_name=arc2026-drm-codet5-compute-match",
                    "seed=42",
                ]
                log_path = arm / "train.log"
                status, wall_seconds = stream_process(command, log_path, env)
                training_seconds = elapsed_training_seconds(log_path)
                report = {
                    "candidate": name,
                    "batch": batch,
                    "encoder_microbatch": microbatch,
                    "max_prompt_tokens": max_length(name),
                    "steps": CONFIRM_STEPS,
                    "examples": batch * CONFIRM_STEPS,
                    "exit_status": status,
                    "wall_seconds": wall_seconds,
                    "training_seconds": training_seconds,
                    "peak_reserved_gib": peak_reserved_gib(log_path),
                    "initial_pilot_peak_reserved_gib": pilot["peak_reserved_gib"],
                    "source_pilot_artifact": pilot["artifact"],
                }
                if training_seconds:
                    report["training_examples_per_second"] = (
                        report["examples"] / training_seconds
                    )
                atomic_json(report_path, report)
                if status == 0:
                    cleanup_checkpoint(checkpoint)
                confirmation_rows.append(report)
    confirmed: dict[str, dict[str, object]] = {}
    for name in CANDIDATES:
        rows = [
            row
            for row in confirmation_rows
            if row["candidate"] == name
            and int(row["exit_status"]) == 0
            and row.get("training_examples_per_second") is not None
            and row.get("peak_reserved_gib") is not None
            and float(row["peak_reserved_gib"]) <= 80.0
        ]
        if not rows:
            raise RuntimeError(f"no successful confirmation for {name}")
        best = max(
            rows,
            key=lambda row: (float(row["training_examples_per_second"]), int(row["batch"])),
        )
        confirmed[name] = {
            "batch": best["batch"],
            "encoder_microbatch": best["encoder_microbatch"],
            "pilot_training_seconds": best["training_seconds"],
            "pilot_wall_seconds": best["wall_seconds"],
            "training_examples_per_second": best["training_examples_per_second"],
            "peak_reserved_gib": best["peak_reserved_gib"],
            "selection_source": (
                "40-step confirmation of two fastest safe 12-step physical "
                "batches and candidate-appropriate encoder microbatches"
            ),
        }
    payload.update(
        {
            "initial_rows": initial_rows,
            "confirmation_rows": confirmation_rows,
            "selected": confirmed,
            "batch_confirmation_steps": CONFIRM_STEPS,
            "batch_confirmation_status": "complete",
        }
    )
    atomic_json(PILOTS / "summary.json", payload)
    marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


if __name__ == "__main__":
    main()
