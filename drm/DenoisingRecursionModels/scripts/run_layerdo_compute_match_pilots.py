#!/usr/bin/env python3
"""Build and confirm GH200 batch frontiers for GCS layer-dropout encoders."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts.codet5_compute_match_registry import (
    BASE,
    EXPANDED_PILOTS,
    ORIGINAL_PILOTS,
    START_STEP,
    Candidate,
    candidates,
    encoder_selection_overrides,
    layerdo_candidates,
)


ROOT = Path(os.environ.get("DRM_ROOT", str(BASE / "repo_codet5_compute_match_20260816")))
PYTHON = os.environ.get("DRM_PYTHON", str(BASE / "venv/bin/python"))
XFORMERS = BASE / "deps/xformers_0_0_30_torch270_cu128_20260816"
SOURCE_ROOT = BASE / "runs/drm_w1280_eos1_switchback_from400000/checkpoints"
SOURCE = SOURCE_ROOT / f"step_{START_STEP}"
NVARC = BASE / "data/drm_pool_nvarc_v2_all_seed42"
MEGA = BASE / "data/drm_pool_arc_mega_8m_seed1039"
ARCGEN = BASE / "data/drm_pool_arc_gen_v2_all_seed2036"
FORGE = BASE / "data/drm_pool_concept_forge_train_safe_seed20260815"
PILOT_STEPS = int(os.environ.get("DRM_LAYERDO_PILOT_STEPS", "12"))
CONFIRM_STEPS = int(os.environ.get("DRM_LAYERDO_CONFIRM_STEPS", "40"))
HEADROOM_GIB = float(os.environ.get("DRM_LAYERDO_HEADROOM_GIB", "80"))


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def wait_for_original() -> dict[str, object]:
    while not (ORIGINAL_PILOTS / "BATCH_CONFIRMED").is_file():
        if (ORIGINAL_PILOTS / "FAILED").is_file():
            raise RuntimeError(f"original candidate pilots failed: {ORIGINAL_PILOTS}")
        time.sleep(30)
    return json.loads((ORIGINAL_PILOTS / "summary.json").read_text())


def stream_process(
    command: list[str], log_path: Path, env: dict[str, str]
) -> tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        status = process.wait()
    return status, time.monotonic() - started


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
    resolved_root = EXPANDED_PILOTS.resolve()
    resolved = path.resolve()
    if resolved_root not in resolved.parents or resolved.parent.name != "scratch_checkpoints":
        raise RuntimeError(f"refusing unexpected checkpoint cleanup: {resolved}")
    if resolved.is_file():
        resolved.unlink()
    latest = resolved.parent / "latest_checkpoint.json"
    if latest.is_file():
        latest.unlink()


def environment() -> dict[str, str]:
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
        }
    )
    return env


def ensure_source(candidate: Candidate, env: dict[str, str]) -> None:
    checkpoint = candidate.source_checkpoint
    if checkpoint.is_file():
        return
    root = checkpoint.parent
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"incomplete layer-drop source conversion: {root}")
    if root.exists():
        root.rmdir()
    command = [
        PYTHON,
        "-u",
        "initialize_codet5_residual_from_checkpoint.py",
        "--source",
        str(SOURCE),
        "--source-config",
        str(SOURCE_ROOT / "all_config.yaml"),
        "--preserve-optimizer-state",
        "--output-root",
        str(root),
        "--data-path",
        str(NVARC),
        "--config-name",
        candidate.train_config,
        "--codet5-model-path",
        str(candidate.model_path),
        "--seed",
        "42",
    ]
    if candidate.encoder_layer_indices:
        command.extend(
            [
                "--encoder-layer-indices",
                ",".join(str(index) for index in candidate.encoder_layer_indices),
            ]
        )
    status, _ = stream_process(
        command,
        EXPANDED_PILOTS / "conversion_logs" / f"{candidate.name}.log",
        env,
    )
    if status or not checkpoint.is_file():
        raise RuntimeError(f"source conversion failed for {candidate.name}: {status}")


def batch_grid(candidate: Candidate) -> tuple[int, ...]:
    if candidate.name == "longt5_layerdo_full_edit":
        return (32, 48, 64, 80, 96, 112, 128, 140, 160, 192)
    if candidate.encoder_layer_indices:
        if len(candidate.encoder_layer_indices) == 4:
            # Prefix-4 arms already locate the useful frontier at 128-140.
            # Explicit selection changes block identity, not tensor shapes.
            return (128, 140, 160)
        if len(candidate.encoder_layer_indices) == 6:
            return (96, 112, 128, 140, 160)
    return (64, 80, 96, 112, 128, 140, 160, 192)


def pilot_microbatches(candidate: Candidate) -> tuple[int, ...]:
    values = []
    value = candidate.default_encoder_microbatch
    while value >= 1:
        values.append(value)
        value //= 2
    return tuple(values)


def train_command(
    candidate: Candidate,
    *,
    batch: int,
    microbatch: int,
    steps: int,
    checkpoint_root: Path,
    run_name: str,
) -> list[str]:
    endpoint = START_STEP + steps
    return [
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
        candidate.train_config,
        f"data_paths=[{NVARC},{MEGA},{ARCGEN},{FORGE}]",
        "data_sampling_weights=[0.72,0.135,0.045,0.10]",
        "data_sampling_weight_unit=example",
        "data_seed_offset=0",
        "epochs=10",
        f"global_batch_size={batch}",
        f"max_steps={endpoint}",
        f"stop_after_steps={endpoint}",
        f"load_checkpoint={candidate.source_checkpoint}",
        "resume_checkpoint_state=true",
        "resume_optimizer_allow_appended_params=false",
        "save_optimizer_state=true",
        f"checkpoint_path={checkpoint_root}",
        "checkpoint_interval_steps=null",
        "checkpoint_keep=1",
        f"arch.support_codet5_model_path={candidate.model_path}",
        f"arch.support_codet5_max_length={candidate.max_prompt_tokens}",
        "arch.support_codet5_prompt_format=legacy",
        "arch.support_codet5_truncation_side=left",
        "arch.support_codet5_sort_by_length=true",
        f"arch.support_codet5_attention_backend={candidate.attention_backend}",
        *encoder_selection_overrides(candidate),
        f"arch.support_codet5_encoder_microbatch_size={microbatch}",
        "lr=2.0e-5",
        "lr_min_ratio=0.3",
        f"lr_warmup_steps={max(1, steps // 4)}",
        f"lr_schedule_offset_step={START_STEP}",
        "lr_warmup_start_ratio=0.3",
        "weight_decay=0.1",
        "support_aux_loss=none",
        "support_aux_weight=0.0",
        f"run_name={run_name}",
        "project_name=arc2026-drm-codet5-compute-match",
        "seed=42",
    ]


def measure(
    candidate: Candidate,
    *,
    batch: int,
    microbatch: int,
    steps: int,
    arm: Path,
    env: dict[str, str],
    kind: str,
) -> dict[str, object]:
    report_path = arm / f"{kind}.json"
    if report_path.is_file():
        return json.loads(report_path.read_text())
    checkpoint_root = arm / "scratch_checkpoints"
    endpoint = START_STEP + steps
    command = train_command(
        candidate,
        batch=batch,
        microbatch=microbatch,
        steps=steps,
        checkpoint_root=checkpoint_root,
        run_name=f"compute-match-{kind}-{candidate.name}-b{batch}-m{microbatch}",
    )
    log_path = arm / "train.log"
    status, wall_seconds = stream_process(command, log_path, env)
    training_seconds = elapsed_training_seconds(log_path)
    report: dict[str, object] = {
        "candidate": candidate.name,
        "batch": batch,
        "encoder_microbatch": microbatch,
        "max_prompt_tokens": candidate.max_prompt_tokens,
        "encoder_layer_limit": candidate.encoder_layer_limit,
        "encoder_layer_indices": list(candidate.encoder_layer_indices),
        "attention_backend": candidate.attention_backend,
        "steps": steps,
        "examples": batch * steps,
        "exit_status": status,
        "wall_seconds": wall_seconds,
        "training_seconds": training_seconds,
        "peak_reserved_gib": peak_reserved_gib(log_path),
    }
    if training_seconds:
        report["training_examples_per_second"] = batch * steps / training_seconds
    atomic_json(report_path, report)
    if status == 0:
        cleanup_checkpoint(checkpoint_root / f"step_{endpoint}")
    return report


def successful(row: dict[str, object]) -> bool:
    return (
        int(row["exit_status"]) == 0
        and row.get("training_examples_per_second") is not None
        and row.get("peak_reserved_gib") is not None
        and float(row["peak_reserved_gib"]) <= HEADROOM_GIB
    )


def run_pilots(candidate: Candidate, env: dict[str, str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for batch in batch_grid(candidate):
        safe_at_batch = False
        for microbatch in pilot_microbatches(candidate):
            arm = EXPANDED_PILOTS / "arms" / candidate.name / f"batch_{batch}_micro_{microbatch}"
            row = measure(
                candidate,
                batch=batch,
                microbatch=microbatch,
                steps=PILOT_STEPS,
                arm=arm,
                env=env,
                kind="pilot",
            )
            rows.append(row)
            if int(row["exit_status"]) == 0:
                safe_at_batch = successful(row)
                break
        if not safe_at_batch:
            break
    return rows


def run_confirmations(
    candidate: Candidate,
    pilot_rows: list[dict[str, object]],
    env: dict[str, str],
) -> list[dict[str, object]]:
    leaders = sorted(
        (row for row in pilot_rows if successful(row)),
        key=lambda row: (float(row["training_examples_per_second"]), int(row["batch"])),
        reverse=True,
    )[:2]
    if not leaders:
        raise RuntimeError(f"no safe pilot batch for {candidate.name}")
    rows: list[dict[str, object]] = []
    for pilot in leaders:
        batch = int(pilot["batch"])
        baseline = int(pilot["encoder_microbatch"])
        for microbatch in sorted({baseline, min(batch, baseline * 2)}):
            arm = (
                EXPANDED_PILOTS
                / "confirmations"
                / candidate.name
                / f"batch_{batch}_micro_{microbatch}"
            )
            row = measure(
                candidate,
                batch=batch,
                microbatch=microbatch,
                steps=CONFIRM_STEPS,
                arm=arm,
                env=env,
                kind="confirmation",
            )
            row["source_pilot"] = pilot
            atomic_json(arm / "confirmation.json", row)
            rows.append(row)
    return rows


def selection(rows: list[dict[str, object]]) -> dict[str, object]:
    eligible = [row for row in rows if successful(row)]
    if not eligible:
        raise RuntimeError("no safe confirmation")
    best = max(
        eligible,
        key=lambda row: (float(row["training_examples_per_second"]), int(row["batch"])),
    )
    return {
        "batch": best["batch"],
        "encoder_microbatch": best["encoder_microbatch"],
        "pilot_training_seconds": best["training_seconds"],
        "pilot_wall_seconds": best["wall_seconds"],
        "training_examples_per_second": best["training_examples_per_second"],
        "peak_reserved_gib": best["peak_reserved_gib"],
        "selection_source": "40-step confirmation of the two fastest safe physical batches",
    }


def main() -> None:
    EXPANDED_PILOTS.mkdir(parents=True, exist_ok=True)
    lock = (EXPANDED_PILOTS / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    for marker in ("FAILED", "COMPLETE", "BATCH_CONFIRMED"):
        path = EXPANDED_PILOTS / marker
        if path.is_file():
            path.unlink()
    (EXPANDED_PILOTS / "STARTED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    original = wait_for_original()
    env = environment()
    pilot_rows: list[dict[str, object]] = []
    confirmation_rows: list[dict[str, object]] = []
    selected = dict(original["selected"])
    for candidate in layerdo_candidates():
        if not candidate.model_path.is_dir():
            raise FileNotFoundError(candidate.model_path)
        ensure_source(candidate, env)
        family_pilots = run_pilots(candidate, env)
        family_confirmations = run_confirmations(candidate, family_pilots, env)
        pilot_rows.extend(family_pilots)
        confirmation_rows.extend(family_confirmations)
        selected[candidate.name] = selection(family_confirmations)
        atomic_json(
            EXPANDED_PILOTS / "progress.json",
            {
                "completed_layerdo_candidates": [
                    name for name in selected if name.startswith(("code_layerdo_", "longt5_layerdo_"))
                ],
                "selected": selected,
            },
        )
    payload = {
        "format_version": 2,
        "status": "complete",
        "headroom_rule": f"peak reserved memory <= {HEADROOM_GIB:g} GiB on a 96 GiB GH200",
        "pilot_steps": PILOT_STEPS,
        "batch_confirmation_steps": CONFIRM_STEPS,
        "original_summary": str(ORIGINAL_PILOTS / "summary.json"),
        "original_selected": original["selected"],
        "layerdo_pilot_rows": pilot_rows,
        "layerdo_confirmation_rows": confirmation_rows,
        "selected": selected,
        "candidate_registry": [candidate.serializable() for candidate in candidates()],
        "base_controls_eligible": False,
        "inherited_weights_reinitialized": False,
    }
    atomic_json(EXPANDED_PILOTS / "summary.json", payload)
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (EXPANDED_PILOTS / "BATCH_CONFIRMED").write_text(timestamp + "\n")
    (EXPANDED_PILOTS / "COMPLETE").write_text(timestamp + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        EXPANDED_PILOTS.mkdir(parents=True, exist_ok=True)
        (EXPANDED_PILOTS / "FAILED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise
