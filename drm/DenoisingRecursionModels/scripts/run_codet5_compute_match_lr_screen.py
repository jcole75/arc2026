#!/usr/bin/env python3
"""Tune all original and layer-dropout candidates under equal GH200 time."""

from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts.codet5_compute_match_registry import (
    BASE,
    EXPANDED_PILOTS,
    START_STEP,
    candidates,
    encoder_selection_overrides,
)
from scripts.split_drm_eval_pool import validate_materialized_contract


ROOT = Path(os.environ.get("DRM_ROOT", str(BASE / "repo_codet5_compute_match_20260816")))
PYTHON = os.environ.get("DRM_PYTHON", str(BASE / "venv/bin/python"))
RUN = Path(
    os.environ.get(
        "DRM_LR_RUN",
        str(BASE / "runs/drm_w1280_codet5_compute_match_lr_screen_20260816"),
    )
)
XFORMERS = BASE / "deps/xformers_0_0_30_torch270_cu128_20260816"
NVARC = BASE / "data/drm_pool_nvarc_v2_all_seed42"
MEGA = BASE / "data/drm_pool_arc_mega_8m_seed1039"
ARCGEN = BASE / "data/drm_pool_arc_gen_v2_all_seed2036"
FORGE = BASE / "data/drm_pool_concept_forge_train_safe_seed20260815"
PROBE_SPLIT = BASE / "data/concept_forge_data_experiment_20260815/forge_probe_compute_match_split_20260816"
LR_TUNE = PROBE_SPLIT / "lr_tune32"
WALL_BUDGET = float(os.environ.get("DRM_LR_SCREEN_WALL_SECONDS", "300"))
PEAKS = tuple(float(value) for value in os.environ.get("DRM_LR_PEAKS", "1e-5 2e-5 4e-5").split())
LR_PRIORITY = (
    "large_full_edit",
    "large_fast2_edit",
    "large_fast3_edit",
    "code_layerdo_full_edit",
    "longt5_layerdo_full_edit",
    "code_layerdo_anchor0_protected3_edit",
    "code_layerdo_spread4_eligible_edit",
    "code_layerdo_anchor0_protected5_edit",
    "code_layerdo_spread6_eligible_edit",
    "longt5_layerdo_spread4_edit",
    "code_layerdo_fast2_edit",
    "longt5_layerdo_fast2_edit",
    "code_layerdo_fast3_edit",
    "longt5_layerdo_fast3_edit",
    "code_layerdo_fast4_edit",
    "longt5_layerdo_fast4_edit",
    "large_fast4_edit",
    "small_edit_4096",
    "small_edit_2100",
    "small_edit_1536",
    "small_edit_1024",
    "small_noedit_2100",
    "codet5_base_v233_full_edit",
    "longt5_small_v2_full_edit",
    "longt5_base_full_edit",
)


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def wait_for_pilots() -> dict[str, object]:
    expected = {candidate.name for candidate in candidates()}
    while True:
        if (EXPANDED_PILOTS / "BATCH_CONFIRMED").is_file():
            payload = json.loads((EXPANDED_PILOTS / "summary.json").read_text())
            selected = set(payload.get("selected", {}))
            if expected.issubset(selected):
                return payload
        if (EXPANDED_PILOTS / "FAILED").is_file():
            raise RuntimeError(f"expanded batch pilots failed: {EXPANDED_PILOTS}")
        time.sleep(30)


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


def steps_for_budget(selected: dict[str, object]) -> int:
    training = float(selected["pilot_training_seconds"])
    setup = max(float(selected["pilot_wall_seconds"]) - training, 0.0)
    usable = max(WALL_BUDGET - setup, training)
    examples_per_second = float(selected["training_examples_per_second"])
    return max(12, math.floor(usable * examples_per_second / int(selected["batch"])))


def cleanup_checkpoint(path: Path) -> None:
    resolved = path.resolve()
    if RUN.resolve() not in resolved.parents or not resolved.name.startswith("step_"):
        raise RuntimeError(f"refusing unexpected LR checkpoint cleanup: {resolved}")
    if resolved.is_file():
        resolved.unlink()
    latest = resolved.parent / "latest_checkpoint.json"
    if latest.is_file():
        latest.unlink()


def rank(row: dict[str, object]) -> tuple[float, ...]:
    return (
        float(row["pass_at_2"]),
        float(row["pass_at_10"]),
        float(row["pass_at_1"]),
        float(row["cell_accuracy"]),
        -float(row["lm_loss"]),
    )


def run_arm(candidate, peak: float, pilot_summary: dict[str, object], env: dict[str, str]) -> dict[str, object]:
    selected = pilot_summary["selected"][candidate.name]
    batch = int(selected["batch"])
    microbatch = int(selected["encoder_microbatch"])
    steps = steps_for_budget(selected)
    endpoint = START_STEP + steps
    warmup = max(1, steps // 4)
    peak_tag = f"{peak:.0e}".replace("-", "m")
    arm = RUN / "arms" / candidate.name / f"lr_{peak_tag}"
    checkpoints = arm / "checkpoints"
    results = arm / "results"
    report_path = arm / "train_report.json"
    checkpoint = checkpoints / f"step_{endpoint}"
    metrics_path = results / f"step_{endpoint}" / "metrics.json"
    if not candidate.source_checkpoint.is_file():
        raise FileNotFoundError(candidate.source_checkpoint)
    if not report_path.is_file():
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
            f"checkpoint_path={checkpoints}",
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
            f"lr={peak}",
            f"lr_min_ratio={6.0e-6 / peak}",
            f"lr_warmup_steps={warmup}",
            f"lr_schedule_offset_step={START_STEP}",
            f"lr_warmup_start_ratio={6.0e-6 / peak}",
            "weight_decay=0.1",
            "support_aux_loss=none",
            "support_aux_weight=0.0",
            f"run_name=compute-match-lr-{candidate.name}-{peak_tag}",
            "project_name=arc2026-drm-codet5-compute-match",
            "seed=42",
        ]
        status, wall_seconds = stream_process(command, arm / "train.log", env)
        training_seconds = elapsed_training_seconds(arm / "train.log")
        report = {
            "candidate": candidate.name,
            "peak_lr": peak,
            "batch": batch,
            "encoder_microbatch": microbatch,
            "steps": steps,
            "examples": batch * steps,
            "exit_status": status,
            "target_wall_seconds": WALL_BUDGET,
            "wall_seconds": wall_seconds,
            "training_seconds": training_seconds,
        }
        atomic_json(report_path, report)
        if status:
            raise RuntimeError(f"LR training failed for {candidate.name}:{peak}: {status}")
    report = json.loads(report_path.read_text())
    if not metrics_path.is_file():
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        command = [
            PYTHON,
            "-u",
            "evaluate_checkpoint.py",
            "--config-name",
            candidate.eval_config,
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(results),
            "--step",
            str(endpoint),
            f"arch.support_codet5_model_path={candidate.model_path}",
            f"arch.support_codet5_max_length={candidate.max_prompt_tokens}",
            "arch.support_codet5_prompt_format=legacy",
            "arch.support_codet5_truncation_side=left",
            "arch.support_codet5_sort_by_length=true",
            f"arch.support_codet5_attention_backend={candidate.attention_backend}",
            *encoder_selection_overrides(candidate),
            f"arch.support_codet5_encoder_microbatch_size={microbatch}",
            f"global_batch_size={min(128, batch)}",
            f"data_paths=[{LR_TUNE}]",
            f"data_paths_test=[{LR_TUNE}]",
            "eval_seed=20260816",
        ]
        status, _ = stream_process(command, arm / "eval.log", env)
        if status:
            raise RuntimeError(f"LR evaluation failed for {candidate.name}:{peak}: {status}")
        cleanup_checkpoint(checkpoint)
    metrics = json.loads(metrics_path.read_text())["metrics"]
    return {
        **report,
        "pass_at_1": metrics["ARC/forge_probe/pass@1"],
        "pass_at_2": metrics["ARC/forge_probe/pass@2"],
        "pass_at_5": metrics["ARC/forge_probe/pass@5"],
        "pass_at_10": metrics["ARC/forge_probe/pass@10"],
        "pass_at_32": metrics["ARC/forge_probe/pass@32"],
        "cell_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "metrics_path": str(metrics_path),
        "checkpoint_removed_after_evaluation": True,
    }


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    for marker in ("FAILED", "COMPLETE"):
        path = RUN / marker
        if path.is_file():
            path.unlink()
    (RUN / "STARTED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    split = json.loads((PROBE_SPLIT / "split_manifest.json").read_text())
    if split["task_overlap"] != 0 or split["lr_tune"]["count"] != 32:
        raise RuntimeError("invalid task-disjoint LR split")
    validate_materialized_contract(LR_TUNE, expected_tasks=32)
    pilots = wait_for_pilots()
    env = environment()
    rows: list[dict[str, object]] = []
    selected: dict[str, dict[str, object]] = {}
    registered = {candidate.name: candidate for candidate in candidates()}
    if set(registered) != set(LR_PRIORITY):
        raise RuntimeError("LR priority does not cover the candidate registry")
    for candidate in (registered[name] for name in LR_PRIORITY):
        family = [run_arm(candidate, peak, pilots, env) for peak in PEAKS]
        rows.extend(family)
        best = max(family, key=rank)
        selected[candidate.name] = {
            "peak_lr": best["peak_lr"],
            "rank": list(rank(best)),
            "metrics_path": best["metrics_path"],
        }
        atomic_json(RUN / "progress.json", {"selected": selected})
    payload = {
        "format_version": 2,
        "status": "complete",
        "task_disjoint_probe": True,
        "query_labels_used_for_training": False,
        "lr_selection_task_count": 32,
        "lr_selection_dataset": "forge_probe_compute_match_split_20260816/lr_tune32",
        "final_holdout_task_overlap": 0,
        "target_process_wall_seconds_per_lr": WALL_BUDGET,
        "selection_rank": ["pass@2", "pass@10", "pass@1", "cell_accuracy", "negative_lm_loss"],
        "eligible_candidates": [candidate.name for candidate in candidates()],
        "rows": rows,
        "selected": selected,
        "scratch_checkpoints_removed": True,
    }
    atomic_json(RUN / "summary.json", payload)
    (RUN / "COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "FAILED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise
