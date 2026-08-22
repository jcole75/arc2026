#!/usr/bin/env python3
"""Run an equal-compute screen over original/rebuilt NVARC mixture ratios."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch


BASE = Path(os.environ.get("DRM_BASE", "/lambda/nfs/east-3/arc2026-drm"))
ROOT = Path(os.environ.get("DRM_ROOT", str(BASE / "repo_codet5_policy_supplemental_20260817")))
PYTHON = os.environ.get("DRM_PYTHON", str(BASE / "venv/bin/python"))
RUN = Path(
    os.environ.get(
        "DRM_RUN_ROOT",
        str(BASE / "runs/drm_w1280_longt5_qwen4b_original_mix_screen_20260817"),
    )
)
SOURCE = Path(
    os.environ.get(
        "DRM_SOURCE_CHECKPOINT",
        str(
            BASE
            / "runs/drm_w1280_codet5_compute_matched_finals_20260816"
            / "finals/longt5_layerdo_full_edit/seed42/checkpoints/step_1600319"
        ),
    )
)
ORIGINAL = Path(
    os.environ.get(
        "DRM_ORIGINAL_DATA",
        str(BASE / "data/nvarc_original_qwen4b_parent_clean_sample262k_seed20260817"),
    )
)
REBUILT = BASE / "data/drm_pool_nvarc_v2_all_seed42"
MEGA = BASE / "data/drm_pool_arc_mega_8m_seed1039"
ARCGEN = BASE / "data/drm_pool_arc_gen_v2_all_seed2036"
FORGE = BASE / "data/drm_pool_concept_forge_train_safe_seed20260815"
EVAL_DATA = BASE / "data/arc2_holdout27_encoder_parent_clean_aug32_20260817"
MODEL = BASE / "models/longt5_large_layerdo_gcs_20260816"
SOURCE_STEP = 1_600_319
SCREEN_STEPS = int(os.environ.get("DRM_MIX_SCREEN_STEPS", "300"))
GLOBAL_BATCH = 112
ENCODER_MICROBATCH = 16
PEAK_LR = 6.565214104050734e-5
LR_MIN_RATIO = 0.09139077423686766
WARMUP_STEPS = 1_143

# The non-NVARC lanes stay at their established broad-pretraining shares.  The
# 72% NVARC lane is redistributed. qwen70_20 preserves the Qwen run's 70:20
# original:rebuilt ratio (77.78% original within the NVARC portion).
ARMS: dict[str, tuple[float, float]] = {
    "v2_only": (0.000, 0.720),
    "original25": (0.180, 0.540),
    "equal": (0.360, 0.360),
    "qwen70_20": (0.560, 0.160),
    "original_only": (0.720, 0.000),
}


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def stream(command: list[str], log_path: Path, env: dict[str, str]) -> tuple[int, float]:
    started = time.monotonic()
    log_path.parent.mkdir(parents=True, exist_ok=True)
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


def source_gate() -> None:
    payload = torch.load(SOURCE, map_location="cpu", weights_only=False)
    if int(payload.get("step", -1)) != SOURCE_STEP:
        raise RuntimeError("canonical source checkpoint step mismatch")
    optimizer = payload.get("optimizer_state_dicts")
    if not optimizer or not optimizer[0].get("state"):
        raise RuntimeError("canonical source checkpoint has no optimizer state")
    del payload


def data_gate() -> dict[str, Any]:
    manifest_path = ORIGINAL / "mixture_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    required = {
        "status": "complete",
        "version": "drm-qwen4b-original-nvarc-v1-parent-clean",
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise RuntimeError(f"original NVARC gate failed: {key}={manifest.get(key)!r}")
    source = manifest.get("source") or {}
    lineage = manifest.get("lineage_filter") or {}
    if int(source.get("expected_total_rows", -1)) != 3_255_481:
        raise RuntimeError("original NVARC pool does not name the full Qwen4B source")
    if int(lineage.get("rows_before", -1)) != 3_255_481:
        raise RuntimeError("original NVARC builder did not audit every Qwen4B source row")
    if int(lineage.get("rows_parent_excluded", 0)) <= 0:
        raise RuntimeError("original NVARC pool did not exclude holdout parent lineages")
    if source.get("historical_color_permutation_bug_preserved") is not True:
        raise RuntimeError("original NVARC pool silently changed historical augmentation")
    for path in (ORIGINAL, REBUILT, MEGA, ARCGEN, FORGE, EVAL_DATA, MODEL):
        if not path.exists():
            raise FileNotFoundError(path)
    return manifest


def metric(metrics: dict[str, Any], suffix: str) -> float:
    matches = [float(value) for key, value in metrics.items() if key.startswith("ARC/") and key.endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(f"expected one ARC metric ending {suffix!r}, found {len(matches)}")
    return matches[0]


def evaluate(checkpoint: Path, output: Path, *, seed: int, env: dict[str, str]) -> dict[str, float]:
    endpoint = int(checkpoint.name.removeprefix("step_"))
    metrics_path = output / f"step_{endpoint}" / "metrics.json"
    if not metrics_path.is_file():
        command = [
            PYTHON,
            "-u",
            "evaluate_checkpoint.py",
            "--config-name",
            "cfg_eval_support_w1280_edit_codet5_large_forge_probe",
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(output),
            "--step",
            str(endpoint),
            f"arch.support_codet5_model_path={MODEL}",
            "arch.support_codet5_max_length=3400",
            "arch.support_codet5_prompt_format=legacy",
            "arch.support_codet5_truncation_side=left",
            "arch.support_codet5_sort_by_length=true",
            "arch.support_codet5_attention_backend=eager",
            "arch.support_codet5_encoder_layer_limit=0",
            "arch.support_codet5_encoder_layer_indices=[]",
            f"arch.support_codet5_encoder_microbatch_size={ENCODER_MICROBATCH}",
            "global_batch_size=128",
            f"data_paths=[{EVAL_DATA}]",
            f"data_paths_test=[{EVAL_DATA}]",
            f"eval_seed={seed}",
        ]
        status, _ = stream(command, output.parent / "eval.log", env)
        if status:
            raise RuntimeError(f"evaluation failed for {checkpoint}")
    metrics = json.loads(metrics_path.read_text())["metrics"]
    return {
        "pass_at_1": metric(metrics, "/pass@1"),
        "pass_at_2": metric(metrics, "/pass@2"),
        "pass_at_5": metric(metrics, "/pass@5"),
        "pass_at_10": metric(metrics, "/pass@10"),
        "pass_at_32": metric(metrics, "/pass@32"),
        "cell_accuracy": float(metrics["all"]["accuracy"]),
        "lm_loss": float(metrics["all"]["lm_loss"]),
    }


def train_arm(name: str, original_weight: float, rebuilt_weight: float, env: dict[str, str]) -> dict[str, Any]:
    arm = RUN / "arms" / name
    checkpoints = arm / "checkpoints"
    checkpoint = checkpoints / f"step_{SOURCE_STEP + SCREEN_STEPS}"
    report_path = arm / "train_report.json"
    paths: list[Path] = []
    weights: list[float] = []
    if rebuilt_weight:
        paths.append(REBUILT)
        weights.append(rebuilt_weight)
    if original_weight:
        paths.append(ORIGINAL)
        weights.append(original_weight)
    paths.extend((MEGA, ARCGEN, FORGE))
    weights.extend((0.135, 0.045, 0.100))
    if not checkpoint.is_file():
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
            "cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_forge_continuation",
            f"data_paths=[{','.join(map(str, paths))}]",
            f"data_sampling_weights=[{','.join(f'{weight:.9g}' for weight in weights)}]",
            "data_sampling_weight_unit=example",
            "data_seed_offset=319",
            "epochs=10",
            f"global_batch_size={GLOBAL_BATCH}",
            f"max_steps={SOURCE_STEP + SCREEN_STEPS}",
            f"stop_after_steps={SOURCE_STEP + SCREEN_STEPS}",
            f"load_checkpoint={SOURCE}",
            "resume_checkpoint_state=true",
            "resume_optimizer_allow_appended_params=false",
            "save_optimizer_state=true",
            f"checkpoint_path={checkpoints}",
            "checkpoint_interval_steps=null",
            "checkpoint_keep=1",
            f"arch.support_codet5_model_path={MODEL}",
            "arch.support_codet5_max_length=3400",
            "arch.support_codet5_prompt_format=legacy",
            "arch.support_codet5_truncation_side=left",
            "arch.support_codet5_sort_by_length=true",
            "arch.support_codet5_attention_backend=eager",
            "arch.support_codet5_encoder_layer_limit=0",
            "arch.support_codet5_encoder_layer_indices=[]",
            f"arch.support_codet5_encoder_microbatch_size={ENCODER_MICROBATCH}",
            f"lr={PEAK_LR}",
            f"lr_min_ratio={LR_MIN_RATIO}",
            f"lr_warmup_steps={WARMUP_STEPS}",
            f"lr_schedule_offset_step={SOURCE_STEP}",
            f"lr_warmup_start_ratio={LR_MIN_RATIO}",
            "weight_decay=0.1",
            "support_aux_loss=none",
            "support_aux_weight=0.0",
            f"run_name=qwen4b-original-mix-screen-{name}",
            "project_name=arc2026-drm-qwen4b-original-mix",
            "seed=42",
        ]
        status, wall = stream(command, arm / "train.log", env)
        atomic_json(
            report_path,
            {
                "arm": name,
                "status": status,
                "source_step": SOURCE_STEP,
                "steps": SCREEN_STEPS,
                "global_batch": GLOBAL_BATCH,
                "examples": SCREEN_STEPS * GLOBAL_BATCH,
                "wall_seconds": wall,
                "original_weight": original_weight,
                "rebuilt_weight": rebuilt_weight,
                "data_paths": [str(path) for path in paths],
                "data_sampling_weights": weights,
                "optimizer_state_resumed": True,
                "inherited_weights_reinitialized": False,
            },
        )
        if status:
            raise RuntimeError(f"training failed for {name}")
    report = json.loads(report_path.read_text())
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    scores = evaluate(checkpoint, arm / "results", seed=20260817, env=env)
    row = {**report, **scores, "checkpoint": str(checkpoint)}
    atomic_json(arm / "result.json", row)
    return row


def rank(row: dict[str, Any]) -> tuple[float, ...]:
    return (
        float(row["pass_at_2"]),
        float(row["pass_at_10"]),
        float(row["pass_at_1"]),
        float(row["cell_accuracy"]),
        -float(row["lm_loss"]),
    )


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    for marker in ("COMPLETE", "FAILED"):
        path = RUN / marker
        if path.is_file():
            path.unlink()
    (RUN / "STARTED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    source_gate()
    original_manifest = data_gate()
    protocol = {
        "format_version": 1,
        "status": "running",
        "objective": "equal-compute screen of original-Qwen4B versus rebuilt-NVARC proportions",
        "source_checkpoint": str(SOURCE),
        "source_step": SOURCE_STEP,
        "architecture": "longt5_layerdo_full_edit",
        "edit_prior": True,
        "optimizer_state_resumed": True,
        "inherited_weights_reinitialized": False,
        "screen_steps": SCREEN_STEPS,
        "global_batch": GLOBAL_BATCH,
        "examples_per_arm": SCREEN_STEPS * GLOBAL_BATCH,
        "evaluation": str(EVAL_DATA),
        "evaluation_tasks": 27,
        "evaluation_airv_attempts": 32,
        "arms": {name: {"original": values[0], "rebuilt": values[1]} for name, values in ARMS.items()},
        "fixed_weights": {"arc_mega": 0.135, "arc_gen_v2": 0.045, "concept_forge": 0.100},
        "qwen_ratio_note": "qwen70_20 preserves 70:20 original:rebuilt inside a 72% NVARC lane",
        "original_source_manifest": str(ORIGINAL / "mixture_manifest.json"),
        "original_source_rows_audited": original_manifest["lineage_filter"]["rows_before"],
        "original_training_data": str(ORIGINAL),
        "original_training_families": original_manifest["total_families"],
        "original_training_examples": original_manifest["total_examples"],
        "original_training_selection": original_manifest["selection"],
        "original_training_note": "screen uses an audited sample; full all-eligible corpus is required for confirmation",
    }
    atomic_json(RUN / "protocol.json", protocol)
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": str(ROOT),
            "PYTHONUNBUFFERED": "1",
            "DISABLE_COMPILE": "1",
            "USE_TF": "0",
            "TRANSFORMERS_NO_TF": "1",
            "WANDB_MODE": "disabled",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": str(BASE / "cache/huggingface"),
        }
    )
    baseline = evaluate(SOURCE, RUN / "baseline/results", seed=20260817, env=env)
    atomic_json(RUN / "baseline/result.json", {"arm": "source_checkpoint", **baseline})
    rows = [train_arm(name, *weights, env) for name, weights in ARMS.items()]
    winner = max(rows, key=rank)
    payload = {
        "format_version": 1,
        "status": "screen_complete",
        "baseline": baseline,
        "rows": rows,
        "screen_winner": winner["arm"],
        "selection_rank": ["pass@2", "pass@10", "pass@1", "cell_accuracy", "negative_lm_loss"],
        "long_pretraining_authorized": False,
        "next_step": "replicate the top two ratios at a longer compute budget before selecting pretraining mix",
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
