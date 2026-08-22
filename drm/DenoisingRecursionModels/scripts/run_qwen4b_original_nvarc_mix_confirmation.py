#!/usr/bin/env python3
"""Replicate the top three original/rebuilt NVARC screen ratios."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from scripts import run_qwen4b_original_nvarc_mix_sweep as screen


BASE = screen.BASE
ROOT = screen.ROOT
PYTHON = screen.PYTHON
SCREEN_RUN = screen.RUN
RUN = Path(
    os.environ.get(
        "DRM_CONFIRM_RUN_ROOT",
        str(BASE / "runs/drm_w1280_longt5_qwen4b_original_mix_confirmation_20260817"),
    )
)
CONFIRM_STEPS = int(os.environ.get("DRM_MIX_CONFIRM_STEPS", "900"))
SEEDS = (43, 44)
ORIGINAL = Path(
    os.environ.get(
        "DRM_CONFIRM_ORIGINAL_DATA",
        str(screen.BASE / "data/nvarc_original_qwen4b_parent_clean_full_20260817"),
    )
)


def full_original_data_gate() -> dict[str, Any]:
    manifest = json.loads((ORIGINAL / "mixture_manifest.json").read_text())
    source = manifest.get("source") or {}
    lineage = manifest.get("lineage_filter") or {}
    selection = manifest.get("selection") or {}
    if manifest.get("status") != "complete" or manifest.get("version") != "drm-qwen4b-original-nvarc-v1-parent-clean":
        raise RuntimeError("full original-NVARC manifest is incomplete")
    if int(source.get("expected_total_rows", -1)) != 3_255_481 or int(lineage.get("rows_before", -1)) != 3_255_481:
        raise RuntimeError("confirmation original-NVARC pool did not audit all Qwen4B rows")
    if selection.get("algorithm") != "all_eligible" or selection.get("max_families") is not None:
        raise RuntimeError("confirmation requires all eligible original-NVARC families")
    if int(lineage.get("eligible_rows", -1)) != 2_816_728 or int(manifest.get("total_families", -1)) != 2_816_728:
        raise RuntimeError("confirmation full original-NVARC family count mismatch")
    if int(lineage.get("rows_parent_excluded", -1)) != 438_753:
        raise RuntimeError("confirmation parent-lineage exclusion count mismatch")
    if source.get("historical_color_permutation_bug_preserved") is not True:
        raise RuntimeError("confirmation original-NVARC pool changed historical rows")
    return manifest


def train(name: str, original_weight: float, rebuilt_weight: float, seed: int, env: dict[str, str]) -> dict[str, Any]:
    label = f"seed{seed}"
    arm = RUN / "arms" / name / label
    checkpoints = arm / "checkpoints"
    endpoint = screen.SOURCE_STEP + CONFIRM_STEPS
    checkpoint = checkpoints / f"step_{endpoint}"
    report_path = arm / "train_report.json"
    paths: list[Path] = []
    weights: list[float] = []
    if rebuilt_weight:
        paths.append(screen.REBUILT)
        weights.append(rebuilt_weight)
    if original_weight:
        paths.append(ORIGINAL)
        weights.append(original_weight)
    paths.extend((screen.MEGA, screen.ARCGEN, screen.FORGE))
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
            f"data_seed_offset={10_000 + seed}",
            "epochs=10",
            f"global_batch_size={screen.GLOBAL_BATCH}",
            f"max_steps={endpoint}",
            f"stop_after_steps={endpoint}",
            f"load_checkpoint={screen.SOURCE}",
            "resume_checkpoint_state=true",
            "resume_optimizer_allow_appended_params=false",
            "save_optimizer_state=true",
            f"checkpoint_path={checkpoints}",
            "checkpoint_interval_steps=null",
            "checkpoint_keep=1",
            f"arch.support_codet5_model_path={screen.MODEL}",
            "arch.support_codet5_max_length=3400",
            "arch.support_codet5_prompt_format=legacy",
            "arch.support_codet5_truncation_side=left",
            "arch.support_codet5_sort_by_length=true",
            "arch.support_codet5_attention_backend=eager",
            "arch.support_codet5_encoder_layer_limit=0",
            "arch.support_codet5_encoder_layer_indices=[]",
            f"arch.support_codet5_encoder_microbatch_size={screen.ENCODER_MICROBATCH}",
            f"lr={screen.PEAK_LR}",
            f"lr_min_ratio={screen.LR_MIN_RATIO}",
            f"lr_warmup_steps={screen.WARMUP_STEPS}",
            f"lr_schedule_offset_step={screen.SOURCE_STEP}",
            f"lr_warmup_start_ratio={screen.LR_MIN_RATIO}",
            "weight_decay=0.1",
            "support_aux_loss=none",
            "support_aux_weight=0.0",
            f"run_name=qwen4b-original-mix-confirm-{name}-{label}",
            "project_name=arc2026-drm-qwen4b-original-mix",
            f"seed={seed}",
        ]
        status, wall = screen.stream(command, arm / "train.log", env)
        screen.atomic_json(
            report_path,
            {
                "arm": name,
                "seed": seed,
                "status": status,
                "source_step": screen.SOURCE_STEP,
                "steps": CONFIRM_STEPS,
                "global_batch": screen.GLOBAL_BATCH,
                "examples": CONFIRM_STEPS * screen.GLOBAL_BATCH,
                "wall_seconds": wall,
                "original_weight": original_weight,
                "rebuilt_weight": rebuilt_weight,
                "optimizer_state_resumed": True,
                "inherited_weights_reinitialized": False,
            },
        )
        if status:
            raise RuntimeError(f"confirmation training failed for {name}:{label}")
    report = json.loads(report_path.read_text())
    report.update(
        {
            "data_paths": [str(path) for path in paths],
            "data_sampling_weights": weights,
            "data_sampling_weight_unit": "example",
            "uses_full_original_qwen4b_corpus": bool(original_weight),
            "full_original_qwen4b_data": str(ORIGINAL) if original_weight else None,
        }
    )
    screen.atomic_json(report_path, report)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    scores = screen.evaluate(checkpoint, arm / "results", seed=20260817 + seed, env=env)
    row = {**report, **scores, "checkpoint": str(checkpoint)}
    screen.atomic_json(arm / "result.json", row)
    return row


def aggregate(rows: list[dict[str, Any]], names: list[str]) -> list[dict[str, Any]]:
    output = []
    keys = ("pass_at_1", "pass_at_2", "pass_at_5", "pass_at_10", "pass_at_32", "cell_accuracy", "lm_loss")
    for name in names:
        selected = [row for row in rows if row["arm"] == name]
        output.append(
            {
                "arm": name,
                "replications": len(selected),
                "original_weight": selected[0]["original_weight"],
                "rebuilt_weight": selected[0]["rebuilt_weight"],
                **{key: sum(float(row[key]) for row in selected) / len(selected) for key in keys},
                "mean_wall_seconds": sum(float(row["wall_seconds"]) for row in selected) / len(selected),
                "checkpoints": [row["checkpoint"] for row in selected],
            }
        )
    return output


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
    summary = json.loads((SCREEN_RUN / "summary.json").read_text())
    if summary.get("status") != "screen_complete":
        raise RuntimeError("mixture screen is incomplete")
    screen_rows = sorted(summary["rows"], key=screen.rank, reverse=True)
    finalists = [str(row["arm"]) for row in screen_rows[:3]]
    screen.source_gate()
    # The fast screen uses a 262k-family audited sample. Confirmation must use
    # the entire parent-clean corpus derived from all 3,255,481 source rows.
    original_manifest = full_original_data_gate()
    screen.data_gate()
    protocol = {
        "format_version": 1,
        "status": "running",
        "selected_from": str(SCREEN_RUN / "summary.json"),
        "screen_ranked_arms": [row["arm"] for row in screen_rows],
        "finalists": finalists,
        "seeds": list(SEEDS),
        "steps_per_replication": CONFIRM_STEPS,
        "examples_per_replication": CONFIRM_STEPS * screen.GLOBAL_BATCH,
        "compute_matched": True,
        "optimizer_state_resumed": True,
        "inherited_weights_reinitialized": False,
        "evaluation": str(screen.EVAL_DATA),
        "evaluation_task_count": 27,
        "evaluation_note": "parent-clean holdout27; same task set with independent AIRV seeds",
        "screen_original_data": str(screen.ORIGINAL),
        "confirmation_original_data": str(ORIGINAL),
        "confirmation_original_source_rows": original_manifest["lineage_filter"]["rows_before"],
        "confirmation_original_eligible_families": original_manifest["total_families"],
        "confirmation_original_selection": "all_eligible",
    }
    screen.atomic_json(RUN / "protocol.json", protocol)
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
    rows = []
    for name in finalists:
        weights = screen.ARMS[name]
        for seed in SEEDS:
            rows.append(train(name, *weights, seed, env))
    aggregates = aggregate(rows, finalists)
    winner = max(aggregates, key=screen.rank)
    payload = {
        "format_version": 1,
        "status": "complete",
        "rows": rows,
        "aggregate": aggregates,
        "winner": winner,
        "selection_rank": ["mean_pass@2", "mean_pass@10", "mean_pass@1", "mean_cell_accuracy", "negative_mean_lm_loss"],
        "long_pretraining_authorized": True,
        "architecture": "longt5_layerdo_full_edit",
        "edit_prior": True,
        "base_model_controls_eligible": False,
        "inherited_weights_reinitialized": False,
        "confirmation_original_data": str(ORIGINAL),
        "confirmation_original_source_rows": original_manifest["lineage_filter"]["rows_before"],
        "confirmation_original_eligible_families": original_manifest["total_families"],
        "confirmation_original_selection": "all_eligible",
    }
    screen.atomic_json(RUN / "summary.json", payload)
    (RUN / "COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "FAILED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise
