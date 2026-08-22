#!/usr/bin/env python3
"""Resume the winning DRM architecture with the confirmed Qwen4B-source mix."""

from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from scripts import run_qwen4b_original_nvarc_mix_sweep as screen
from scripts.run_codet5_compute_winner_pretraining import (
    atomic_json,
    latest_checkpoint,
    sha256,
    valid_optimizer_checkpoint,
)


BASE = screen.BASE
ROOT = screen.ROOT
PYTHON = screen.PYTHON
CONFIRM = BASE / "runs/drm_w1280_longt5_qwen4b_original_mix_confirmation_20260817"
FULL_ORIGINAL = BASE / "data/nvarc_original_qwen4b_parent_clean_full_20260817"
RUN = BASE / "runs/drm_w1280_longt5_layerdo_full_edit_corrected_qwen4b_mix_pretrain_20260818"
CHECKPOINTS = BASE / "checkpoints/drm_w1280_longt5_layerdo_full_edit_corrected_qwen4b_mix_pretrain_20260818"
BASE_STEP = 1_600_000
SECOND_PASS_EXAMPLES = 1_600_000 * 128
WARMUP_EXAMPLES = 1_000 * 128
TARGET_STEP = BASE_STEP + math.ceil(SECOND_PASS_EXAMPLES / screen.GLOBAL_BATCH)


def resolve_winner_mix(summary: dict[str, Any]) -> tuple[str, float, float]:
    if summary.get("status") != "complete" or summary.get("long_pretraining_authorized") is not True:
        raise RuntimeError("mixture confirmation did not authorize long pretraining")
    if summary.get("architecture") != "longt5_layerdo_full_edit":
        raise RuntimeError("confirmation selected an unexpected architecture")
    if summary.get("base_model_controls_eligible") is not False:
        raise RuntimeError("base-model controls cannot select the pretraining model")
    if summary.get("inherited_weights_reinitialized") is not False:
        raise RuntimeError("confirmation reinitialized inherited weights")
    winner = summary.get("winner")
    if not isinstance(winner, dict):
        raise RuntimeError("confirmation has no winner")
    name = str(winner.get("arm"))
    if name not in screen.ARMS:
        raise RuntimeError(f"unknown mixture winner: {name}")
    original = float(winner["original_weight"])
    rebuilt = float(winner["rebuilt_weight"])
    expected = screen.ARMS[name]
    if not math.isclose(original, expected[0]) or not math.isclose(rebuilt, expected[1]):
        raise RuntimeError("winner weights do not match the preregistered arm")
    if not math.isclose(original + rebuilt, 0.72, abs_tol=1e-12):
        raise RuntimeError("winning NVARC weights do not preserve the 72% lane")
    return name, original, rebuilt


def full_data_gate() -> dict[str, Any]:
    manifest = json.loads((FULL_ORIGINAL / "mixture_manifest.json").read_text())
    source = manifest.get("source") or {}
    lineage = manifest.get("lineage_filter") or {}
    selection = manifest.get("selection") or {}
    if manifest.get("status") != "complete" or manifest.get("version") != "drm-qwen4b-original-nvarc-v1-parent-clean":
        raise RuntimeError("full original-NVARC manifest is incomplete")
    if int(source.get("expected_total_rows", -1)) != 3_255_481 or int(lineage.get("rows_before", -1)) != 3_255_481:
        raise RuntimeError("full original-NVARC pool does not audit the actual Qwen4B source")
    if selection.get("max_families") is not None or selection.get("algorithm") != "all_eligible":
        raise RuntimeError("long pretraining requires the full eligible original-NVARC pool")
    if int(lineage.get("eligible_rows", -1)) != int(manifest.get("total_families", -2)):
        raise RuntimeError("full original-NVARC family count is inconsistent")
    if int(lineage.get("rows_parent_excluded", 0)) <= 0:
        raise RuntimeError("full original-NVARC pool is not parent-clean")
    if source.get("historical_color_permutation_bug_preserved") is not True:
        raise RuntimeError("full original-NVARC pool changed the historical rows")
    return manifest


def render_report(summary: dict[str, Any], full_manifest: dict[str, Any], winner_name: str) -> None:
    screen_summary = json.loads((screen.RUN / "summary.json").read_text())
    baseline = screen_summary["baseline"]
    winner = next(row for row in summary["aggregate"] if row["arm"] == winner_name)
    cell_delta = float(winner["cell_accuracy"]) - float(baseline["cell_accuracy"])
    loss_delta = float(winner["lm_loss"]) - float(baseline["lm_loss"])
    rows = [
        "# Corrected original-NVARC mixture experiment",
        "",
        "The earlier 9,589-row calculation was invalid because it used an archived 12k diagnostic sample rather than the Qwen4B training corpus.",
        "",
        "## Corrected source",
        "",
        f"- Qwen4B original rows audited: {full_manifest['lineage_filter']['rows_before']:,}",
        f"- parent-lineage rows excluded: {full_manifest['lineage_filter']['rows_parent_excluded']:,}",
        f"- eligible DRM families: {full_manifest['total_families']:,}",
        f"- DRM examples: {full_manifest['total_examples']:,}",
        "- six source splits: nvarc_full, nvarc_training, arc2_training, rearc, mini, concept",
        "- historical color-permutation behavior preserved",
        "- the fast five-arm screen used an audited 262,144-family stratified sample of this source",
        "- every original-bearing two-seed confirmation arm used the complete 2,816,728-family parent-clean corpus (`all_eligible`), not the screen sample",
        "",
        "## Protocol",
        "",
        "All arms inherit the canonical LongT5-layerdrop-full + W1280 DRM + edit-prior checkpoint at step 1,600,319, including optimizer state. No inherited weights are reinitialized. The 72% NVARC lane is redistributed while ARC-Mega=13.5%, ARCGen-v2=4.5%, and Concept Forge=10% remain fixed. Original-bearing confirmation arms use the full corrected corpus. Evaluation is the 27-task parent-clean AIRV-32 endpoint.",
        "",
        "## Screen",
        "",
        "Untouched canonical source checkpoint on the same 27-task parent-clean AIRV-32 endpoint:",
        "",
        "| Checkpoint | p@1 | p@2 | p@10 | Cell accuracy | LM loss |",
        "|---|---:|---:|---:|---:|---:|",
        f"| source step 1,600,319 | {baseline['pass_at_1']:.4f} | {baseline['pass_at_2']:.4f} | {baseline['pass_at_10']:.4f} | {baseline['cell_accuracy']:.6f} | {baseline['lm_loss']:.6f} |",
        "",
        "| Arm | Original | Rebuilt | p@1 | p@2 | p@10 | Cell accuracy | LM loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in screen_summary["rows"]:
        rows.append(
            f"| {row['arm']} | {row['original_weight']:.3f} | {row['rebuilt_weight']:.3f} | {row['pass_at_1']:.4f} | {row['pass_at_2']:.4f} | {row['pass_at_10']:.4f} | {row['cell_accuracy']:.6f} | {row['lm_loss']:.6f} |"
        )
    rows.extend(
        [
            "",
            "## Two-seed confirmation",
            "",
            "| Arm | Original | Rebuilt | Seeds | Mean p@1 | Mean p@2 | Mean p@10 | Mean cell accuracy | Mean LM loss | Mean wall seconds |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["aggregate"]:
        rows.append(
            f"| {row['arm']} | {row['original_weight']:.3f} | {row['rebuilt_weight']:.3f} | {row['replications']} | {row['pass_at_1']:.4f} | {row['pass_at_2']:.4f} | {row['pass_at_10']:.4f} | {row['cell_accuracy']:.6f} | {row['lm_loss']:.6f} | {row['mean_wall_seconds']:.1f} |"
        )
    rows.extend(
        [
            "",
            f"Selected compute-matched winner: `{winner_name}`.",
            "",
            "Ranking order was mean pass@2, pass@10, pass@1, cell accuracy, then negative LM loss. Base-model controls were ineligible because they had already trained on ARC-1.",
            "",
            "## Absolute-result caveat",
            "",
            f"The selected arm is only the best relative mixture continuation. Against the untouched source checkpoint, its two-seed mean cell-accuracy delta is {cell_delta:+.6f} and its LM-loss delta is {loss_delta:+.6f} (lower loss is better). Exact pass metrics are zero for the source and all tested continuations.",
            "",
            "All 300-step screen arms and all 900-step confirmation arms were below the source checkpoint on both dense metrics. Therefore this experiment supports a mixture choice for the requested continuation, but it does not show that short continued training improves clean27. AIRV sampling seeds differ across evaluations, so the dense deltas should not be interpreted as a paired deterministic estimate.",
            "",
        ]
    )
    (RUN / "research_report.md").write_text("\n".join(rows), encoding="utf-8")


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    confirmation = json.loads((CONFIRM / "summary.json").read_text())
    winner_name, original_weight, rebuilt_weight = resolve_winner_mix(confirmation)
    full_manifest = full_data_gate()
    valid, checkpoint_step = valid_optimizer_checkpoint(screen.SOURCE)
    if not valid or checkpoint_step != screen.SOURCE_STEP:
        raise RuntimeError("canonical source optimizer checkpoint is invalid")
    paths: list[Path] = []
    weights: list[float] = []
    if rebuilt_weight:
        paths.append(screen.REBUILT)
        weights.append(rebuilt_weight)
    if original_weight:
        paths.append(FULL_ORIGINAL)
        weights.append(original_weight)
    paths.extend((screen.MEGA, screen.ARCGEN, screen.FORGE))
    weights.extend((0.135, 0.045, 0.100))
    if not math.isclose(sum(weights), 1.0, abs_tol=1e-12):
        raise RuntimeError("corrected pretraining weights do not sum to one")
    protocol = {
        "format_version": 1,
        "status": "running",
        "selected_by": str(CONFIRM / "summary.json"),
        "mixture_winner": winner_name,
        "source_checkpoint": str(screen.SOURCE),
        "source_checkpoint_sha256": sha256(screen.SOURCE),
        "source_step": screen.SOURCE_STEP,
        "target_step": TARGET_STEP,
        "architecture": "longt5_layerdo_full_edit",
        "edit_prior": True,
        "global_batch_size": screen.GLOBAL_BATCH,
        "encoder_microbatch_size": screen.ENCODER_MICROBATCH,
        "optimizer_state_resumed": True,
        "inherited_weights_reinitialized": False,
        "base_model_controls_eligible": False,
        "data_paths": [str(path) for path in paths],
        "data_sampling_weights": weights,
        "data_sampling_weight_unit": "example",
        "full_original_source_rows": full_manifest["lineage_filter"]["rows_before"],
        "full_original_eligible_families": full_manifest["total_families"],
        "total_second_pass_example_budget": SECOND_PASS_EXAMPLES,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    atomic_json(RUN / "protocol.json", protocol)
    atomic_json(
        RUN / "data_mix_decision.json",
        {
            "status": "complete",
            "corrects_invalid_9589_row_inventory_decision": True,
            "selected_arm": winner_name,
            "data_paths": [str(path) for path in paths],
            "data_sampling_weights": weights,
            "data_sampling_weight_unit": "example",
            "evidence": str(CONFIRM / "summary.json"),
        },
    )
    render_report(confirmation, full_manifest, winner_name)
    env = dict(os.environ)
    dashboard_logger = RUN / "logger_overlay"
    dashboard_logging = (dashboard_logger / "wandb.py").is_file()
    env.update(
        {
            "PYTHONPATH": (
                f"{dashboard_logger}:{ROOT}"
                if dashboard_logging
                else str(ROOT)
            ),
            "PYTHONUNBUFFERED": "1",
            "DISABLE_COMPILE": "1",
            "USE_TF": "0",
            "TRANSFORMERS_NO_TF": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": str(BASE / "cache/huggingface"),
            "WANDB_MODE": (
                "disabled"
                if dashboard_logging
                else ("online" if env.get("WANDB_API_KEY") else "disabled")
            ),
            "WANDB_PROJECT": "arc2026-drm-corrected-qwen4b-mix-pretrain",
            "WANDB_RUN_ID": RUN.name,
            "WANDB_RESUME": "allow",
            "WANDB_DIR": str(RUN / "wandb"),
            "DRM_METRICS_JSONL": str(RUN / "training_metrics.jsonl"),
            "DRM_METRICS_STDOUT": "1",
        }
    )
    (RUN / "wandb").mkdir(exist_ok=True)
    (RUN / "STARTED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    path_override = ",".join(str(path) for path in paths)
    weight_override = ",".join(f"{weight:.9g}" for weight in weights)
    warmup_steps = math.ceil(WARMUP_EXAMPLES / screen.GLOBAL_BATCH)
    attempts = 0
    while attempts < 100:
        load, step = latest_checkpoint(screen.SOURCE, CHECKPOINTS, TARGET_STEP)
        if step == TARGET_STEP:
            break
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
            f"data_paths=[{path_override}]",
            f"data_sampling_weights=[{weight_override}]",
            "data_sampling_weight_unit=example",
            f"data_seed_offset={step - BASE_STEP}",
            "epochs=10",
            f"global_batch_size={screen.GLOBAL_BATCH}",
            f"max_steps={TARGET_STEP}",
            f"stop_after_steps={TARGET_STEP}",
            f"load_checkpoint={load}",
            "resume_checkpoint_state=true",
            "resume_optimizer_allow_appended_params=false",
            "save_optimizer_state=true",
            f"checkpoint_path={CHECKPOINTS}",
            "checkpoint_interval_steps=25000",
            "checkpoint_keep=80",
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
            f"lr_warmup_steps={warmup_steps}",
            f"lr_schedule_offset_step={screen.SOURCE_STEP}",
            f"lr_warmup_start_ratio={screen.LR_MIN_RATIO}",
            "weight_decay=0.1",
            "support_aux_loss=none",
            "support_aux_weight=0.0",
            f"run_name={RUN.name}",
            "project_name=arc2026-drm-corrected-qwen4b-mix-pretrain",
            "seed=42",
        ]
        with (RUN / "run.log").open("a", encoding="utf-8") as log:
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
        if status:
            attempts += 1
            time.sleep(60)
    terminal = CHECKPOINTS / f"step_{TARGET_STEP}"
    valid, step = valid_optimizer_checkpoint(terminal)
    if not valid or step != TARGET_STEP:
        raise RuntimeError("corrected long pretraining did not produce a valid terminal checkpoint")
    atomic_json(RUN / "terminal_report.json", {"status": "complete", "step": step, "checkpoint": str(terminal), "sha256": sha256(terminal)})
    (RUN / "COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "FAILED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise
