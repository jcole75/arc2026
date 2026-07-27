#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PYTHON_BIN = ROOT_DIR / ".venv" / "bin" / "python"
SOURCE_MODEL = ROOT_DIR / "work" / "codet5_small_airv_vs_giotto_decode_20260531_125643" / "model_fine_tuned"
CHALLENGES = ROOT_DIR / "data" / "arc-agi-1-5_eval_set_100_hard_challenges.json"
SOLUTIONS = ROOT_DIR / "data" / "arc-agi-1-5_eval_set_100_hard_solutions.json"
RUN_ID = "codet5_small_alternating_10k_20260725"
RUN_ROOT = ROOT_DIR / "work" / RUN_ID
SEED = "515151"
STEPS = "10000"
MILESTONES = [1000, 2000, 5000, 10000]
INFERENCE_ITEMS = "1000"

(RUN_ROOT / "evals").mkdir(parents=True, exist_ok=True)
(ROOT_DIR / "run_logs").mkdir(parents=True, exist_ok=True)
(ROOT_DIR / "test_reports").mkdir(parents=True, exist_ok=True)

def evaluate_checkpoint(label, checkpoint):
    marker = RUN_ROOT / "evals" / f"{label}_seed{SEED}.complete"
    if marker.exists() and marker.stat().st_size > 0:
        print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] Evaluation already complete for {label}")
        return

    report_prefix = f"{RUN_ID}_{label}_seed{SEED}_airv{INFERENCE_ITEMS}"
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] Evaluating {label} at checkpoint: {checkpoint}")

    env = os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "WANDB_MODE": "disabled",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONPATH": str(ROOT_DIR),
        "MODEL_CONFIG_MODULES": "src.modules.config.model_configs.codet5_small_airv_decode_only",
        "ARC_DATA_PATH": str(CHALLENGES),
        "DATA_PATH": str(CHALLENGES),
        "TEST_MODE": "1",
        "ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS": "true",
        "TEST_MODE_SAMPLE_SEED": SEED,
        "TEST_MODE_NUM_TASKS": "100",
        "TOTAL_TIME_MINUTES": "720",
        "BUFFER_TIME_MINUTES": "10",
        "SE": "1",
        "GROUP_SIZE": "100",
        "GLOBAL_TTT_ENABLED": "false",
        "TEST_MODE_TTT_ITEMS": "0",
        "TEST_MODE_INFERENCE_ITEMS": INFERENCE_ITEMS,
        "CODET5_AIRV_DECODE_INFERENCE_ITEMS": INFERENCE_ITEMS,
        "CODET5_SMALL_MODEL_PATH": str(checkpoint),
        "PRESERVE_FINETUNED_MODEL": "true",
        "CODET5_EVAL_BATCH_SIZE": "16",
        "CODET5_PREVIEW_INTERVAL_BATCHES": "0",
        "CODET5_LBR_ENABLED": "0",
        "CODET5_GENERATION_MODE": "standard",
        "CODET5_LEGACY_METADATA_ENABLED": "false",
        "CODET5_GRID_FEATURES_ENABLED": "false",
        "CODET5_DIFFERENCE_MAP_ENABLED": "false",
        "CODET5_NVARC_NOTEBOOK_RERANK_ENABLED": "false",
        "CODET5_SYMBOLIC_FILTERS_ENABLED": "false",
        "SIDECARRANK_AIRV_ENABLED": "false",
    })

    cmd = [
        str(PYTHON_BIN), "-m", "src.main_implicit_grid_search",
        "--max-combinations", "1",
        "--report-prefix", report_prefix,
        "--title", f"CodeT5 Alternating 10k {label} AIRV",
        "--run-title", f"{RUN_ID}_{label}"
    ]
    subprocess.run(cmd, env=env, check=True)

    reports = sorted(
        (ROOT_DIR / "test_reports").glob(f"{report_prefix}*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )
    if not reports:
        raise RuntimeError(f"No report found for {report_prefix}")

    payload = {
        "label": label,
        "report": str(reports[0]),
        "started_at": started_at,
    }
    marker.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Recorded evaluation for {label}: {reports[0]}")

def run_stage_ttt(stage_dir, model_path, log_file):
    target_safetensor = stage_dir / f"step_{STEPS}" / "model.safetensors"
    if target_safetensor.exists() and target_safetensor.stat().st_size > 0:
        print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] Stage TTT already complete at {stage_dir}")
        return

    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] Launching TTT training: {stage_dir}")
    env = os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "WANDB_MODE": "disabled",
        "CUDA_VISIBLE_DEVICES": "0",
    })

    cmd = [
        str(PYTHON_BIN), "-u", "scripts/train_codet5_postttt_rl.py",
        "--mode", "sft",
        "--model-path", str(model_path),
        "--challenge-path", str(CHALLENGES),
        "--output-dir", str(stage_dir),
        "--seed", SEED,
        "--steps", STEPS,
        "--milestones", *[str(m) for m in MILESTONES],
        "--rollout-preflight-steps", "10",
        "--learning-rate", "1e-6"
    ]
    with open(log_file, "a") as logf:
        subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, check=True)

def run_stage_rl(stage_dir, model_path, log_file):
    target_safetensor = stage_dir / f"step_{STEPS}" / "model.safetensors"
    if target_safetensor.exists() and target_safetensor.stat().st_size > 0:
        print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] Stage RL already complete at {stage_dir}")
        return

    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] Launching RL training: {stage_dir}")
    env = os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "WANDB_MODE": "disabled",
        "CUDA_VISIBLE_DEVICES": "0",
    })

    cmd = [
        str(PYTHON_BIN), "-u", "scripts/train_codet5_postttt_rl.py",
        "--mode", "grpo",
        "--credit-assignment", "cell",
        "--augmentation-views", "4",
        "--group-size", "8",
        "--temperature", "0.5",
        "--top-p", "0.95",
        "--learning-rate", "1e-6",
        "--kl-coef", "0.01",
        "--sft-coef", "0.25",
        "--global-advantage-coef", "1.0",
        "--cell-advantage-coef", "1.0",
        "--generalization-minimum-weight", "0.5",
        "--generalization-consistency-weight", "0.25",
        "--generalization-advantage-coef", "1.0",
        "--policy-microbatch-size", "4",
        "--rollout-preflight-steps", "10",
        "--rollout-min-mapped-step-fraction", "0.0",
        "--rollout-min-dimension-step-fraction", "0.0",
        "--rollout-min-active-policy-step-fraction", "0.0",
        "--model-path", str(model_path),
        "--challenge-path", str(CHALLENGES),
        "--output-dir", str(stage_dir),
        "--steps", STEPS,
        "--milestones", *[str(m) for m in MILESTONES],
        "--seed", SEED
    ]
    with open(log_file, "a") as logf:
        subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, check=True)

def main():
    print(f"==========================================================================")
    print(f"Starting Extended 10k Alternating TTT <-> RL Daemon")
    print(f"Run ID: {RUN_ID}")
    print(f"Root: {RUN_ROOT}")
    print(f"==========================================================================")

    # Base
    evaluate_checkpoint("0_base", SOURCE_MODEL)

    # Stage 1: TTT-1
    stage1_dir = RUN_ROOT / "stage1_ttt"
    run_stage_ttt(stage1_dir, SOURCE_MODEL, RUN_ROOT / "stage1_ttt.log")
    for m in MILESTONES:
        evaluate_checkpoint(f"stage1_ttt_step{m}", stage1_dir / f"step_{m}")

    # Stage 2: RL-1
    stage2_dir = RUN_ROOT / "stage2_rl"
    run_stage_rl(stage2_dir, stage1_dir / f"step_{STEPS}", RUN_ROOT / "stage2_rl.log")
    for m in MILESTONES:
        evaluate_checkpoint(f"stage2_rl_step{m}", stage2_dir / f"step_{m}")

    # Stage 3: TTT-2
    stage3_dir = RUN_ROOT / "stage3_ttt"
    run_stage_ttt(stage3_dir, stage2_dir / f"step_{STEPS}", RUN_ROOT / "stage3_ttt.log")
    for m in MILESTONES:
        evaluate_checkpoint(f"stage3_ttt_step{m}", stage3_dir / f"step_{m}")

    # Stage 4: RL-2
    stage4_dir = RUN_ROOT / "stage4_rl"
    run_stage_rl(stage4_dir, stage3_dir / f"step_{STEPS}", RUN_ROOT / "stage4_rl.log")
    for m in MILESTONES:
        evaluate_checkpoint(f"stage4_rl_step{m}", stage4_dir / f"step_{m}")

    print("==========================================================================")
    print("ALL 10k TRAINING AND EVALUATIONS COMPLETED SUCCESSFULLY!")
    print("==========================================================================")

if __name__ == "__main__":
    main()
