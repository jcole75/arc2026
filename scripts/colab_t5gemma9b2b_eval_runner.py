#!/usr/bin/env python3
"""Probe and launch T5Gemma 9B/2B ARC2 holdout30 eval on Colab.

This is intentionally Colab-specific glue around the existing pipeline. It
keeps the real eval settings at 8192 input and 1024 output, then varies only
batch/quantization settings while probing.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path("/content/arc2026")
DATA_DIR = Path("/content/arc_agi2_eval_holdout30")
MODEL_DIR = Path(
    "/content/models/"
    "t5gemma_9b2b_ul2_preserved_longmix_fullft_15m_20260629_lambda/"
    "chunk_0001"
)
RUNS_ROOT = Path("/content/runs")
PROBE_TASK_ID = "16b78196"


def _now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _read_holdout_ids() -> list[str]:
    path = DATA_DIR / "holdout_ids.txt"
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _has_model_weights(path: Path) -> bool:
    return any(
        (path / name).exists()
        for name in (
            "model.safetensors.index.json",
            "model.safetensors",
            "pytorch_model.bin",
            "adapter_model.safetensors",
            "adapter_model.bin",
        )
    )


def _base_env(
    *,
    run_root: Path,
    run_name: str,
    task_ids: list[str],
    ttt_items: int,
    inference_items: int,
    train_batch_size: int,
    eval_batch_size: int,
    load_in_4bit: bool,
    gradient_checkpointing: bool = True,
) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": f"{ROOT}:{env.get('PYTHONPATH', '')}",
            "PYTHONUNBUFFERED": "1",
            "ARC_SKIP_GIT_CHANGES_ARCHIVE": "1",
            "ARC_DISABLE_UNSLOTH_IMPORT": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_DATASETS_DISABLE_MEMORY_MAPPING": "1",
            "HF_HOME": "/content/hf_cache",
            "HF_DATASETS_CACHE": "/content/hf_cache/datasets",
            "TRANSFORMERS_CACHE": "/content/hf_cache/transformers",
            "HF_HUB_CACHE": "/content/hf_cache/hub",
            "HF_XET_CACHE": "/content/hf_cache/xet",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "ARC_ENABLE_WANDB": "false",
            "WANDB_DISABLED": "true",
            "WANDB_MODE": "disabled",
            "RUN_NAME": run_name,
            "RUN_ROOT": str(run_root),
            "DATA_PATH": str(DATA_DIR / "arc-agi-2_evaluation_holdout30_challenges.json"),
            "ARC_DATA_PATH": str(DATA_DIR / "arc-agi-2_evaluation_holdout30_challenges.json"),
            "TEST_MODE": "true",
            "DETECT_TEST_MODE_ID": "false",
            "TEST_MODE_TASK_IDS": ",".join(task_ids),
            "TEST_MODE_NUM_TASKS": str(len(task_ids)),
            "TEST_MODE_SAMPLE_SEED": "42",
            "TEST_MODE_TTT_ITEMS": str(ttt_items),
            "TEST_MODE_INFERENCE_ITEMS": str(inference_items),
            "GLOBAL_TTT_ENABLED": "true",
            "SE": "1",
            "MODEL_CONFIG_MODULES": "t5gemma_9b2b_ul2_it_numericchars_nvarc",
            "MODEL_PATHS": str(MODEL_DIR),
            "T5GEMMA_9B2B_NUMERICCHARS_MODEL_PATH": str(MODEL_DIR),
            "T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH": str(MODEL_DIR),
            "T5GEMMA_9B2B_FAST_BACKEND": "transformers",
            "ARC_LOG_DIR": str(run_root / "logs"),
            "ARC_TRAINING_LOG_DIR": str(run_root / "training_logs"),
            "RELOAD_PATH": str(run_root / "reload"),
            "PRETRAINING_EXAMPLES": "0",
            "PRETRAINING_STEPS": "0",
            "T5GEMMA_9B2B_NVARC_PRETRAIN_EXAMPLES": "0",
            "T5GEMMA_9B2B_NVARC_PRETRAIN_STEPS": "0",
            "T5GEMMA_9B2B_REQUIRE_PRETRAINING_SUCCESS": "false",
            "T5GEMMA_9B2B_TTT_ENABLED": "true",
            "T5GEMMA_9B2B_AIRV_ENABLED": "true",
            "T5GEMMA_9B2B_TTT_ITEMS": str(ttt_items),
            "T5GEMMA_9B2B_INFERENCE_ITEMS": str(inference_items),
            "T5GEMMA_9B2B_TTT_SUPPORT_PAIR_MODE": "original",
            "T5GEMMA_9B2B_INFERENCE_SUPPORT_PAIR_MODE": "original",
            "T5GEMMA_9B2B_TTT_SUPPORT_PACK_POLICY": "anchor_then_left_trunc",
            "T5GEMMA_9B2B_INFERENCE_SUPPORT_PACK_POLICY": "anchor_then_left_trunc",
            "T5GEMMA_9B2B_TTT_MAX_SUPPORT_PAIRS": "-1",
            "T5GEMMA_9B2B_INFERENCE_MAX_SUPPORT_PAIRS": "-1",
            "T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS": "true",
            "T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS_FALLBACK": "none",
            "T5GEMMA_9B2B_TASK_GROUP_SIZE": "1",
            "T5GEMMA_9B2B_GROUP_ITEMIZED_TEST_ITEMS": "true",
            "ARC_SAFE_UNIFORM_CROP": "1",
            "ARC_SAFE_UNIFORM_CROP_BORDER_ONLY": "0",
            "T5GEMMA_9B2B_SAFE_UNIFORM_CROP": "1",
            "T5GEMMA_9B2B_SAFE_UNIFORM_CROP_BORDER_ONLY": "0",
            "T5GEMMA_9B2B_MAX_INPUT_LENGTH": "8192",
            "T5GEMMA_9B2B_MAX_TARGET_LENGTH": "1024",
            "T5GEMMA_9B2B_MAX_GENERATION_LENGTH": "1024",
            "T5GEMMA_9B2B_LEFT_TRUNCATION": "true",
            "T5GEMMA_9B2B_GENERATION_USE_CACHE": "true",
            "T5GEMMA_9B2B_USE_GRADIENT_CHECKPOINTING": "true" if gradient_checkpointing else "false",
            "T5GEMMA_9B2B_USE_BF16": "true",
            "T5GEMMA_9B2B_TRAIN_BATCH_SIZE": str(train_batch_size),
            "T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS": "1",
            "T5GEMMA_9B2B_EVAL_BATCH_SIZE": str(eval_batch_size),
            "T5GEMMA_9B2B_LOAD_IN_4BIT": "true" if load_in_4bit else "false",
            "T5GEMMA_9B2B_LEARNING_RATE": "5e-5",
            "T5GEMMA_9B2B_WEIGHT_DECAY": "0.01",
            "T5GEMMA_9B2B_WARMUP_RATIO": "0.03",
            "T5GEMMA_9B2B_LORA_ENABLED": "true",
            "T5GEMMA_9B2B_LORA_R": "16",
            "T5GEMMA_9B2B_LORA_ALPHA": "32",
            "T5GEMMA_9B2B_LORA_DROPOUT": "0.1",
            "T5GEMMA_9B2B_TRAIN_EMBEDDINGS_AND_LM_HEAD": "false",
            "T5GEMMA_9B2B_LORA_MODULES_TO_SAVE": "",
            "T5GEMMA_9B2B_SAVE_STEPS": "1000",
            "T5GEMMA_9B2B_SAVE_ADAPTER_ONLY": "true",
            "T5GEMMA_9B2B_SAVE_OPTIMIZER": "false",
            "SAVE_TOTAL_LIMIT": "2",
            "TOTAL_TIME_HOURS": "72",
            "BUFFER_TIME_MINUTES": "30",
        }
    )
    return env


def _write_manifest(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _run_pipeline(env: dict[str, str], run_root: Path, timeout_seconds: int | None) -> int:
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "logs").mkdir(exist_ok=True)
    (run_root / "training_logs").mkdir(exist_ok=True)
    (run_root / "reload").mkdir(exist_ok=True)
    log_path = run_root / "run.log"
    print(f"RUN {env['RUN_NAME']}")
    print(
        "settings "
        f"ttt={env['TEST_MODE_TTT_ITEMS']} airv={env['TEST_MODE_INFERENCE_ITEMS']} "
        f"train_bs={env['T5GEMMA_9B2B_TRAIN_BATCH_SIZE']} "
        f"eval_bs={env['T5GEMMA_9B2B_EVAL_BATCH_SIZE']} "
        f"4bit={env['T5GEMMA_9B2B_LOAD_IN_4BIT']} "
        f"task_ids={env['TEST_MODE_TASK_IDS']}"
    )
    start = time.monotonic()
    with log_path.open("w", buffering=1) as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "src.main"],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                log.write(line)
                if any(
                    marker in line
                    for marker in (
                        "CUDA out of memory",
                        "OutOfMemoryError",
                        "Top-1 Test Items",
                        "Top-2 Test Items",
                        "official_score",
                        "Final submission:",
                        "finished with status",
                    )
                ):
                    print(line.rstrip())
            status = proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            proc.kill()
            status = 124
            print(f"TIMEOUT after {timeout_seconds}s")
    elapsed = time.monotonic() - start
    print(f"DONE {env['RUN_NAME']} status={status} elapsed_sec={elapsed:.1f} log={log_path}")
    return int(status)


def _probe_settings() -> list[dict[str, object]]:
    return [
        {"name": "bf16_bs1_eval1", "train_bs": 1, "eval_bs": 1, "load_4bit": False},
        {"name": "bf16_bs2_eval2", "train_bs": 2, "eval_bs": 2, "load_4bit": False},
        {"name": "bf16_bs4_eval4", "train_bs": 4, "eval_bs": 4, "load_4bit": False},
        {"name": "4bit_bs1_eval2", "train_bs": 1, "eval_bs": 2, "load_4bit": True},
    ]


def probes(timeout_seconds: int) -> dict[str, object]:
    if not ROOT.exists():
        raise SystemExit(f"missing repo: {ROOT}")
    if not _has_model_weights(MODEL_DIR):
        raise SystemExit(f"missing model weights: {MODEL_DIR}")
    if not (DATA_DIR / "holdout_ids.txt").exists():
        raise SystemExit(f"missing holdout data: {DATA_DIR}")

    stamp = _now()
    probe_root = RUNS_ROOT / f"t5gemma9b2b_colab_probe_{stamp}"
    results: list[dict[str, object]] = []
    best: dict[str, object] | None = None
    bf16_unusable = False
    for setting in _probe_settings():
        if bf16_unusable and not bool(setting["load_4bit"]):
            continue
        run_name = f"probe_{setting['name']}_{stamp}"
        run_root = probe_root / str(setting["name"])
        env = _base_env(
            run_root=run_root,
            run_name=run_name,
            task_ids=[PROBE_TASK_ID],
            ttt_items=8,
            inference_items=2,
            train_batch_size=int(setting["train_bs"]),
            eval_batch_size=int(setting["eval_bs"]),
            load_in_4bit=bool(setting["load_4bit"]),
        )
        _write_manifest(
            run_root / "experiment_manifest.json",
            {
                "kind": "probe",
                "model_dir": str(MODEL_DIR),
                "data_dir": str(DATA_DIR),
                **setting,
            },
        )
        status = _run_pipeline(env, run_root, timeout_seconds=timeout_seconds)
        record = {**setting, "status": status, "run_root": str(run_root)}
        results.append(record)
        if status == 0 and not bool(setting["load_4bit"]):
            best = setting
        if status == 0 and int(setting["train_bs"]) >= 4 and not bool(setting["load_4bit"]):
            break
        if status != 0 and int(setting["train_bs"]) == 1 and not bool(setting["load_4bit"]):
            bf16_unusable = True
            continue

    if best is None:
        for record in results:
            if int(record["status"]) == 0:
                best = record
                break
    if best is None:
        raise SystemExit(f"all probes failed; see {probe_root}")

    summary = {"probe_root": str(probe_root), "results": results, "best": best}
    _write_manifest(probe_root / "summary.json", summary)
    print("PROBE_SUMMARY", json.dumps(summary, sort_keys=True))
    return summary


def launch_full(best: dict[str, object], *, background: bool) -> Path:
    holdout_ids = _read_holdout_ids()
    stamp = _now()
    run_name = (
        "t5gemma_9b2b_ul2_chunk0001_arc2_holdout30_"
        f"ttt128_airv50_8192x1024_colab_{stamp}"
    )
    run_root = RUNS_ROOT / run_name
    env = _base_env(
        run_root=run_root,
        run_name=run_name,
        task_ids=holdout_ids,
        ttt_items=128,
        inference_items=50,
        train_batch_size=int(best["train_bs"]),
        eval_batch_size=int(best["eval_bs"]),
        load_in_4bit=bool(best["load_4bit"]),
    )
    _write_manifest(
        run_root / "experiment_manifest.json",
        {
            "kind": "full_eval",
            "model_dir": str(MODEL_DIR),
            "data_dir": str(DATA_DIR),
            "source_checkpoint": "chunk_0001",
            "ttt_items": 128,
            "inference_items": 50,
            "max_input_length": 8192,
            "max_generation_length": 1024,
            "chosen_setting": best,
        },
    )
    if not background:
        status = _run_pipeline(env, run_root, timeout_seconds=None)
        raise SystemExit(status)

    env_file = run_root / "env.sh"
    lines = [f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items()) if k.startswith(("ARC", "T5GEMMA", "TEST_MODE", "MODEL", "RUN_", "DATA_PATH", "GLOBAL_", "SE", "PRETRAINING", "HF_", "TRANSFORMERS", "TOKENIZERS", "PYTORCH", "WANDB", "SAVE_", "TOTAL_", "BUFFER_", "RELOAD_", "PYTHON"))]
    env_file.write_text("\n".join(lines) + "\n")
    launch_log = run_root / "run.log"
    cmd = (
        f"source {shlex.quote(str(env_file))}; "
        f"cd {shlex.quote(str(ROOT))}; "
        f"exec {shlex.quote(sys.executable)} -m src.main >> {shlex.quote(str(launch_log))} 2>&1"
    )
    pid_file = run_root / "pid.txt"
    subprocess.check_call(
        [
            "bash",
            "-lc",
            f"mkdir -p {shlex.quote(str(run_root))}; "
            f"nohup bash -lc {shlex.quote(cmd)} >/dev/null 2>&1 & echo $! > {shlex.quote(str(pid_file))}",
        ]
    )
    print(f"FULL_EVAL_STARTED run_root={run_root} pid={pid_file.read_text().strip()} log={launch_log}")
    return run_root


def status(run_root: Path | None) -> None:
    if run_root is None:
        candidates = sorted(RUNS_ROOT.glob("t5gemma_9b2b_ul2_chunk0001_arc2_holdout30_*"))
        run_root = candidates[-1] if candidates else None
    if run_root is None or not run_root.exists():
        raise SystemExit("no full eval run found")
    pid_path = run_root / "pid.txt"
    pid = pid_path.read_text().strip() if pid_path.exists() else ""
    running = False
    if pid:
        running = subprocess.call(["bash", "-lc", f"kill -0 {shlex.quote(pid)} 2>/dev/null"]) == 0
    print(f"RUN_ROOT {run_root}")
    print(f"PID {pid or 'unknown'} running={running}")
    log_path = run_root / "run.log"
    if log_path.exists():
        print(f"LOG {log_path}")
        subprocess.call(["bash", "-lc", f"tail -n 80 {shlex.quote(str(log_path))}"])
    reports = sorted((ROOT / "test_reports").glob("*.json"), key=lambda p: p.stat().st_mtime)
    if reports:
        print(f"LATEST_REPORT {reports[-1]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["probes", "auto", "launch", "status"], default="auto")
    parser.add_argument("--probe-timeout-seconds", type=int, default=3600)
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--run-root")
    parser.add_argument("--train-bs", type=int)
    parser.add_argument("--eval-bs", type=int)
    parser.add_argument("--load-4bit", action="store_true")
    args = parser.parse_args()

    if args.mode == "status":
        status(Path(args.run_root) if args.run_root else None)
        return

    if args.mode == "launch":
        if args.train_bs is None or args.eval_bs is None:
            raise SystemExit("--launch requires --train-bs and --eval-bs")
        best = {"train_bs": args.train_bs, "eval_bs": args.eval_bs, "load_4bit": args.load_4bit}
        launch_full(best, background=not args.foreground)
        return

    summary = probes(args.probe_timeout_seconds)
    if args.mode == "auto":
        launch_full(summary["best"], background=not args.foreground)


if __name__ == "__main__":
    main()
