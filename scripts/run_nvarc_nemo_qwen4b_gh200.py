#!/usr/bin/env python3
"""Typed NeMo-RL SFT runner for NVARC Qwen3 4B on a GH200 instance."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import yaml


DEFAULT_REMOTE_BASE = Path("/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b")
DEFAULT_DATA_ROOT = DEFAULT_REMOTE_BASE / "datarepo"
DEFAULT_MODEL_PATH = DEFAULT_REMOTE_BASE / "models" / "qwen3_4b_grids15_sft139"
DEFAULT_NEMO_DIR = DEFAULT_REMOTE_BASE / "NeMo-RL"
DEFAULT_RUN_ROOT = DEFAULT_REMOTE_BASE / "runs" / "nvarc_qwen3_4b_brokenorig_t5mix10"
BROKEN_SPLITS = ("nvarc_full", "nvarc_training", "arc2_training", "rearc", "mini", "concept")


def _set_cfg(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    current = config
    parts = dotted_key.lstrip("+").split(".")
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = value


def _optional_int(value: str | None) -> int | None:
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return None
    return int(value)


def _train_paths(data_root: Path, mix_dir: Path) -> list[str]:
    broken_root = data_root / "sources" / "extracted" / "nvarc-augmented-puzzles"
    paths = [str(broken_root / split) for split in BROKEN_SPLITS]
    paths.append(f"parquet:{mix_dir}")
    return paths


def _write_typed_config(args: argparse.Namespace) -> Path:
    data_root = Path(args.data_root).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    run_root = Path(args.run_root).expanduser().resolve()
    model_path = Path(args.model_path).expanduser().resolve()
    mix_dir = Path(args.mix_dir).expanduser().resolve()
    out_config = Path(args.out_config).expanduser().resolve() if args.out_config else run_root / "config.yaml"
    out_config.parent.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    _set_cfg(config, "checkpointing.checkpoint_dir", str(run_root / "checkpoints"))
    _set_cfg(config, "checkpointing.save_period", int(args.save_period))
    _set_cfg(config, "logger.log_dir", str(run_root / "logs"))
    _set_cfg(config, "logger.wandb_enabled", bool(args.wandb))
    _set_cfg(config, "logger.wandb.project", args.wandb_project)
    _set_cfg(config, "logger.wandb.name", args.wandb_name or run_root.name)
    _set_cfg(config, "sft.max_num_epochs", 1)
    _set_cfg(config, "sft.max_num_steps", int(args.max_steps))
    _set_cfg(config, "sft.val_period", int(args.val_period))
    _set_cfg(config, "sft.val_batches", int(args.val_batches))
    _set_cfg(config, "sft.val_global_batch_size", int(args.val_global_batch_size))
    _set_cfg(config, "sft.val_micro_batch_size", int(args.val_micro_batch_size))
    _set_cfg(config, "policy.model_name", str(model_path))
    _set_cfg(config, "policy.tokenizer.name", str(model_path))
    _set_cfg(config, "policy.train_global_batch_size", int(args.train_global_batch_size))
    _set_cfg(config, "policy.train_micro_batch_size", int(args.train_micro_batch_size))
    _set_cfg(config, "policy.max_total_sequence_length", int(args.max_seq_length))
    _set_cfg(config, "policy.megatron_cfg.context_parallel_size", int(args.cp_size))
    _set_cfg(config, "policy.megatron_cfg.tensor_model_parallel_size", int(args.tp_size))
    _set_cfg(config, "policy.megatron_cfg.optimizer.lr", float(args.lr))
    _set_cfg(config, "policy.megatron_cfg.optimizer.min_lr", float(args.min_lr))
    _set_cfg(config, "policy.megatron_cfg.optimizer.weight_decay", float(args.weight_decay))
    _set_cfg(config, "policy.megatron_cfg.optimizer.clip_grad", float(args.clip_grad))
    _set_cfg(config, "policy.megatron_cfg.scheduler.lr_decay_style", args.lr_decay_style)
    _set_cfg(config, "policy.megatron_cfg.scheduler.start_weight_decay", float(args.weight_decay))
    _set_cfg(config, "policy.megatron_cfg.scheduler.end_weight_decay", float(args.weight_decay))
    _set_cfg(config, "policy.megatron_cfg.scheduler.lr_warmup_init", float(args.warmup_init_lr))
    _set_cfg(config, "policy.megatron_cfg.scheduler.lr_warmup_iters", int(args.warmup_steps))
    _set_cfg(config, "policy.megatron_cfg.scheduler.lr_decay_iters", int(args.max_steps))
    _set_cfg(config, "policy.sequence_packing.enabled", True)
    _set_cfg(config, "policy.sequence_packing.train_mb_tokens", int(args.train_mb_tokens))
    _set_cfg(config, "policy.sequence_packing.algorithm", "modified_first_fit_decreasing")
    _set_cfg(config, "policy.sequence_packing.sequence_length_round", 64)
    _set_cfg(config, "data.train_dataset_path", _train_paths(data_root, mix_dir))
    _set_cfg(config, "data.val_dataset_path", str(data_root / "sources" / "extracted" / "nvarc-augmented-puzzles" / "arc2_evaluation6"))
    _set_cfg(config, "data.max_input_seq_length", int(args.max_seq_length))
    _set_cfg(config, "data.train_max_rows", _optional_int(args.train_max_rows))
    _set_cfg(config, "data.val_max_rows", _optional_int(args.val_max_rows))
    _set_cfg(config, "data.num_workers", int(args.num_workers))
    _set_cfg(config, "cluster.gpus_per_node", int(args.gpus_per_node))
    _set_cfg(config, "cluster.num_nodes", int(args.num_nodes))

    out_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return out_config


def _run(cmd: list[str], *, cwd: Path | None, env: dict[str, str]) -> int:
    print(" ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def _nemo_python(nemo_dir: Path) -> str | None:
    for candidate in (nemo_dir / ".venv" / "bin" / "python", nemo_dir / ".venv" / "bin" / "python3"):
        if candidate.is_file():
            return str(candidate)
    return None


def _build_env(args: argparse.Namespace) -> dict[str, str]:
    remote_base = Path(args.remote_base).expanduser().resolve()
    try:
        remote_base.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        remote_base = Path(args.run_root).expanduser().resolve() / "runtime"
        remote_base.mkdir(parents=True, exist_ok=True)
    nfs_tmp = remote_base / "tmp"
    short_tmp = Path("/tmp/aq4")
    nfs_tmp.mkdir(parents=True, exist_ok=True)
    if not short_tmp.exists():
        try:
            short_tmp.symlink_to(nfs_tmp, target_is_directory=True)
        except OSError:
            short_tmp.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("TORCH_CUDA_ARCH_LIST", "9.0 10.0")
    env.setdefault("HF_HOME", str(remote_base / "hf_cache"))
    env.setdefault("HF_DATASETS_CACHE", str(remote_base / "hf_cache" / "datasets"))
    env.setdefault("HF_HUB_CACHE", str(remote_base / "hf_cache" / "hub"))
    env.setdefault("UV_CACHE_DIR", str(remote_base / "uv_cache"))
    env.setdefault("UV_LINK_MODE", "copy")
    env.setdefault("TMPDIR", str(short_tmp / "tmp"))
    env.setdefault("RAY_TMPDIR", str(short_tmp / "ray"))
    env.setdefault("TRITON_CACHE_DIR", str(short_tmp / "triton"))
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(short_tmp / "torchinductor"))
    env.setdefault("NRL_MEGATRON_CHECKPOINT_DIR", str(remote_base / "megatron_checkpoints"))
    # NeMo-RL defaults Megatron workers to `uv run --extra mcore`, which creates a
    # duplicate Ray worker venv. The launch process already runs inside the
    # mcore-capable NeMo .venv, so keep workers on that interpreter.
    env.setdefault("NEMO_RL_PY_EXECUTABLES_SYSTEM", "1")
    for key in (
        "HF_HOME",
        "HF_DATASETS_CACHE",
        "HF_HUB_CACHE",
        "UV_CACHE_DIR",
        "TMPDIR",
        "RAY_TMPDIR",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "NRL_MEGATRON_CHECKPOINT_DIR",
    ):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    return env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-base", default=str(DEFAULT_REMOTE_BASE))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--nemo-dir", default=str(DEFAULT_NEMO_DIR))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--config", default=str(DEFAULT_DATA_ROOT / "configs" / "nvarc_rebuilt_sft_mg.yaml"))
    parser.add_argument("--mix-dir", default=str(DEFAULT_DATA_ROOT / "work" / "nvarc_t5mix10_chat"))
    parser.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    parser.add_argument("--out-config", default=None)
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--check-train-rows", type=int, default=256)
    parser.add_argument("--check-val-rows", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=100_000)
    parser.add_argument("--save-period", type=int, default=500)
    parser.add_argument("--val-period", type=int, default=200)
    parser.add_argument("--val-batches", type=int, default=200)
    parser.add_argument("--train-global-batch-size", type=int, default=32)
    parser.add_argument("--train-micro-batch-size", type=int, default=1)
    parser.add_argument("--val-global-batch-size", type=int, default=32)
    parser.add_argument("--val-micro-batch-size", type=int, default=1)
    parser.add_argument("--train-mb-tokens", type=int, default=32_000)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--train-max-rows", default="null")
    parser.add_argument("--val-max-rows", default="null")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--warmup-init-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--lr-decay-style", default="linear", choices=["linear", "cosine", "constant"])
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--clip-grad", type=float, default=0.5)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--cp-size", type=int, default=1)
    parser.add_argument("--gpus-per-node", type=int, default=1)
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="arc2")
    parser.add_argument("--wandb-name", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = _write_typed_config(args)
    run_root = Path(args.run_root).expanduser().resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": str(config),
        "model_path": str(Path(args.model_path).expanduser().resolve()),
        "data_root": str(Path(args.data_root).expanduser().resolve()),
        "mix_dir": str(Path(args.mix_dir).expanduser().resolve()),
        "max_steps": args.max_steps,
        "train_global_batch_size": args.train_global_batch_size,
        "train_mb_tokens": args.train_mb_tokens,
        "max_seq_length": args.max_seq_length,
    }
    (run_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

    runner = Path(args.data_root).expanduser().resolve() / "scripts" / "run_nvarc_nemo_sft_rebuilt.py"
    if args.check_data:
        cmd = [
            sys.executable,
            str(runner),
            "--config",
            str(config),
            "--check-data",
            "--check-train-rows",
            str(args.check_train_rows),
            "--check-val-rows",
            str(args.check_val_rows),
            "--check-output-json",
            str(run_root / "check_data.json"),
        ]
        return _run(cmd, cwd=None, env=_build_env(args))

    nemo_dir = Path(args.nemo_dir).expanduser().resolve()
    python = _nemo_python(nemo_dir)
    if python:
        cmd = [python, "-u", str(runner), "--config", str(config)]
    else:
        uv = shutil.which("uv")
        if not uv:
            raise FileNotFoundError("uv is required to run NeMo-RL")
        cmd = [uv, "run", "--extra", "mcore", "python", "-u", str(runner), "--config", str(config)]
    return _run(cmd, cwd=nemo_dir, env=_build_env(args))


if __name__ == "__main__":
    raise SystemExit(main())
