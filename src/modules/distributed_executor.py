import ast
import atexit
import contextlib
from collections import deque
import heapq
import json
import math
import os
import pickle
import select
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import pandas as pd

from . import config
from .config import BUFFER_TIME, START_TIME, TOTAL_TIME, TRAIN_DATA_DISK_PATH

# Set critical environment variables early to prevent SIGBUS on NFS
os.environ.setdefault("HF_DATASETS_DISABLE_MEMORY_MAPPING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# Conditional imports to avoid JAX initialization conflicts
if not config.USE_FLAX:
    try:
        from datasets import Dataset
        import torch
        import torch.multiprocessing as mp
    except ImportError:
        torch = None
        mp = None
        Dataset = None
else:
    torch = None
    mp = None
    Dataset = None

import traceback

from .grid_utils import makeprompt, prompt_style_uses_compact_suffix
from .refine_utils import ensure_general_prompt_prefix
from .ttt_recovery import require_cuda_training_device


def _effective_runtime_buffer_seconds() -> float:
    total = max(0.0, float(TOTAL_TIME))
    requested = max(0.0, float(BUFFER_TIME))
    if total <= 0.0:
        return 0.0
    if total <= 2.0 * 60.0 * 60.0:
        max_safe_buffer = max(30.0, min(total * 0.15, 10.0 * 60.0))
    else:
        min_runtime_window = max(5.0 * 60.0, min(total * 0.10, 30.0 * 60.0))
        max_safe_buffer = max(0.0, total - min_runtime_window)
    return min(requested, max_safe_buffer)


def _remaining_runtime_seconds() -> float:
    elapsed = max(0.0, time.time() - float(START_TIME))
    return max(0.0, float(TOTAL_TIME) - elapsed - _effective_runtime_buffer_seconds())


def _compute_subprocess_timeout(*, min_seconds: int, reserve_seconds: int) -> int:
    available = _remaining_runtime_seconds()
    if available <= 5.0:
        return 5
    if available > float(min_seconds + reserve_seconds):
        return max(min_seconds, int(available - float(reserve_seconds)))
    return max(5, int(available - 5.0))


def _coerce_timeout_limit(value: Any) -> int | None:
    try:
        if value in (None, "", False):
            return None
        resolved = int(float(value))
    except Exception:
        return None
    return max(5, resolved)


def _apply_timeout_caps(timeout: int, *limits: Any) -> int:
    effective = max(5, int(timeout))
    for limit in limits:
        resolved = _coerce_timeout_limit(limit)
        if resolved is not None:
            effective = min(effective, resolved)
    return max(5, effective)


def get_torch_cuda_runtime_issue() -> str | None:
    if torch is None:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        arch_list = list(getattr(torch.cuda, "get_arch_list", lambda: [])() or [])
        supported_sms = sorted(
            int(str(arch).split("_", 1)[1])
            for arch in arch_list
            if isinstance(arch, str) and arch.startswith("sm_") and str(arch).split("_", 1)[1].isdigit()
        )
        if not supported_sms:
            return None
        min_supported = supported_sms[0]
        for idx in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(idx)
            device_sm = int(major) * 10 + int(minor)
            if device_sm < min_supported:
                device_name = torch.cuda.get_device_name(idx)
                supported_desc = ", ".join(f"sm_{sm}" for sm in supported_sms)
                return (
                    f"{device_name} (sm_{device_sm}) is unsupported by the installed PyTorch CUDA build "
                    f"(supports: {supported_desc})"
                )
    except Exception:
        return None
    return None


def _single_process_cuda_visible_devices(
    *,
    num_processes: int,
    detected_gpu_count: int,
    current_visible_devices: str | None,
) -> str | None:
    """Restrict single-process training to one visible GPU.

    `accelerate --num_processes 1` does not hide extra GPUs by itself. When
    multiple devices remain visible, Transformers may infer `n_gpu > 1` inside
    the worker and inflate the effective train batch size despite a
    per-device batch of 1. Returning a narrowed `CUDA_VISIBLE_DEVICES` keeps the
    subprocess semantics aligned with the requested single-process run.
    """
    if int(num_processes or 0) != 1 or int(detected_gpu_count or 0) <= 1:
        return None
    raw = str(current_visible_devices or "").strip()
    if raw:
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if parts:
            return parts[0]
    return "0"


def _truthy(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _use_accelerate_launcher_for_training(num_processes: int, train_args: dict[str, Any] | None = None) -> bool:
    """Return whether training should go through ``accelerate launch``.

    The Kaggle L4x4 Giotto path already parallelizes across tasks with one
    process per GPU. For that path, each task-local TTT run should be a plain
    one-GPU subprocess. Letting ``accelerate launch`` handle a one-process run
    can pick up a user/default Accelerate config and accidentally enable FSDP.
    """
    if int(num_processes or 1) != 1:
        return True
    train_args = dict(train_args or {})
    if "use_accelerate_for_single_process" in train_args:
        return _truthy(train_args.get("use_accelerate_for_single_process"), False)
    return _truthy(os.environ.get("ARC_USE_ACCELERATE_FOR_SINGLE_PROCESS_TRAINING"), False)


def _training_process_spawn_kwargs() -> dict[str, Any]:
    """Isolate one-shot training launchers so their descendants share one group."""
    if os.name == "posix":
        return {"start_new_session": True}
    return {}


def _spawn_training_process(*args, **kwargs) -> tuple[Any, int | None]:
    """Start a training launcher and return it with its owned process-group id."""
    popen_kwargs = dict(kwargs)
    popen_kwargs.update(_training_process_spawn_kwargs())
    process = subprocess.Popen(*args, **popen_kwargs)
    process_group_id: int | None = None
    if os.name == "posix":
        with contextlib.suppress(TypeError, ValueError):
            process_group_id = int(process.pid)
    return process, process_group_id


def _training_process_group_exists(process_group_id: int) -> bool:
    """Probe an owned POSIX process group without sending it a signal."""
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # The group still exists; a later SIGKILL should not be skipped.
        return True
    except OSError:
        return False
    return True


def _wait_for_training_process_group(process: Any, process_group_id: int, timeout: float) -> bool:
    """Wait for the launcher and every process in its owned group to exit."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        with contextlib.suppress(Exception):
            process.wait(timeout=0.05)
        if not _training_process_group_exists(process_group_id):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return False
        time.sleep(min(0.05, remaining))


def _stop_training_process_group(
    process: Any,
    process_group_id: int | None,
    *,
    grace_seconds: float = 10.0,
) -> None:
    """Stop a one-shot training launcher and any descendants it owns.

    POSIX launchers are created with ``start_new_session=True``.  Sending
    signals to that process group prevents an accelerate child from outliving
    a timeout/error and writing into a reload directory after its caller has
    begun cleanup.  The fallback retains the prior single-process behavior on
    platforms without POSIX process groups.
    """
    if process is None:
        return
    if os.name == "posix" and process_group_id is not None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(process_group_id, signal.SIGTERM)
        if _wait_for_training_process_group(process, process_group_id, grace_seconds):
            return
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(process_group_id, signal.SIGKILL)
        _wait_for_training_process_group(process, process_group_id, max(1.0, min(5.0, grace_seconds)))
        return

    with contextlib.suppress(Exception):
        if process.poll() is None:
            process.terminate()
    try:
        process.wait(timeout=max(0.0, float(grace_seconds)))
    except subprocess.TimeoutExpired:
        with contextlib.suppress(Exception):
            process.kill()
        with contextlib.suppress(Exception):
            process.wait(timeout=5.0)
    except Exception:
        pass


def _unique_train_data_disk_path(reload_path: str, train_args: dict[str, Any] | None = None) -> str:
    """Return a per-training-call dataset path safe for parallel local workers."""
    train_args = dict(train_args or {})
    override = train_args.get("train_data_disk_path")
    if override:
        return str(override)

    reload_abs = os.path.abspath(str(reload_path or "model_fine_tuned"))
    parent = os.path.dirname(reload_abs) or os.getcwd()
    stem = os.path.basename(reload_abs.rstrip(os.sep)) or "run"
    safe_stem = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in stem)
    return os.path.join(parent, f"{safe_stem}__{TRAIN_DATA_DISK_PATH}__pid{os.getpid()}__{time.time_ns()}")


_TRAINING_WORKER_BOOL_KEYS = [
    "require_cuda_training",
    "use_gradient_checkpointing",
    "use_mixed_precision",
    "use_bf16",
    "use_fp16",
    "save_adapter_only",
    "use_torch_compile",
    "tokenizer_dropout_enabled",
    "tokenizer_dropout_apply_to_labels",
    "force_single_char_targets",
    "enable_token_filtering",
    "skip_preprocess_token_filtering",
    "left_truncation",
    "ttt_grouped_batching",
    "ttt_group_chunks_adjacent",
    "ttt_cohort_batching",
    "is_causal_lm",
    "add_gradient_noise",
    "latent_mixup_enabled",
    "nextlat_enabled",
    "nextlat_use_kl",
    "difference_map_enabled",
    "grid_features_enabled",
    "lbr_enabled",
    "lbr_force_gold_root",
    "lbr_sample_with_replacement",
    "use_swp",
    "swp_apply_at_start",
    "focal_gamma_scaling_enabled",
    "pretraining",
    "use_lora",
    "lora_use_dora",
    "lora_ensure_weight_tying",
    "lora_skip_kbit_prepare",
]


_TRAINING_WORKER_VALUE_KEYS = [
    "timeout",
    "num_train_epochs",
    "max_steps",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "gradient_accumulation_steps",
    "learning_rate",
    "weight_decay",
    "optimizer",
    "lr_scheduler_type",
    "warmup_ratio",
    "save_steps",
    "save_strategy",
    "save_total_limit",
    "save_optimizer",
    "eval_steps",
    "logging_steps",
    "max_input_length",
    "max_target_length",
    "max_length",
    "dataloader_num_workers",
    "preprocessing_num_workers",
    "seed",
    "tokenizer_dropout_rate",
    "model_type",
    "gradient_noise_scale",
    "latent_mixup_alpha",
    "latent_mixup_prob",
    "latent_mixup_min_lambda",
    "latent_mixup_max_lambda",
    "nextlat_horizon",
    "nextlat_lambda_h",
    "nextlat_lambda_kl",
    "nextlat_kl_temperature",
    "nextlat_mlp_hidden_mult",
    "nextlat_dropout",
    "difference_map_loss_weight",
    "difference_map_positive_weight",
    "difference_map_head_dim",
    "difference_map_dropout",
    "grid_features_loss_weight",
    "grid_features_head_dim",
    "grid_features_dropout",
    "lbr_depth",
    "lbr_width",
    "lbr_router_dim",
    "lbr_router_heads",
    "lbr_router_temperature",
    "lbr_sampling_temperature",
    "lbr_top_k",
    "lbr_top_p",
    "lbr_router_policy",
    "lbr_route_strategy",
    "lbr_router_loss_weight",
    "lbr_training_positions",
    "lbr_router_lr",
    "lbr_seed",
    "swp_scale",
    "swp_step_interval",
    "dpo_beta",
    "ttt_cohort_tasks",
    "ttt_examples_per_group_per_batch",
    "label_smoothing",
    "loss_variant",
    "focal_gamma",
    "focal_alpha",
    "focal_dice_weight",
    "tversky_alpha",
    "tversky_beta",
    "tversky_gamma",
    "ghm_bins",
    "ghm_momentum",
    "cb_beta",
    "poly_epsilon",
    "poly_degree",
    "eos_weight",
    "position_weight_scheme",
    "position_weight_max",
    "metrics_output",
    "resume_from_checkpoint",
    "last_top2_score",
    "pretraining_objective",
    "pretraining_objective_settings",
    "prompt_style",
    "lr_reset_examples",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "lora_bias",
    "lora_task_type",
    "lora_init_lora_weights",
    "lora_rank_pattern",
    "lora_scaling",
    "lora_layers_pattern",
    "trm_lr_mult",
]


def _training_worker_argv(
    model_path: str,
    train_data_disk_path: str,
    reload_path: str,
    train_args: dict[str, Any],
) -> list[str]:
    argv = [
        "--model_path",
        str(model_path),
        "--train_data_path",
        str(train_data_disk_path),
        "--reload_path",
        str(reload_path),
    ]
    for key in _TRAINING_WORKER_BOOL_KEYS:
        if train_args.get(key):
            argv.append(f"--{key}")
    for key in _TRAINING_WORKER_VALUE_KEYS:
        val = train_args.get(key)
        if val is not None:
            argv.extend([f"--{key}", str(val)])
    if train_args.get("trainable_layer_patterns"):
        for pat in train_args["trainable_layer_patterns"]:
            argv.extend(["--trainable_layer_patterns", str(pat)])
    for key, flag in [
        ("lora_target_modules", "--lora_target_modules"),
        ("lora_modules_to_save", "--lora_modules_to_save"),
        ("lora_layers_to_transform", "--lora_layers_to_transform"),
    ]:
        values = train_args.get(key)
        if values:
            for value in values:
                argv.extend([flag, str(value)])
    if train_args.get("log_dir"):
        argv.extend(["--log_dir", str(train_args["log_dir"])])
    if train_args.get("run_id"):
        argv.extend(["--run_id", str(train_args["run_id"])])
    return argv


class PersistentLoraTrainingSession:
    """Long-lived single-GPU training session for grouped adapter-only LoRA TTT."""

    _RESULT_PREFIX = "__ARC_LORA_TRAINING_RESULT__ "

    def __init__(
        self,
        *,
        cuda_visible_devices: str | None = None,
        reserve_inference_gpu: bool | None = None,
        stdout_prefix: str = "",
    ) -> None:
        self.process: subprocess.Popen | None = None
        self.stdout_prefix = str(stdout_prefix or "")
        self._closed = False
        self._reserved_cuda_visible_devices: str | None = None
        self._last_reload_path: str | None = None
        self._forced_cuda_visible_devices = str(cuda_visible_devices).strip() if cuda_visible_devices else None
        self._reserve_inference_gpu = reserve_inference_gpu
        atexit.register(self.close)

    def _build_env(self) -> dict[str, str]:
        world_size = torch.cuda.device_count() if torch else 0
        forced_visible_devices = self._forced_cuda_visible_devices
        if forced_visible_devices is None:
            forced_visible_devices = _single_process_cuda_visible_devices(
                num_processes=1,
                detected_gpu_count=int(world_size or 0),
                current_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            )
        self._reserved_cuda_visible_devices = forced_visible_devices
        env = os.environ.copy()
        env.update(
            {
                "OMP_NUM_THREADS": "1",
                "NCCL_DEBUG": "INFO",
                "PYTHONUNBUFFERED": "1",
                "TORCH_DISTRIBUTED_DEBUG": "DETAIL",
                "ACCELERATE_USE_FSDP": "false",
                "ACCELERATE_USE_DEEPSPEED": "false",
                "ACCELERATE_USE_MEGATRON_LM": "false",
                "HF_DATASETS_DISABLE_MEMORY_MAPPING": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        pythonpath_parts = [os.getcwd()]
        existing_pythonpath = env.get("PYTHONPATH", "")
        if existing_pythonpath:
            pythonpath_parts.extend(part for part in existing_pythonpath.split(os.pathsep) if part)
        deduped_pythonpath: list[str] = []
        for part in pythonpath_parts:
            if part and part not in deduped_pythonpath:
                deduped_pythonpath.append(part)
        env["PYTHONPATH"] = os.pathsep.join(deduped_pythonpath)
        if forced_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = forced_visible_devices
        for rank_env in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            env.pop(rank_env, None)
        return env

    def inference_cuda_visible_devices(self) -> str | None:
        reserve = (
            bool(self._reserve_inference_gpu)
            if self._reserve_inference_gpu is not None
            else _truthy(os.environ.get("ARC_PERSISTENT_LORA_RESERVE_GPU_FOR_INFERENCE", "1"), True)
        )
        if not reserve:
            return None
        reserved_raw = str(self._reserved_cuda_visible_devices or "").strip()
        if not reserved_raw:
            return None
        reserved = {part.strip() for part in reserved_raw.split(",") if part.strip()}
        if not reserved:
            return None
        current_raw = str(os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
        if current_raw:
            visible = [part.strip() for part in current_raw.split(",") if part.strip()]
        else:
            try:
                count = int(torch.cuda.device_count()) if torch else 0
            except Exception:
                count = 0
            visible = [str(idx) for idx in range(max(0, count))]
        remaining = [part for part in visible if part not in reserved]
        return ",".join(remaining) if remaining else None

    def _ensure_started(self, train_args: dict[str, Any]) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        if self._closed:
            raise RuntimeError("Persistent LoRA training session is already closed.")
        self.stdout_prefix = str(train_args.get("stdout_prefix") or self.stdout_prefix or "")
        print(
            f"{self.stdout_prefix}Starting persistent LoRA TTT worker "
            "(base model will be kept resident between grouped jobs).",
            flush=True,
        )
        self.process = subprocess.Popen(
            [sys.executable, "-m", "src.modules.lora_training_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=os.getcwd(),
            env=self._build_env(),
            bufsize=1,
            universal_newlines=True,
        )

    def _read_until_result(self, timeout: int) -> dict[str, Any]:
        if self.process is None or self.process.stdout is None:
            raise RuntimeError("Persistent LoRA worker is not running.")
        deadline = time.time() + max(5, int(timeout))
        output_tail: deque[str] = deque(maxlen=80)
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                self._kill()
                raise RuntimeError(f"Persistent LoRA worker timed out after {timeout}s.")
            if self.process.poll() is not None:
                tail = "\n".join(output_tail).strip()
                detail = f"\nRecent output:\n{tail}" if tail else ""
                raise RuntimeError(f"Persistent LoRA worker exited with code {self.process.returncode}.{detail}")
            ready, _, _ = select.select([self.process.stdout], [], [], min(1.0, remaining))
            if not ready:
                continue
            line = self.process.stdout.readline()
            if line == "":
                continue
            stripped = line.rstrip("\n")
            output_tail.append(stripped)
            if stripped.startswith(self._RESULT_PREFIX):
                payload = stripped[len(self._RESULT_PREFIX):]
                try:
                    return json.loads(payload)
                except Exception as exc:
                    raise RuntimeError(f"Invalid persistent LoRA worker result: {payload}") from exc
            print(f"{self.stdout_prefix}{line}", end="", flush=True)

    def _kill(self) -> None:
        proc = self.process
        self.process = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
        except Exception:
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self.process
        self.process = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
        except Exception:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
            except Exception:
                with contextlib.suppress(Exception):
                    proc.kill()

    def train(self, model_path: str, dataset, reload_path: str, train_args: dict) -> dict[str, Any] | None:
        # The production runtime always imports torch. Keeping this guard
        # conditional preserves the lightweight cleanup seam used by CPU-only
        # unit tests that replace the optional torch module with None.
        if torch is not None:
            require_cuda_training_device(torch.cuda)
        runtime_issue = get_torch_cuda_runtime_issue()
        if runtime_issue:
            raise RuntimeError(f"PyTorch CUDA training unavailable: {runtime_issue}")
        train_args = dict(train_args or {})
        train_args["num_processes"] = 1
        train_args["require_cuda_training"] = True
        stdout_prefix = str(train_args.get("stdout_prefix") or self.stdout_prefix or "")
        self.stdout_prefix = stdout_prefix

        model_type = config.get_model_type(model_path)
        is_causal_lm = model_type == "causal_lm"
        train_args.update({"model_type": model_type, "is_causal_lm": is_causal_lm})
        if is_causal_lm:
            train_args["max_length"] = train_args.get("max_length", train_args.get("max_input_length", 4096))
            print(f"{stdout_prefix}Detected causal LM: {model_path}, max_length: {train_args['max_length']}")
        else:
            print(f"{stdout_prefix}Detected seq2seq: {model_path}")

        timeout = _compute_subprocess_timeout(min_seconds=300, reserve_seconds=30)
        timeout = _apply_timeout_caps(timeout, train_args.get("runtime_budget_seconds"), train_args.get("timeout"))
        train_args["timeout"] = int(max(30, timeout - 15))

        train_data_disk_path = _unique_train_data_disk_path(reload_path, train_args)
        dispatch_started = False
        try:
            # Keep every preparation step inside the cleanup scope. In particular,
            # Dataset.save_to_disk can leave a partial directory when storage is
            # exhausted before it raises.
            if os.path.exists(train_data_disk_path):
                shutil.rmtree(train_data_disk_path, ignore_errors=True)
            os.makedirs(os.path.dirname(os.path.abspath(train_data_disk_path)) or ".", exist_ok=True)
            dataset.save_to_disk(train_data_disk_path)

            if config.PRESERVE_FINETUNED_MODEL:
                os.makedirs(reload_path, exist_ok=True)
                print(f"{stdout_prefix}Preserving {reload_path} (overwrite files)")
            else:
                if os.path.exists(reload_path):
                    shutil.rmtree(reload_path, ignore_errors=True)
                os.makedirs(reload_path, exist_ok=True)

            metrics_path = train_args.get("metrics_output")
            if not metrics_path:
                metrics_path = os.path.join(reload_path, "training_metrics.json")
                train_args["metrics_output"] = metrics_path
            else:
                metrics_path = str(metrics_path)

            argv = _training_worker_argv(model_path, train_data_disk_path, reload_path, train_args)
            job_id = f"{int(time.time() * 1000)}_{os.getpid()}"

            self._ensure_started(train_args)
            if self.process is None or self.process.stdin is None:
                raise RuntimeError("Persistent LoRA worker did not start.")
            keep_adapter_for_inference = (
                _truthy(os.environ.get("ARC_PERSISTENT_LORA_INFERENCE", "1"), True)
                and not self.inference_cuda_visible_devices()
            )
            # A setup/serialization failure above must leave a resident worker
            # available for the next group. Once a command write is attempted,
            # the worker may have consumed a partial request and must be reset.
            dispatch_started = True
            self.process.stdin.write(
                json.dumps(
                    {
                        "cmd": "train",
                        "job_id": job_id,
                        "argv": argv,
                        "keep_adapter_for_inference": keep_adapter_for_inference,
                    }
                )
                + "\n"
            )
            self.process.stdin.flush()
            result = self._read_until_result(timeout)
            if not result.get("ok"):
                err = result.get("error") or "unknown persistent LoRA worker failure"
                tb = result.get("traceback")
                detail = f"\n{tb}" if tb else ""
                raise RuntimeError(f"Persistent LoRA training failed: {err}{detail}")
            print(f"{stdout_prefix}Persistent LoRA training completed.")
            self._last_reload_path = str(reload_path)
        except Exception:
            if dispatch_started:
                self._kill()
            raise
        finally:
            if os.path.exists(train_data_disk_path):
                shutil.rmtree(train_data_disk_path, ignore_errors=True)

        metrics_data: dict[str, Any] | None = None
        if metrics_path and os.path.exists(metrics_path):
            try:
                with open(metrics_path) as mf:
                    metrics_data = json.load(mf)
            except Exception as metrics_err:
                print(f"{stdout_prefix}Training metrics read warn: {metrics_err}")
        return metrics_data

    def predict(
        self,
        model_path: str,
        infer_data: dict,
        keys: list[str],
        settings: dict,
    ) -> dict[str, list[dict[str, Any]]]:
        if self.process is None or self.process.poll() is not None or self.process.stdin is None:
            raise RuntimeError("Persistent LoRA worker is not running for inference.")
        model_path_abs = os.path.abspath(str(model_path))
        if self._last_reload_path and os.path.abspath(str(self._last_reload_path)) != model_path_abs:
            raise RuntimeError(
                "Persistent LoRA resident adapter does not match inference model path "
                f"({self._last_reload_path} != {model_path})."
            )
        predict_settings = dict(settings or {})
        predict_settings["force_single_worker"] = True
        predict_settings["max_gpu_workers"] = 1
        try:
            timeout = int(predict_settings.get("timeout", 3600) or 3600)
        except Exception:
            timeout = 3600
        timeout = _apply_timeout_caps(timeout, predict_settings.get("runtime_budget_seconds"), predict_settings.get("timeout"))
        timeout = int(max(30, timeout))
        job_id = f"predict_{int(time.time() * 1000)}_{os.getpid()}"
        payload_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix="arc_persistent_lora_predict_",
                suffix=".pkl",
                delete=False,
            ) as handle:
                payload_path = handle.name
                pickle.dump({"infer_data": infer_data, "settings": predict_settings}, handle, protocol=pickle.HIGHEST_PROTOCOL)
            self.process.stdin.write(
                json.dumps(
                    {
                        "cmd": "predict",
                        "job_id": job_id,
                        "model_path": str(model_path),
                        "payload_path": payload_path,
                    }
                )
                + "\n"
            )
            self.process.stdin.flush()
            result = self._read_until_result(timeout)
        finally:
            if payload_path and os.path.exists(payload_path):
                with contextlib.suppress(Exception):
                    os.remove(payload_path)
        if not result.get("ok"):
            err = result.get("error") or "unknown persistent LoRA inference worker failure"
            tb = result.get("traceback")
            detail = f"\n{tb}" if tb else ""
            raise RuntimeError(f"Persistent LoRA inference failed: {err}{detail}")
        payload = result.get("predictions")
        if not isinstance(payload, dict):
            payload = {}
        if "__predictions__" in payload:
            predictions = payload.get("__predictions__")
            meta = {k: v for k, v in payload.items() if isinstance(k, str) and k.startswith("__")}
        else:
            predictions = {k: v for k, v in payload.items() if not (isinstance(k, str) and k.startswith("__"))}
            meta = {k: v for k, v in payload.items() if isinstance(k, str) and k.startswith("__")}
        if "__worker_failure__" in meta and not predictions:
            raise RuntimeError(
                "Persistent LoRA inference worker failed: "
                f"{meta.get('__error_type__', 'Unknown')} - {meta.get('__error_message__', 'Unknown')}"
            )
        if not isinstance(predictions, dict):
            predictions = {}
        results: dict[str, list[dict[str, Any]]] = {}
        for key, value in predictions.items():
            if isinstance(value, list):
                results[str(key)] = value
        for key in keys:
            results.setdefault(key, [])
        print(f"{self.stdout_prefix}Persistent LoRA inference completed.")
        return results


def _get_prompt_prefixes(model_path: str) -> tuple[str, str]:
    settings = getattr(config, "MODEL_SETTINGS", {}).get(model_path, {}) or {}
    general_settings = settings.get("general", {}) or {}
    prompt_settings = general_settings.get("prompt_settings") or {}
    general_prefix = str(prompt_settings.get("general_prefix") or "")
    refine_prefix = str(prompt_settings.get("refine_prefix") or general_prefix)
    return general_prefix, refine_prefix


def _print_inference_runtime_overview(settings: dict[str, Any], num_workers: int) -> None:
    if not isinstance(settings, dict):
        return

    def _coerce_int(value, default: int | None = None) -> int | None:
        try:
            as_int = int(value)
            return as_int
        except (TypeError, ValueError):
            return default

    def _coerce_float(value) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    eval_bs = _coerce_int(settings.get("eval_batch_size"), 16)
    if eval_bs is None or eval_bs <= 0:
        eval_bs = 16

    grad_key = settings.get("gradient_accumulation_steps_inference", settings.get("gradient_accumulation_steps", 1))
    grad_accum = _coerce_int(grad_key, 1)
    if grad_accum is None or grad_accum <= 0:
        grad_accum = 1

    world = max(1, int(num_workers or 1))
    global_batch = eval_bs * grad_accum * world

    mixed_precision = bool(settings.get("use_mixed_precision_inference", False))
    precision_desc = "float32"
    if mixed_precision:
        dtype = "float16"
        if torch is not None:
            try:
                if torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
                    dtype = "bfloat16"
            except Exception:
                pass
        precision_desc = f"autocast {dtype}"

    use_dynamic = bool(settings.get("use_dynamic_batching", False))
    max_tokens = _coerce_int(settings.get("max_tokens_per_batch"))

    beams = _coerce_int(settings.get("num_beams"))
    num_return = _coerce_int(settings.get("num_return_sequences"))
    max_len = _coerce_int(settings.get("max_generation_length") or settings.get("max_length"))
    temperature = _coerce_float(settings.get("temperature"))
    top_p = _coerce_float(settings.get("top_p"))

    print("Inference runtime configuration:")
    print(f"  • Per-device batch size: {eval_bs}")
    print(f"  • Gradient accumulation: {grad_accum}")
    print(f"  • Global batch size: {global_batch} (workers={world})")
    print(f"  • Worker timeout: {max(1, _coerce_int(settings.get('timeout'), 0) or 0)}s")
    print(f"  • Precision: {precision_desc}")
    if use_dynamic:
        token_desc = str(max_tokens) if max_tokens is not None else "auto"
        print(f"  • Dynamic batching: on (max_tokens_per_batch={token_desc})")
    else:
        print("  • Dynamic batching: off")

    generation_parts: list[str] = []
    if beams is not None:
        generation_parts.append(f"beams={beams}")
    if num_return is not None:
        generation_parts.append(f"returns={num_return}")
    if max_len is not None:
        generation_parts.append(f"max_len={max_len}")
    if temperature is not None:
        generation_parts.append(f"temperature={temperature}")
    if top_p is not None:
        generation_parts.append(f"top_p={top_p}")
    if generation_parts:
        print(f"  • Generation: {'; '.join(generation_parts)}")


def train_distributed(model_path: str, dataset, reload_path: str, train_args: dict) -> dict[str, Any] | None:
    """Launches distributed training using accelerate or JAX/Flax TPU."""
    # Detect model type and adjust args
    model_type = config.get_model_type(model_path)
    is_causal_lm = model_type == "causal_lm"
    train_args.update({"model_type": model_type, "is_causal_lm": is_causal_lm})
    if is_causal_lm:
        train_args["max_length"] = train_args.get("max_length", train_args.get("max_input_length", 4096))
        print(f"Detected causal LM: {model_path}, max_length: {train_args['max_length']}")
    else:
        print(f"Detected seq2seq: {model_path}")

    if config.USE_FLAX:
        target_device = "tpu" if config.USE_TPU else "gpu"
        return train_distributed_flax(model_path, dataset, reload_path, train_args, target_device)
    else:
        return train_distributed_gpu(model_path, dataset, reload_path, train_args)


def train_distributed_flax(
    model_path: str, dataset, reload_path: str, train_args: dict, target_device: str
) -> dict[str, Any] | None:
    device_label = target_device.upper()
    print(f"Launching Flax training on {device_label} for {os.path.basename(model_path)}...")
    timeout = _compute_subprocess_timeout(min_seconds=300, reserve_seconds=30)
    timeout = _apply_timeout_caps(timeout, train_args.get("runtime_budget_seconds"), train_args.get("timeout"))

    # Convert to CSV
    train_csv = os.path.join("/kaggle/working", "tpu_train_data.csv")
    try:
        df = pd.DataFrame(dataset)
        if "prompt" not in df or "correct_answer" not in df:
            raise ValueError("Dataset must have 'prompt' and 'correct_answer' columns")
        df[["prompt", "correct_answer"]].to_csv(train_csv, index=False)
        print(f"Converted {len(df)} examples to {train_csv}")
    except Exception as e:
        raise RuntimeError(f"Dataset conversion failed: {e}") from e

    # Prepare output dir
    if config.PRESERVE_FINETUNED_MODEL:
        os.makedirs(reload_path, exist_ok=True)
        _training_log(f"Preserving {reload_path} (overwrite files)")
    else:
        if os.path.exists(reload_path):
            shutil.rmtree(reload_path, ignore_errors=True)
        os.makedirs(reload_path, exist_ok=True)

    # Flax config
    is_causal = train_args.get("is_causal_lm", False)
    max_len = train_args.get("max_length", 4096) if is_causal else None
    warmup_steps = train_args.get("warmup_steps")
    if warmup_steps is None:
        warmup_ratio = train_args.get("warmup_ratio", 0.1)
        try:
            warmup_steps = int(float(warmup_ratio) * len(dataset))
        except (TypeError, ValueError):
            warmup_steps = 0
    else:
        warmup_steps = int(warmup_steps)
    warmup_steps = max(warmup_steps, 0)
    flax_config = {
        "model_args": {
            "model_name_or_path": model_path,
            "config_name": model_path,
            "tokenizer_name": model_path,
            "cache_dir": None,
            "dtype": "bfloat16" if train_args.get("use_bf16") else "float32",
            "tokenizer_dropout_enabled": train_args.get("tokenizer_dropout_enabled", False),
            "tokenizer_dropout_rate": train_args.get("tokenizer_dropout_rate", 0.1),
            "model_type": train_args.get("model_type", "seq2seq"),
            "is_causal_lm": is_causal,
            "add_gradient_noise": train_args.get("add_gradient_noise", False),
            "gradient_noise_scale": train_args.get("gradient_noise_scale", 0.001),
            "use_swp": train_args.get("use_swp", False),
            "swp_scale": train_args.get("swp_scale", 0.0),
            "swp_step_interval": train_args.get("swp_step_interval", 1),
            "swp_apply_at_start": train_args.get("swp_apply_at_start", False),
        },
        "data_args": {
            "train_file": train_csv,
            "max_source_length": train_args.get("max_input_length", 2200) if not is_causal else max_len,
            "max_target_length": train_args.get("max_target_length", 600) if not is_causal else max_len,
            "max_length": max_len,
            "preprocessing_num_workers": None,
            "overwrite_cache": False,
        },
        "training_args": {
            "output_dir": reload_path,
            "per_device_train_batch_size": train_args.get("per_device_train_batch_size", 8),
            "gradient_accumulation_steps": 1,
            "learning_rate": train_args.get("learning_rate", 3e-5),
            "weight_decay": train_args.get("weight_decay", 0.0),
            "num_train_epochs": train_args.get("num_train_epochs", 1),
            "warmup_steps": warmup_steps,
            "logging_steps": train_args.get("logging_steps", 10),
            "save_steps": train_args.get("save_steps", 500),
            "gradient_checkpointing": train_args.get("use_gradient_checkpointing", False),
            "filter_datasets_for_max_tokens": True,
            "shuffle_training_data": True,
        },
    }

    # Allow optional GPU-specific batch size override while respecting per-model defaults
    if target_device == "gpu":
        original_bs = int(flax_config["training_args"].get("per_device_train_batch_size", 8) or 1)
        env_override_raw = os.environ.get("FLAX_GPU_PER_DEVICE_BATCH", "").strip()
        config_override = train_args.get("flax_gpu_per_device_batch_size")
        override_bs = None
        if config_override is not None:
            try:
                override_bs = int(config_override)
            except (TypeError, ValueError):
                print(f"[Flax][GPU] Ignoring invalid config override for per-device batch size: {config_override}")
                override_bs = None
        if override_bs is None and env_override_raw:
            try:
                override_bs = int(env_override_raw)
            except ValueError:
                print(f"[Flax][GPU] Ignoring invalid FLAX_GPU_PER_DEVICE_BATCH value: {env_override_raw}")
                override_bs = None
        if override_bs is not None:
            if override_bs <= 0:
                print(f"[Flax][GPU] Override batch size must be positive. Received {override_bs}. Skipping override.")
            elif override_bs != original_bs:
                print(f"[Flax][GPU] Adjusting per-device batch size from {original_bs} to {override_bs} (override).")
                flax_config["training_args"]["per_device_train_batch_size"] = override_bs
                train_args["per_device_train_batch_size"] = override_bs

    config_path = os.path.join(reload_path, "flax_config.json")
    with open(config_path, "w") as f:
        json.dump(flax_config, f, indent=2)

    # Run subprocess
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flax_trainer.py")
    cmd = [sys.executable, script, config_path]
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "TF_CPP_MIN_LOG_LEVEL": "0",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "FLAX_TARGET_DEVICE": target_device,
        }
    )

    if target_device == "tpu":
        env.update(
            {
                "JAX_PLATFORMS": "tpu,cpu",
                "PJRT_DEVICE": "TPU",
                "CUDA_VISIBLE_DEVICES": "",
            }
        )
        if "LD_LIBRARY_PATH" in env:
            env["LD_LIBRARY_PATH"] = ":".join(p for p in env["LD_LIBRARY_PATH"].split(":") if "torch_xla" not in p)
    else:
        env.update(
            {
                "JAX_PLATFORMS": env.get("JAX_PLATFORMS", "cuda,cpu"),
            }
        )
        env.pop("PJRT_DEVICE", None)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("TPU_LIBRARY_PATH", None)
        env.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
        extra_flags = os.environ.get(
            "FLAX_GPU_XLA_FLAGS",
            (
                "--xla_gpu_autotune_level=1 --xla_gpu_enable_latency_hiding_scheduler=false "
                "--xla_gpu_force_compilation_parallelism=1"
            ),
        ).strip()
        if extra_flags:
            existing_flags = env.get("XLA_FLAGS", "").strip()
            if extra_flags not in existing_flags:
                combined_flags = f"{existing_flags} {extra_flags}".strip()
                env["XLA_FLAGS"] = combined_flags

    process = None
    process_group_id: int | None = None
    try:
        process, process_group_id = _spawn_training_process(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd="/kaggle/working",
            env=env,
            bufsize=1,
            universal_newlines=True,
        )
        for line in iter(process.stdout.readline, ""):
            print(line, end="", flush=True)
        process.stdout.close()
        process.wait(timeout=timeout)
        if process.returncode != 0:
            raise RuntimeError(f"Flax training on {device_label} failed with code {process.returncode}")
        print(f"Flax training on {device_label} completed!")
    except subprocess.TimeoutExpired as err:
        print(f"Flax training on {device_label} timed out after {timeout}s.")
        _stop_training_process_group(process, process_group_id)
        raise RuntimeError(f"Flax training on {device_label} timed out after {timeout}s.") from err
    except Exception as e:
        print(f"Flax training on {device_label} failed: {e}")
        _stop_training_process_group(process, process_group_id)
        raise RuntimeError(f"Flax training on {device_label} failed: {e}") from e
    except BaseException:
        _stop_training_process_group(process, process_group_id)
        raise
    finally:
        for f in [train_csv, config_path]:
            if os.path.exists(f):
                os.remove(f) if os.path.isfile(f) else shutil.rmtree(f, ignore_errors=True)
    return None


def train_distributed_gpu(model_path: str, dataset, reload_path: str, train_args: dict) -> None:
    require_cuda_training_device(torch.cuda if torch is not None else None)
    runtime_issue = get_torch_cuda_runtime_issue()
    train_args = dict(train_args or {})
    train_args["require_cuda_training"] = True
    stdout_prefix = str(train_args.get("stdout_prefix") or "")

    def _training_log(message: str) -> None:
        print(f"{stdout_prefix}{message}", flush=True)

    if runtime_issue:
        raise RuntimeError(f"PyTorch CUDA training unavailable: {runtime_issue}")
    world_size = torch.cuda.device_count() if torch else 0
    num_procs = train_args.get("num_processes", world_size or 1)
    _training_log(f"Launching training on {num_procs} GPU process(es) for {os.path.basename(model_path)}...")
    forced_visible_devices = _single_process_cuda_visible_devices(
        num_processes=int(num_procs or 1),
        detected_gpu_count=int(world_size or 0),
        current_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    if forced_visible_devices is not None:
        _training_log(
            "Restricting single-process training visibility to "
            f"CUDA_VISIBLE_DEVICES={forced_visible_devices} "
            f"(detected {world_size} GPUs on host)."
        )
    timeout = _compute_subprocess_timeout(min_seconds=300, reserve_seconds=30)
    timeout = _apply_timeout_caps(timeout, train_args.get("runtime_budget_seconds"), train_args.get("timeout"))
    train_args["timeout"] = int(max(30, timeout - 15))

    train_data_disk_path = _unique_train_data_disk_path(reload_path, train_args)
    if os.path.exists(train_data_disk_path):
        shutil.rmtree(train_data_disk_path, ignore_errors=True)
    os.makedirs(os.path.dirname(os.path.abspath(train_data_disk_path)) or ".", exist_ok=True)
    dataset.save_to_disk(train_data_disk_path)

    if config.PRESERVE_FINETUNED_MODEL:
        os.makedirs(reload_path, exist_ok=True)
        print(f"Preserving {reload_path} (overwrite files)")
    else:
        if os.path.exists(reload_path):
            shutil.rmtree(reload_path, ignore_errors=True)
        os.makedirs(reload_path, exist_ok=True)

    metrics_path = train_args.get("metrics_output")
    if not metrics_path:
        metrics_path = os.path.join(reload_path, "training_metrics.json")
        train_args["metrics_output"] = metrics_path
    else:
        metrics_path = str(metrics_path)

    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_worker.py")
    use_accelerate_launcher = _use_accelerate_launcher_for_training(int(num_procs or 1), train_args)
    worker_cmd = [
        script,
        "--model_path",
        model_path,
        "--train_data_path",
        train_data_disk_path,
        "--reload_path",
        reload_path,
    ]
    if use_accelerate_launcher:
        cmd = [
            sys.executable,
            "-m",
            "accelerate.commands.launch",
        ]
        if int(num_procs or 1) > 1:
            cmd.append("--multi_gpu")
        cmd.extend(
            [
                "--num_processes",
                str(num_procs),
                "--num_machines",
                "1",
                "--machine_rank",
                "0",
                "--dynamo_backend",
                "no",
            ]
        )

        if train_args.get("use_mixed_precision"):
            mp_setting = "bf16" if (train_args.get("use_bf16") or torch.cuda.is_bf16_supported()) else "fp16"
        else:
            mp_setting = "no"
        cmd.extend(["--mixed_precision", mp_setting])
        cmd.extend(worker_cmd)
    else:
        _training_log("Using direct single-process training worker (accelerate/FSDP launcher disabled).")
        cmd = [sys.executable, *worker_cmd]

    bool_keys = [
        "require_cuda_training",
        "use_gradient_checkpointing",
        "use_mixed_precision",
        "use_bf16",
        "use_fp16",
        "save_adapter_only",
        "use_torch_compile",
        "tokenizer_dropout_enabled",
        "tokenizer_dropout_apply_to_labels",
        "force_single_char_targets",
        "enable_token_filtering",
        "skip_preprocess_token_filtering",
        "left_truncation",
        "ttt_grouped_batching",
        "ttt_group_chunks_adjacent",
        "ttt_cohort_batching",
        "group_by_length",
        "is_causal_lm",
        "add_gradient_noise",
        "latent_mixup_enabled",
        "nextlat_enabled",
        "nextlat_use_kl",
        "difference_map_enabled",
        "grid_features_enabled",
        "lbr_enabled",
        "lbr_force_gold_root",
        "lbr_sample_with_replacement",
        "use_swp",
        "swp_apply_at_start",
        "focal_gamma_scaling_enabled",
        "pretraining",
        "use_lora",
        "lora_use_dora",
        "lora_ensure_weight_tying",
        "lora_skip_kbit_prepare",
    ]
    for key in bool_keys:
        if train_args.get(key):
            cmd.append(f"--{key}")

    value_keys = [
        "timeout",
        "num_train_epochs",
        "max_steps",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "weight_decay",
        "optimizer",
        "lr_scheduler_type",
        "warmup_ratio",
        "save_steps",
        "save_strategy",
        "save_total_limit",
        "save_optimizer",
        "eval_steps",
        "logging_steps",
        "max_input_length",
        "max_target_length",
        "max_length",
        "dataloader_num_workers",
        "preprocessing_num_workers",
        "seed",
        "tokenizer_dropout_rate",
        "model_type",
        "gradient_noise_scale",
        "latent_mixup_alpha",
        "latent_mixup_prob",
        "latent_mixup_min_lambda",
        "latent_mixup_max_lambda",
        "nextlat_horizon",
        "nextlat_lambda_h",
        "nextlat_lambda_kl",
        "nextlat_kl_temperature",
        "nextlat_mlp_hidden_mult",
        "nextlat_dropout",
        "difference_map_loss_weight",
        "difference_map_positive_weight",
        "difference_map_head_dim",
        "difference_map_dropout",
        "grid_features_loss_weight",
        "grid_features_head_dim",
        "grid_features_dropout",
        "lbr_depth",
        "lbr_width",
        "lbr_router_dim",
        "lbr_router_heads",
        "lbr_router_temperature",
        "lbr_sampling_temperature",
        "lbr_top_k",
        "lbr_top_p",
        "lbr_router_policy",
        "lbr_route_strategy",
        "lbr_router_loss_weight",
        "lbr_training_positions",
        "lbr_router_lr",
        "lbr_seed",
        "swp_scale",
        "swp_step_interval",
        "dpo_beta",
        "ttt_cohort_tasks",
        "ttt_examples_per_group_per_batch",
        "label_smoothing",
        "loss_variant",
        "focal_gamma",
        "focal_alpha",
        "focal_dice_weight",
        "tversky_alpha",
        "tversky_beta",
        "tversky_gamma",
        "ghm_bins",
        "ghm_momentum",
        "cb_beta",
        "poly_epsilon",
        "poly_degree",
        "eos_weight",
        "position_weight_scheme",
        "position_weight_max",
        "metrics_output",
        "resume_from_checkpoint",
        "last_top2_score",
        "pretraining_objective",
        "pretraining_objective_settings",
        "prompt_style",
        "lr_reset_examples",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "lora_bias",
        "lora_task_type",
        "lora_init_lora_weights",
        "lora_rank_pattern",
        "lora_scaling",
        "lora_layers_pattern",
        "trm_lr_mult",
    ]
    for key in value_keys:
        val = train_args.get(key)
        if val is not None:
            cmd.extend([f"--{key}", str(val)])

    if train_args.get("trainable_layer_patterns"):
        for pat in train_args["trainable_layer_patterns"]:
            cmd.extend(["--trainable_layer_patterns", pat])

    for key, flag in [
        ("lora_target_modules", "--lora_target_modules"),
        ("lora_modules_to_save", "--lora_modules_to_save"),
        ("lora_layers_to_transform", "--lora_layers_to_transform"),
    ]:
        values = train_args.get(key)
        if values:
            for value in values:
                cmd.extend([flag, str(value)])

    # Optional logging directory and run_id for CSV logs
    if train_args.get("log_dir"):
        cmd.extend(["--log_dir", str(train_args["log_dir"])])
    if train_args.get("run_id"):
        cmd.extend(["--run_id", str(train_args["run_id"])])

    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "NCCL_DEBUG": "INFO",
            "PYTHONUNBUFFERED": "1",
            "TORCH_DISTRIBUTED_DEBUG": "DETAIL",
            "ACCELERATE_USE_FSDP": "false",
            "ACCELERATE_USE_DEEPSPEED": "false",
            "ACCELERATE_USE_MEGATRON_LM": "false",
            # Prevent SIGBUS on NFS by disabling memory mapping
            "HF_DATASETS_DISABLE_MEMORY_MAPPING": "1",
            # Use copy instead of memory mapping for shared memory
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    pythonpath_parts = [os.getcwd()]
    existing_pythonpath = env.get("PYTHONPATH", "")
    if existing_pythonpath:
        pythonpath_parts.extend(part for part in existing_pythonpath.split(os.pathsep) if part)
    deduped_pythonpath: list[str] = []
    for part in pythonpath_parts:
        if part and part not in deduped_pythonpath:
            deduped_pythonpath.append(part)
    env["PYTHONPATH"] = os.pathsep.join(deduped_pythonpath)
    if forced_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = forced_visible_devices
    if not use_accelerate_launcher:
        for rank_env in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            env.pop(rank_env, None)

    process = None
    process_group_id: int | None = None
    metrics_data: dict[str, Any] | None = None
    output_tail: deque[str] = deque(maxlen=80)
    try:
        process, process_group_id = _spawn_training_process(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=os.getcwd(),
            env=env,
            bufsize=1,
            universal_newlines=True,
        )
        for line in iter(process.stdout.readline, ""):
            output_tail.append(line.rstrip("\n"))
            print(f"{stdout_prefix}{line}", end="", flush=True)
        process.stdout.close()
        process.wait(timeout=timeout)
        if process.returncode != 0:
            tail = "\n".join(output_tail).strip()
            detail = f"\nRecent output:\n{tail}" if tail else ""
            raise RuntimeError(f"Training failed with code {process.returncode}.{detail}")
        _training_log("Training completed.")
    except subprocess.TimeoutExpired as err:
        _training_log(f"Training timed out after {timeout}s.")
        _stop_training_process_group(process, process_group_id)
        raise RuntimeError(f"Training timed out after {timeout}s.") from err
    except Exception as e:
        _training_log(f"Training failed: {e}")
        _stop_training_process_group(process, process_group_id)
        raise RuntimeError(f"Training failed: {e}") from e
    except BaseException:
        _stop_training_process_group(process, process_group_id)
        raise
    finally:
        if process and process.stdout and not process.stdout.closed:
            process.stdout.close()
        if os.path.exists(train_data_disk_path):
            shutil.rmtree(train_data_disk_path, ignore_errors=True)
    if metrics_path and os.path.exists(metrics_path):
        try:
            with open(metrics_path) as mf:
                metrics_data = json.load(mf)
        except Exception as metrics_err:
            print(f"Training metrics read warn: {metrics_err}")
    return metrics_data


def predict_distributed(
    model_path: str, infer_data: dict, keys: list[str], settings: dict
) -> dict[str, list[dict[str, Any]]]:
    model_type = config.get_model_type(model_path)
    is_causal_lm = model_type == "causal_lm"
    settings.update({"model_type": model_type, "is_causal_lm": is_causal_lm})
    if is_causal_lm:
        settings["max_length"] = settings.get("max_length", settings.get("max_input_length", 4096))
        settings["num_beams"] = 1  # Default for causal
        print(f"Detected causal LM for inference: {model_path}, max_length: {settings['max_length']}")
    else:
        print(f"Detected seq2seq for inference: {model_path}")

    if config.USE_FLAX:
        target_device = "tpu" if config.USE_TPU else "gpu"
        return predict_distributed_flax(model_path, infer_data, keys, settings, target_device)
    else:
        return predict_distributed_gpu(model_path, infer_data, keys, settings)


def predict_distributed_flax(
    model_path: str, infer_data: dict, keys: list[str], settings: dict, target_device: str
) -> dict[str, list[dict[str, Any]]]:
    device_label = target_device.upper()
    print(f"Launching Flax inference on {device_label} for {os.path.basename(model_path)}... Total keys: {len(keys)}")
    timeout = _compute_subprocess_timeout(min_seconds=120, reserve_seconds=15)
    timeout = _apply_timeout_caps(timeout, settings.get("runtime_budget_seconds"), settings.get("timeout"))
    input_csv = "/kaggle/working/tpu_inference_input.csv"
    output_csv = "/kaggle/working/tpu_inference_output.csv"

    try:
        data = []
        general_prefix, refine_prefix = _get_prompt_prefixes(model_path)
        prompt_format = str(
            getattr(config, "MODEL_SETTINGS", {}).get(model_path, {}).get("general", {}).get("prompt_format") or "legacy"
        ).lower()
        for key in keys:
            if key in infer_data:
                tasks = infer_data[key].get("tasks", [])
                decs = infer_data[key].get("decs", [])
                for i, task in enumerate(tasks):
                    prompt_raw = makeprompt(task, style=prompt_format)
                    prompt_prefixed = ensure_general_prompt_prefix(prompt_raw, general_prefix, refine_prefix).rstrip()
                    prompt = (
                        prompt_prefixed
                        if prompt_style_uses_compact_suffix(prompt_format)
                        else f"{prompt_prefixed} "
                    )
                    dec = str(decs[i] if i < len(decs) else {})
                    data.append({"prompt": prompt, "task_key": key, "decoder": dec})
        if not data:
            print("No inference prompts. Returning empty.")
            return {k: [] for k in keys}
        pd.DataFrame(data).to_csv(input_csv, index=False)
        print(f"Converted {len(data)} items to {input_csv}")
    except Exception as e:
        raise RuntimeError(f"Inference data conversion failed: {e}") from e

    # Dtype selection
    train_set = config.MODEL_SETTINGS.get(model_path, {}).get("training", {})
    dtype = (
        "bfloat16"
        if train_set.get("use_bf16", False)
        else "float16"
        if train_set.get("use_fp16", False)
        else "bfloat16"
    )
    print(f"Using dtype '{dtype}' for Flax inference on {device_label}.")

    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flax_tpu_inference.py")
    cmd = [
        sys.executable,
        script,
        "--model_path",
        model_path,
        "--input_file",
        input_csv,
        "--output_file",
        output_csv,
        "--batch_size",
        str(settings.get("eval_batch_size", 32)),
        "--dtype",
        dtype,
        "--num_return_sequences",
        str(settings.get("num_return_sequences", 2)),
        "--num_beams",
        str(settings.get("num_beams", 2)),
        "--temperature",
        str(settings.get("temperature", 1.0)),
        "--max_input_length",
        str(
            settings.get("max_input_length", 3000)
            if not settings.get("is_causal_lm")
            else settings.get("max_length", 4096)
        ),
        "--max_output_length",
        str(settings.get("max_generation_length", 600)),
        "--model_type",
        str(settings.get("model_type", "seq2seq")),
    ]
    if settings.get("is_causal_lm"):
        cmd.append("--is_causal_lm")
        if "max_length" in settings:
            cmd.extend(["--max_length", str(settings["max_length"])])
    if settings.get("use_diverse_beam_search") and settings.get("num_beams", 1) > 1:
        cmd.extend(
            [
                "--use_diverse_beam_search",
                "--num_beam_groups",
                str(settings.get("diverse_num_groups", 2)),
                "--diversity_penalty",
                str(settings.get("diverse_penalty", 0.5)),
            ]
        )

    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "TF_CPP_MIN_LOG_LEVEL": "0",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "FLAX_TARGET_DEVICE": target_device,
        }
    )

    if target_device == "tpu":
        env.update(
            {
                "JAX_PLATFORMS": "",
                "PJRT_DEVICE": "TPU",
                "CUDA_VISIBLE_DEVICES": "",
            }
        )
        if "LD_LIBRARY_PATH" in env:
            env["LD_LIBRARY_PATH"] = ":".join(p for p in env["LD_LIBRARY_PATH"].split(":") if "torch_xla" not in p)
    else:
        env.update(
            {
                "JAX_PLATFORMS": env.get("JAX_PLATFORMS", "cuda,cpu"),
            }
        )
        env.pop("PJRT_DEVICE", None)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("TPU_LIBRARY_PATH", None)
        env.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
        extra_flags = os.environ.get(
            "FLAX_GPU_XLA_FLAGS",
            (
                "--xla_gpu_autotune_level=1 --xla_gpu_enable_latency_hiding_scheduler=false "
                "--xla_gpu_force_compilation_parallelism=1"
            ),
        ).strip()
        if extra_flags:
            existing_flags = env.get("XLA_FLAGS", "").strip()
            if extra_flags not in existing_flags:
                combined_flags = f"{existing_flags} {extra_flags}".strip()
                env["XLA_FLAGS"] = combined_flags

    process = None
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd="/kaggle/working",
            env=env,
            bufsize=1,
            universal_newlines=True,
        )
        for line in iter(process.stdout.readline, ""):
            print(line, end="", flush=True)
        process.stdout.close()
        process.wait(timeout=timeout)
        if process.returncode != 0:
            raise RuntimeError(f"Flax inference on {device_label} failed with code {process.returncode}")

        df = pd.read_csv(output_csv)
        results = {k: [] for k in keys}
        pred_cols = [c for c in df.columns if c.startswith("raw_prediction_text_")]
        for _, row in df.iterrows():
            key = row["task_key"]
            try:
                dec = ast.literal_eval(row["decoder"]) if row["decoder"] and row["decoder"] not in ["[]", "{}"] else {}
            except (ValueError, SyntaxError):
                print(f"Warning: Failed parsing decoder '{row['decoder']}'. Using empty.")
                dec = {}
            texts = [str(row.get(c, "")).strip() for c in pred_cols if pd.notna(row.get(c))]
            prompt = row.get("prompt", "PROMPT_NOT_AVAILABLE_IN_CSV")
            results[key].append({"prompt": prompt, "texts": texts, "decoder": dec})
        total = sum(len(v) for v in results.values())
        print(f"Flax inference on {device_label} complete. Total results: {total} across {len(keys)} tasks")
        return results
    except subprocess.TimeoutExpired as err:
        print(f"Flax inference on {device_label} timed out after {timeout}s.")
        if process:
            process.kill()
            process.wait()
        raise RuntimeError(f"Flax inference on {device_label} timed out after {timeout}s.") from err
    except FileNotFoundError as e:
        if str(e).endswith(output_csv):
            print(f"Output not found: {output_csv}. Returning empty.")
            return {k: [] for k in keys}
        raise
    except Exception as e:
        raise RuntimeError(f"Flax inference on {device_label} failed: {e}") from e
    finally:
        for f in [input_csv, output_csv]:
            if os.path.exists(f):
                os.remove(f)


def predict_distributed_gpu(
    model_path: str, infer_data: dict, keys: list[str], settings: dict
) -> dict[str, list[dict[str, Any]]]:
    runtime_issue = get_torch_cuda_runtime_issue()
    settings = dict(settings or {})
    if runtime_issue:
        raise RuntimeError(f"PyTorch CUDA inference unavailable: {runtime_issue}")
    world_size = torch.cuda.device_count() if torch else 0
    num_workers = max(1, world_size)
    worker_limit = settings.get("max_gpu_workers") or settings.get("num_workers")
    if worker_limit is not None:
        try:
            num_workers = max(1, min(num_workers, int(worker_limit)))
        except Exception:
            print(f"Ignoring invalid inference worker limit: {worker_limit}")
    if settings.get("force_single_worker"):
        num_workers = 1
    timeout = _compute_subprocess_timeout(min_seconds=120, reserve_seconds=15)
    timeout = _apply_timeout_caps(timeout, settings.get("runtime_budget_seconds"), settings.get("timeout"))
    try:
        requested_timeout = int(settings.get("timeout", timeout))
    except Exception:
        requested_timeout = timeout
    settings["timeout"] = max(5, min(requested_timeout, int(timeout)))
    print(f"Detected up to {num_workers} GPU worker(s) for {os.path.basename(model_path)}. Total keys: {len(keys)}")
    _print_inference_runtime_overview(settings, num_workers)

    valid_keys = [k for k in keys if k in infer_data]
    if not valid_keys:
        print("No inference keys matched provided data. Returning empty results.")
        return {k: [] for k in keys}

    # Assign keys greedily based on an estimated work cost per task.
    def _estimate_task_cost(task_key: str) -> int:
        data = infer_data.get(task_key) or {}
        tasks = data.get("tasks") or []
        decs = data.get("decs") or []
        stats = data.get("stats") or {}

        cost_candidates = []
        if isinstance(stats, dict):
            for field in ("estimated_prompt_count", "num_prompts", "mix_total", "num_batches"):
                try:
                    val = int(stats.get(field, 0) or 0)
                except (TypeError, ValueError):
                    val = 0
                if val > 0:
                    cost_candidates.append(val)

        if tasks:
            cost_candidates.append(len(tasks))
        if decs:
            cost_candidates.append(len(decs))

        # Guarantee at least a unit of work so idle GPUs still participate in scheduling.
        return max(cost_candidates) if cost_candidates else 1

    work_items = []
    disable_task_sharding = bool(settings.get("disable_task_sharding"))

    for key in valid_keys:
        base = infer_data[key]
        base_cost = max(1, _estimate_task_cost(key))
        tasks_list = list(base.get("tasks") or [])
        decs_list = list(base.get("decs") or [])

        if num_workers > 1 and len(tasks_list) > 1 and not disable_task_sharding:
            shard_count = min(num_workers, len(tasks_list))
            shard_size = max(1, math.ceil(len(tasks_list) / shard_count))
            for shard_idx in range(shard_count):
                start = shard_idx * shard_size
                end = min(len(tasks_list), start + shard_size)
                if start >= end:
                    break
                shard_entry = dict(base)
                shard_entry["tasks"] = tasks_list[start:end]
                shard_entry["decs"] = decs_list[start:end] if decs_list else []
                shard_entry["__original_task_key__"] = key
                shard_entry["__shard_index__"] = shard_idx
                shard_key = f"{key}__shard_{shard_idx}"
                shard_ratio = (end - start) / max(1, len(tasks_list))
                shard_cost = max(1, int(base_cost * shard_ratio))
                work_items.append((shard_key, shard_cost, shard_entry))
        else:
            work_items.append((key, base_cost, dict(base)))

    # Greedy load balancing keeps large tasks from piling onto a single worker.
    work_items.sort(key=lambda item: (-item[1], item[0]))
    data_per_rank = {i: {} for i in range(num_workers)}
    load_per_rank = [0 for _ in range(num_workers)]
    worker_heap = [(0, idx) for idx in range(num_workers)]
    heapq.heapify(worker_heap)

    for assignment_key, cost, payload in work_items:
        load, target_rank = heapq.heappop(worker_heap)
        data_per_rank[target_rank][assignment_key] = payload
        load += cost
        load_per_rank[target_rank] = load
        heapq.heappush(worker_heap, (load, target_rank))

    assigned_workers = sum(1 for data in data_per_rank.values() if data)
    standby_workers = num_workers - assigned_workers
    print(
        f"Launching {num_workers} worker(s) after load balancing"
        f" (assigned: {assigned_workers}, standby: {standby_workers})"
    )
    for i in range(num_workers):
        print(f"Rank {i}: {len(data_per_rank[i])} tasks (est load {load_per_rank[i]})")

    def _extract_worker_predictions_and_meta(out: Any) -> tuple[dict[str, list[dict[str, Any]]] | None, dict[str, Any]]:
        if not isinstance(out, dict):
            return None, {}
        if "__predictions__" in out:
            predictions = out.get("__predictions__")
            meta = {k: v for k, v in out.items() if isinstance(k, str) and k.startswith("__")}
            if not isinstance(predictions, dict):
                predictions = {}
            return predictions, meta
        predictions = {k: v for k, v in out.items() if not (isinstance(k, str) and k.startswith("__"))}
        meta = {k: v for k, v in out.items() if isinstance(k, str) and k.startswith("__")}
        return predictions, meta

    disable_unsloth_import = bool(settings.get("disable_unsloth_import"))
    previous_unsloth_import_flag = os.environ.get("ARC_DISABLE_UNSLOTH_IMPORT")
    if disable_unsloth_import:
        os.environ["ARC_DISABLE_UNSLOTH_IMPORT"] = "1"

    try:
        from . import inference_worker

        with mp.Manager() as manager:
            shared_dict = manager.dict()
            spawn_exc: Exception | None = None
            try:
                mp.spawn(
                    inference_worker.predict_worker,
                    args=(num_workers, data_per_rank, model_path, settings, shared_dict),
                    nprocs=num_workers,
                    join=True,
                    daemon=False,
                )
            except Exception as exc:
                spawn_exc = exc
                print(f"⚠️ GPU inference worker exited early: {exc}")

            results = {}
            failed = 0
            empty = 0
            details = []
            for i in range(num_workers):
                out = shared_dict.get(i)
                if out is None:
                    failed += 1
                    details.append(f"Worker {i}: Complete failure")
                    print(f"🔴 Worker {i} failed completely")
                    continue
                predictions, meta = _extract_worker_predictions_and_meta(out)
                if predictions is None:
                    failed += 1
                    details.append(f"Worker {i}: Invalid type {type(out)}")
                    print(f"🔴 Worker {i} invalid type: {type(out)}")
                    continue
                if not predictions and "__worker_failure__" not in meta:
                    empty += 1
                    details.append(f"Worker {i}: Empty dict")
                    print(f"⚠️ Worker {i} empty dict")
                    continue

                task_count = 0
                empty_task = 0
                prediction_rows = 0
                for k, v in predictions.items():
                    if isinstance(v, list):
                        results.setdefault(k, []).extend(v)
                        task_count += 1
                        prediction_rows += len(v)
                        if not v:
                            empty_task += 1
                    else:
                        print(f"🔴 Worker {i} task {k}: Expected list, got {type(v)}")
                if "__worker_failure__" in meta:
                    failed += 1
                    err_type = meta.get("__error_type__", "Unknown")
                    msg = meta.get("__error_message__", "Unknown")
                    if task_count > 0 or prediction_rows > 0:
                        details.append(
                            f"Worker {i}: {err_type} - {msg} (preserved {prediction_rows} predictions across {task_count} task keys)"
                        )
                        print(
                            f"🔴 Worker {i} failure: {err_type} - {msg} "
                            f"(preserved {prediction_rows} predictions across {task_count} task keys)"
                        )
                    else:
                        details.append(f"Worker {i}: {err_type} - {msg}")
                        print(f"🔴 Worker {i} failure: {err_type} - {msg}")
                if empty_task:
                    details.append(f"Worker {i}: {empty_task}/{task_count} empty tasks")
                    print(f"⚠️ Worker {i}: {empty_task}/{task_count} empty tasks")

            success = num_workers - failed - empty
            print("\n📊 SUMMARY:")
            print(f"Workers: {num_workers}, Successful: {success}, Failed: {failed}, Empty: {empty}")
            if details:
                print("🔍 DETAILS:")
                for d in details:
                    print(f" {d}")
            if failed or empty > num_workers // 2:
                print("🚨 Degraded processing!")

            for k in keys:
                results.setdefault(k, [])
            total = sum(len(v) for v in results.values())
            if spawn_exc is not None:
                if total > 0:
                    print("⚠️ Returning partial GPU inference results after worker interruption.")
                else:
                    raise RuntimeError(f"GPU inference failed before any predictions were returned: {spawn_exc}") from spawn_exc
            print(f"GPU inference complete. Total results: {total} across {len(results)} tasks")
            return results
    except Exception as e:
        print(f"GPU inference error: {e}")
        traceback.print_exc(file=sys.stderr)
        raise RuntimeError(f"GPU inference failed: {e}") from e
    finally:
        if disable_unsloth_import:
            if previous_unsloth_import_flag is None:
                os.environ.pop("ARC_DISABLE_UNSLOTH_IMPORT", None)
            else:
                os.environ["ARC_DISABLE_UNSLOTH_IMPORT"] = previous_unsloth_import_flag
