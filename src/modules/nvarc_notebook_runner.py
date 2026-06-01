from __future__ import annotations

import bz2
import copy
import gc
import importlib
import json
import os
import pickle
import queue
import subprocess
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from tqdm.auto import tqdm

from .hf_compat import apply_tokenizer_specials_compat_patch
from .grid_utils import (
    grid_to_nvarc_string,
    grid_to_string,
    is_grid,
    output_prefix,
    output_to_grid,
)
from .losses import (
    compute_seq2seq_loss,
    scaled_focal_gamma,
    token_ce_loss,
    token_focal_loss,
    token_loss_weights,
)


def _build_training_deadline_callback(end_time: float, *, label: str):
    from transformers.trainer_callback import TrainerCallback

    class _DeadlineCallback(TrainerCallback):
        _warned = False

        def on_step_end(self, args, state, control, **kwargs):  # type: ignore[override]
            if time.time() <= end_time:
                return control
            control.should_training_stop = True
            control.should_epoch_stop = True
            if not self._warned:
                self._warned = True
                print(
                    f"{label} training deadline reached at global_step="
                    f"{int(getattr(state, 'global_step', 0) or 0)}; stopping training gracefully.",
                    flush=True,
                )
            return control

    return _DeadlineCallback()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _external_dir() -> Path:
    return _repo_root() / "external" / "nvarc_notebook"


def _parse_cuda_arch_sms(supported_arches: set[str]) -> list[int]:
    sms: list[int] = []
    for arch in supported_arches:
        if not isinstance(arch, str) or not arch.startswith("sm_"):
            continue
        suffix = arch.split("_", 1)[1]
        if suffix.isdigit():
            sms.append(int(suffix))
    return sorted(set(sms))


def _strict_cuda_arch_check_enabled() -> bool:
    return os.getenv("NVARC_STRICT_CUDA_ARCH_CHECK", "").strip().lower() in {
        "1",
        "true",
        "t",
        "yes",
        "y",
        "on",
    }


def _validate_cuda_runtime_arch(device_name: str, capability: tuple[int, int], supported_arches: set[str]) -> None:
    if not supported_arches:
        return
    capability_tag = f"sm_{capability[0]}{capability[1]}"
    if capability_tag in supported_arches:
        return

    supported_sms = _parse_cuda_arch_sms(supported_arches)
    strict = _strict_cuda_arch_check_enabled()
    if strict or not supported_sms:
        raise RuntimeError(
            f"PyTorch CUDA runtime does not list exact support for {device_name} ({capability_tag}). "
            f"Supported arches: {sorted(supported_arches)}"
        )

    device_sm = int(capability[0]) * 10 + int(capability[1])
    min_supported = supported_sms[0]
    if device_sm < min_supported:
        raise RuntimeError(
            f"PyTorch CUDA runtime does not support {device_name} ({capability_tag}). "
            f"Supported arches: {sorted(supported_arches)}"
        )

    print(
        f"[NVARC notebook] warning: PyTorch arch list does not include exact {capability_tag} for {device_name}; "
        f"continuing because the device is within the supported CUDA generation range. "
        "Set NVARC_STRICT_CUDA_ARCH_CHECK=1 to enforce exact arch matching.",
        flush=True,
    )


def _env_truthy(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "t", "yes", "y", "on"}


def _seq2seq_cuda_required() -> bool:
    return not _env_truthy("NVARC_ALLOW_SEQ2SEQ_CPU")


def _require_healthy_cuda(label: str) -> torch.device:
    try:
        available = bool(torch.cuda.is_available())
    except Exception as exc:
        raise RuntimeError(f"{label}: CUDA availability check failed: {exc}") from exc
    if not available:
        raise RuntimeError(
            f"{label}: CUDA is unavailable. CodeT5 notebook runs require CUDA by default; "
            "set NVARC_ALLOW_SEQ2SEQ_CPU=1 only for an intentional CPU debug run."
        )
    try:
        device = torch.device("cuda")
        _ = torch.empty((1,), device=device)
        torch.cuda.synchronize()
        return device
    except Exception as exc:
        raise RuntimeError(f"{label}: CUDA health check failed: {exc}") from exc


@contextmanager
def _sys_path(path: Path) -> Iterator[None]:
    path_str = str(path)
    inserted = False
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
        inserted = True
    try:
        yield
    finally:
        if inserted:
            try:
                sys.path.remove(path_str)
            except ValueError:
                pass


@contextmanager
def _temporary_env(overrides: dict[str, str]) -> Iterator[None]:
    sentinel = object()
    previous: dict[str, object] = {}
    for key, value in overrides.items():
        previous[key] = os.environ.get(key, sentinel)
        os.environ[key] = value
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is sentinel:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)


def _visible_cuda_device_ids() -> list[str]:
    raw_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw_visible:
        device_ids = [item.strip() for item in raw_visible.split(",") if item.strip()]
        if device_ids:
            return device_ids
    if torch.cuda.is_available():
        try:
            return [str(idx) for idx in range(int(torch.cuda.device_count()))]
        except Exception:
            return ["0"]
    return []


def _settings_section(settings: dict[str, Any], name: str) -> dict[str, Any]:
    section = settings.get(name) if isinstance(settings, dict) else {}
    return section if isinstance(section, dict) else {}


def _coerce_positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _resolve_notebook_worker_processes(settings: dict[str, Any], selected_keys: list[str]) -> int:
    training = _settings_section(settings, "training")
    inference = _settings_section(settings, "inference")
    candidates = [
        inference.get("nvarc_notebook_num_processes"),
        training.get("num_processes"),
        os.environ.get("NVARC_NOTEBOOK_NUM_PROCESSES"),
        os.environ.get("NVARC_NUM_PROCS"),
    ]
    requested = next((value for value in (_coerce_positive_int(raw) for raw in candidates) if value), 1)
    visible_devices = _visible_cuda_device_ids()
    if not visible_devices or not selected_keys:
        return 1
    return max(1, min(int(requested), len(visible_devices), len(selected_keys)))


def _import_external_modules() -> tuple[Any, Any, Any]:
    module_dir = _external_dir()
    if not module_dir.is_dir():
        raise FileNotFoundError(f"Missing extracted NVARC notebook sources: {module_dir}")
    importlib.invalidate_caches()
    with _sys_path(module_dir):
        arc_loader = importlib.import_module("arc_loader")
        arc_solver = importlib.import_module("arc_solver")
        arc_decoder = importlib.import_module("arc_decoder")
    return arc_loader, arc_solver, arc_decoder


def _import_external_loader_decoder() -> tuple[Any, Any]:
    module_dir = _external_dir()
    if not module_dir.is_dir():
        raise FileNotFoundError(f"Missing extracted NVARC notebook sources: {module_dir}")
    importlib.invalidate_caches()
    with _sys_path(module_dir):
        arc_loader = importlib.import_module("arc_loader")
        arc_decoder = importlib.import_module("arc_decoder")
    return arc_loader, arc_decoder


def _bool_env(value: Any, default: bool = False) -> str:
    if value is None:
        return "1" if default else "0"
    if isinstance(value, bool):
        return "1" if value else "0"
    text = str(value).strip().lower()
    return "1" if text in {"1", "true", "yes", "on", "enabled"} else "0"


def _resolve_selection_algorithm(arc_decoder, name: str):
    algo_name = str(name or "score_kgmon").strip().lower()
    for fn in getattr(arc_decoder, "selection_algorithms", []) or []:
        if getattr(fn, "__name__", "").strip().lower() == algo_name:
            return fn
    fallback = getattr(arc_decoder, "score_kgmon", None)
    return fallback if callable(fallback) else None


def _normalize_rerank_score_mode(value: Any) -> str:
    text = str(value or "full").strip().lower()
    if text in {"generation", "generated", "reuse_generation", "reuse_inference", "observed", "beam", "fast"}:
        return "generation"
    if text in {"none", "off", "disabled"}:
        return "none"
    return "full"


def _uses_kgmon_selection(value: Any) -> bool:
    return str(value or "score_kgmon").strip().lower() == "score_kgmon"


def _use_generation_score_rerank(inference_settings: dict[str, Any]) -> bool:
    mode = _normalize_rerank_score_mode(inference_settings.get("nvarc_notebook_rerank_score_mode"))
    return mode == "generation" and _uses_kgmon_selection(
        inference_settings.get("nvarc_notebook_selection_algorithm")
    )


def _finite_score_list(value: Any) -> list[float]:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return []
    if not np.isfinite(score):
        return []
    return [score]


def _to_builtin_grid(grid: Any) -> list[list[int]] | None:
    try:
        if hasattr(grid, "tolist"):
            grid = grid.tolist()
        if is_grid(grid):
            return [[int(cell) for cell in row] for row in grid]
    except Exception:
        return None
    return None


def _is_timeout_like_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, KeyboardInterrupt, SystemExit)):
        return True
    lowered = str(exc).strip().lower()
    return any(
        token in lowered
        for token in (
            "timeout",
            "timed out",
            "time limit",
            "deadline",
            "interrupted",
            "terminated",
            "stop!",
        )
    )


def _positive_limit(value: Any) -> int | None:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        return None
    return limit if limit > 0 else None


def _limit_notebook_dataset_keys(
    dataset: Any,
    *,
    limit: int | None,
    log_prefix: str,
    item_label: str,
    config_path: str,
) -> Any:
    if limit is None:
        return dataset
    keys = list(getattr(dataset, "keys", []) or [])
    if len(keys) <= limit:
        return dataset
    print(
        f"{log_prefix} Limiting {item_label} from {len(keys)} to {limit} "
        f"using {config_path}={limit}.",
        flush=True,
    )
    limited_keys = keys[:limit]
    if hasattr(dataset, "change_keys"):
        try:
            return dataset.change_keys(limited_keys)
        except Exception:
            pass
    limited_dataset = copy.copy(dataset)
    try:
        limited_dataset.keys = list(limited_keys)
    except Exception:
        return dataset
    return limited_dataset


def _build_runner_env(model_path: str, settings: dict[str, Any], subset_path: Path, output_dir: Path) -> dict[str, str]:
    general = settings.get("general") if isinstance(settings, dict) else {}
    training = settings.get("training") if isinstance(settings, dict) else {}
    inference = settings.get("inference") if isinstance(settings, dict) else {}
    if not isinstance(general, dict):
        general = {}
    if not isinstance(training, dict):
        training = {}
    if not isinstance(inference, dict):
        inference = {}
    bitsandbytes = general.get("bitsandbytes") if isinstance(general, dict) else {}
    lora = training.get("lora") if isinstance(training, dict) else {}
    unsloth_cfg = general.get("unsloth") if isinstance(general, dict) else {}
    if not isinstance(bitsandbytes, dict):
        bitsandbytes = {}
    if not isinstance(lora, dict):
        lora = {}
    if not isinstance(unsloth_cfg, dict):
        unsloth_cfg = {}

    max_seq_length = int(general.get("max_length") or 3072)
    train_augs = int(training.get("nvarc_notebook_train_augs") or 16)
    ttt_dataset_mode = str(
        training.get("nvarc_notebook_ttt_dataset_mode")
        or os.environ.get("NVARC_TTT_DATASET_MODE")
        or "direct"
    ).strip().lower()
    train_aug_exact_count = (
        training.get("nvarc_notebook_train_aug_exact_count")
        or os.environ.get("NVARC_TRAIN_AUG_EXACT_COUNT")
        or ""
    )
    max_support_pairs = (
        training.get("nvarc_notebook_max_support_pairs")
        or os.environ.get("NVARC_MAX_SUPPORT_PAIRS")
        or ""
    )
    max_ttt_prompt_tokens = (
        training.get("nvarc_notebook_max_ttt_prompt_tokens")
        or os.environ.get("NVARC_MAX_TTT_PROMPT_TOKENS")
        or ""
    )
    eval_augs = int(inference.get("nvarc_notebook_eval_augs") or 2)
    dfs_batch_size = (
        inference.get("nvarc_notebook_dfs_batch_size")
        or os.environ.get("NVARC_NOTEBOOK_DFS_BATCH_SIZE")
        or inference.get("eval_batch_size")
        or os.environ.get("NVARC_EVAL_BATCH_SIZE")
        or ""
    )
    max_inference_prompt_tokens = (
        inference.get("nvarc_notebook_max_inference_prompt_tokens")
        or os.environ.get("NVARC_MAX_INFERENCE_PROMPT_TOKENS")
        or ""
    )
    load_in_4bit = bool(bitsandbytes.get("load_in_4bit", True))
    use_gradient_checkpointing = bool(training.get("gradient_checkpointing", True))
    use_mixed_precision = bool(training.get("use_fp16") or training.get("use_bf16"))
    optim_name = str(training.get("optimizer") or "adamw").strip().lower()
    inference_backend = _resolve_global_inference_backend(settings)
    if optim_name == "adamw":
        optim_name = "adamw_torch"
    temporary_location = str(unsloth_cfg.get("temporary_location") or "/tmp/unsloth_offload")
    dfs_min_prob = float(inference.get("dfs_min_prob") or 0.2)
    global_adapter_path = _resolve_global_adapter_path(general, inference)

    lora_alpha_value = float(lora.get("alpha") or 64.0)
    if float(lora_alpha_value).is_integer():
        lora_alpha_str = str(int(lora_alpha_value))
    else:
        lora_alpha_str = str(lora_alpha_value)

    env = {
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        "NVARC_DATA_PATH": str(subset_path),
        "NVARC_OUTPUT_DIR": str(output_dir),
        "NVARC_MODEL_PATH": str(model_path),
        "NVARC_TTT_ENABLED": _bool_env(bool(general.get("ttt_enabled", True)), True),
        "NVARC_MAX_SEQ_LENGTH": str(max_seq_length),
        "NVARC_TRAIN_AUGS": str(train_augs),
        "NVARC_TTT_DATASET_MODE": ttt_dataset_mode,
        "NVARC_MAX_SUPPORT_PAIRS": str(max_support_pairs or ""),
        "NVARC_MAX_TTT_PROMPT_TOKENS": str(max_ttt_prompt_tokens or ""),
        "NVARC_EVAL_AUGS": str(eval_augs),
        "NVARC_NOTEBOOK_DFS_BATCH_SIZE": str(dfs_batch_size or ""),
        "NVARC_MAX_INFERENCE_PROMPT_TOKENS": str(max_inference_prompt_tokens or ""),
        "NVARC_LOAD_IN_4BIT": _bool_env(load_in_4bit, True),
        "NVARC_USE_GRADIENT_CHECKPOINTING": _bool_env(use_gradient_checkpointing, True),
        "NVARC_USE_MIXED_PRECISION": _bool_env(use_mixed_precision, False),
        "NVARC_TRAINABLE_FP32": _bool_env(bool(general.get("trainable_fp32")), False),
        "NVARC_LORA_R": str(int(lora.get("r") or 64)),
        "NVARC_LORA_ALPHA": lora_alpha_str,
        "NVARC_ENABLE_EMBED_LORA": _bool_env(bool(general.get("enable_embed_lora")), False),
        "NVARC_LEARNING_RATE": str(float(training.get("learning_rate") or 2e-5)),
        "NVARC_TTT_NUM_TRAIN_EPOCHS": str(int(training.get("num_train_epochs") or 1)),
        "NVARC_TTT_MAX_STEPS": str(int(training.get("max_steps") or -1)),
        "NVARC_TTT_LOSS_MODE": str(training.get("loss_mode") or "standard").strip().lower(),
        "NVARC_NOTEBOOK_DFS_MIN_PROB": format(dfs_min_prob, ".12g"),
        "NVARC_NOTEBOOK_RERANK_ENABLED": _bool_env(
            bool(inference.get("nvarc_notebook_rerank_enabled", True)),
            True,
        ),
        "NVARC_NOTEBOOK_RERANK_SCORE_MODE": _normalize_rerank_score_mode(
            inference.get("nvarc_notebook_rerank_score_mode")
        ),
        "NVARC_NOTEBOOK_SELECTION_ALGORITHM": str(
            inference.get("nvarc_notebook_selection_algorithm") or "score_kgmon"
        ).strip().lower(),
        "NVARC_OPTIM": optim_name,
        "NVARC_UNSLOTH_TEMP": temporary_location,
        "UNSLOTH_DISABLE_STATISTICS": "1",
    }
    if str(train_aug_exact_count).strip():
        env["NVARC_TRAIN_AUG_EXACT_COUNT"] = str(train_aug_exact_count).strip()
    if global_adapter_path is not None:
        env["NVARC_GLOBAL_ADAPTER_PATH"] = str(global_adapter_path)
    return env


def _decode_output_dir(
    *,
    arc_loader,
    arc_decoder,
    output_dir: Path,
    subset_path: Path,
    selected_keys: list[str],
    settings: dict[str, Any],
    result_key_map: dict[str, str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    dataset = arc_loader.ArcDataset.from_file(str(subset_path), keys=selected_keys).split_multi_replies()
    decoder = arc_decoder.ArcDecoder(
        dataset,
        n_guesses=int(settings.get("inference", {}).get("nvarc_notebook_num_guesses", 2) or 2),
    )
    decoded_store_files: list[str] = []
    if output_dir.is_dir():
        decoded_store_files = sorted(path.name for path in output_dir.iterdir() if path.is_file())
        if decoded_store_files:
            decoder.load_decoded_results(str(output_dir))
    inference_settings = settings.get("inference", {}) if isinstance(settings, dict) else {}
    if not isinstance(inference_settings, dict):
        inference_settings = {}
    selection_name = str(inference_settings.get("nvarc_notebook_selection_algorithm") or "score_kgmon")
    if (
        not bool(inference_settings.get("nvarc_notebook_rerank_enabled", True))
        and selection_name.strip().lower() == "score_kgmon"
    ):
        selection_name = "score_beam_only_probmul_3"
    selection_algorithm = _resolve_selection_algorithm(
        arc_decoder,
        selection_name,
    )
    if selection_algorithm is None:
        results = decoder.run_selection_algo()
    else:
        results = decoder.run_selection_algo(selection_algorithm=selection_algorithm)

    raw_pred: dict[str, list[dict[str, Any]]] = {}
    for base_key, guesses in results.items():
        normalized_key = result_key_map.get(base_key, base_key)
        grids: list[list[list[int]]] = []
        texts: list[str] = []
        for guess in guesses[:2]:
            grid = _to_builtin_grid(guess)
            if grid is None:
                continue
            grids.append(grid)
            texts.append(grid_to_nvarc_string(grid))
        if not grids:
            continue
        raw_pred[normalized_key] = [
            {
                "prompt": "[nvarc_notebook_runner]",
                "texts": texts,
                "decoder": {},
                "predecoded_grids": grids,
            }
        ]

    metrics = {
        "decoded_store_files": decoded_store_files,
        "decoded_result_keys": sorted(decoder.decoded_results.keys()),
        "result_keys": sorted(results.keys()),
        "normalized_result_keys": sorted(raw_pred.keys()),
    }
    return raw_pred, metrics


def _collect_output_file_metrics(
    *,
    output_dir: Path,
    selected_keys: list[str],
    raw_pred: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    per_task: dict[str, dict[str, Any]] = {
        str(key): {
            "written_prediction_files": 0,
            "written_prediction_file_examples": [],
            "decoded_prediction_groups": len(raw_pred.get(str(key)) or []),
        }
        for key in selected_keys
    }
    if not output_dir.is_dir():
        return per_task

    for path in sorted(output_dir.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        matched_key: str | None = None
        for key in selected_keys:
            prefix = f"{key}_"
            if name == str(key) or name.startswith(prefix) or name.startswith(f"{key}."):
                matched_key = str(key)
                break
        if matched_key is None:
            continue
        entry = per_task.setdefault(
            matched_key,
            {"written_prediction_files": 0, "written_prediction_file_examples": [], "decoded_prediction_groups": 0},
        )
        entry["written_prediction_files"] = int(entry.get("written_prediction_files") or 0) + 1
        examples = entry.setdefault("written_prediction_file_examples", [])
        if len(examples) < 3:
            examples.append(name)
    return per_task


def _resolve_model_type(settings: dict[str, Any]) -> str:
    general = settings.get("general") if isinstance(settings, dict) else {}
    if not isinstance(general, dict):
        return "causal_lm"
    return str(general.get("model_type") or "causal_lm").strip().lower()


def _resolve_global_inference_backend(settings: dict[str, Any]) -> str:
    inference = settings.get("inference") if isinstance(settings, dict) else {}
    if not isinstance(inference, dict):
        inference = {}
    return str(inference.get("nvarc_notebook_global_inference_backend") or "unsloth").strip().lower()


def _normalize_global_inference_backend(requested_backend: str, capability: tuple[int, int]) -> str:
    backend = str(requested_backend or "unsloth").strip().lower()
    if backend != "vllm":
        return "unsloth"
    if int(capability[0]) < 7:
        print(
            "[NVARC notebook][causal_combined] vLLM backend requested, but compute capability "
            f"{capability} is below the supported threshold. Falling back to Unsloth inference.",
            flush=True,
        )
        return "unsloth"
    if importlib.util.find_spec("vllm") is None:
        print(
            "[NVARC notebook][causal_combined] vLLM backend requested, but the local runtime "
            "does not have vLLM installed. Falling back to Unsloth inference.",
            flush=True,
        )
        return "unsloth"
    return "vllm"


def _build_notebook_key_maps(
    subset_data: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str]]:
    result_key_map: dict[str, str] = {}
    parent_task_map: dict[str, str] = {}
    for key, task in subset_data.items():
        test_examples = list(task.get("test", []) or []) if isinstance(task, dict) else []
        if len(test_examples) == 1:
            split_key = f"{key}_0"
            result_key_map[split_key] = key
            parent_task_map[split_key] = key
            continue
        for idx in range(len(test_examples)):
            split_key = f"{key}_{idx}"
            result_key_map[split_key] = split_key
            parent_task_map[split_key] = key
    return result_key_map, parent_task_map


def _split_task_item_key(task_key: str) -> tuple[str, int | None]:
    base, sep, tail = str(task_key).rpartition("_")
    if sep and tail.isdigit():
        return base, int(tail)
    return str(task_key), None


def _collapse_itemized_subset_for_notebook(
    all_task_data: dict[str, Any],
    selected_keys: list[str],
) -> tuple[dict[str, Any], list[str], dict[str, str]]:
    """Rebuild base challenge records from itemized pipeline task keys.

    The main pipeline represents multi-test challenges as ``challenge_0``,
    ``challenge_1``, ... so generic models can process each item independently.
    The original NVARC notebook queues the base challenge once, runs one TTT
    pass, then splits multi-test inference outputs afterward. This adapter
    preserves that behavior while mapping decoded ``challenge_i`` outputs back
    to the pipeline's item keys.
    """
    grouped: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for task_key in selected_keys:
        task = all_task_data.get(task_key)
        if not isinstance(task, dict):
            continue
        base_key, original_test_idx = _split_task_item_key(str(task_key))
        if base_key not in grouped:
            grouped[base_key] = {
                "train": copy.deepcopy(list(task.get("train", []) or [])),
                "tests": {},
            }
            order.append(base_key)
        tests = grouped[base_key]["tests"]
        test_examples = list(task.get("test", []) or [])
        if original_test_idx is None:
            for idx, test_example in enumerate(test_examples):
                output_key = str(task_key) if len(test_examples) == 1 else f"{base_key}_{idx}"
                tests[idx] = (copy.deepcopy(test_example), output_key)
        elif test_examples:
            tests[original_test_idx] = (copy.deepcopy(test_examples[0]), str(task_key))

    subset_data: dict[str, Any] = {}
    result_key_map: dict[str, str] = {}
    notebook_keys: list[str] = []
    for base_key in order:
        entry = grouped[base_key]
        tests_by_idx = entry.get("tests") or {}
        if not tests_by_idx:
            continue
        ordered_tests = sorted(tests_by_idx.items(), key=lambda item: int(item[0]))
        subset_data[base_key] = {
            "train": entry.get("train", []),
            "test": [copy.deepcopy(test_example) for _, (test_example, _) in ordered_tests],
        }
        notebook_keys.append(base_key)
        for new_idx, (_, (_, output_key)) in enumerate(ordered_tests):
            result_key_map[f"{base_key}_{new_idx}"] = output_key
    return subset_data, notebook_keys, result_key_map


class _Seq2SeqNotebookFormatter:
    def __init__(self, tokenizer, *, max_target_length: int):
        self.tokenizer = tokenizer
        self.max_target_length = max(1, int(max_target_length or 1))

    def fmt_query(self, query) -> str:
        text = " test"
        if isinstance(query, list) and query:
            test_item = query[0]
            if isinstance(test_item, dict) and is_grid(test_item.get("input")):
                grid_text = grid_to_string(test_item["input"])
                if grid_text:
                    return f"{text} tinput1 {grid_text} toutput1 "
        return f"{text} tinput1 [missing_input] toutput1 "

    def fmt_reply(self, reply) -> str:
        if not isinstance(reply, list) or not reply:
            return ""
        grid = reply[0]
        if not is_grid(grid):
            return ""
        return f" {output_prefix(grid)}{grid_to_string(grid)}."

    def fmt_train(self, train, last_is_challenge: bool = False) -> str:
        train_examples = list(train) if isinstance(train, list) else []
        challenge_example = None
        if last_is_challenge and train_examples:
            challenge_example = train_examples[-1]
            train_examples = train_examples[:-1]

        prompt = "solve: train"
        valid_count = 0
        for example in train_examples:
            if not (isinstance(example, dict) and is_grid(example.get("input")) and is_grid(example.get("output"))):
                continue
            valid_count += 1
            prompt += f" input{valid_count} {grid_to_string(example['input'])}"
            prompt += f" output{valid_count} {output_prefix(example['output'])}{grid_to_string(example['output'])}."
        if valid_count == 0:
            prompt += " [no_valid_train_examples]"
        if challenge_example is not None and isinstance(challenge_example, dict):
            prompt += self.fmt_query([{"input": challenge_example.get("input")}])
            if is_grid(challenge_example.get("output")):
                prompt += self.fmt_reply([challenge_example["output"]])
        return prompt

    def max_new_tokens(self) -> int:
        return self.max_target_length


def _build_seq2seq_ttt_dataset(dataset) -> Any:
    queries: dict[str, Any] = {}
    replies: dict[str, Any] = {}
    keys: list[str] = []
    for base_key in dataset.keys:
        train_examples = list(dataset.queries[base_key].get("train", []) or [])
        if len(train_examples) < 2:
            continue
        for idx, held_out in enumerate(train_examples):
            support_examples = [example for j, example in enumerate(train_examples) if j != idx]
            ttt_key = f"{base_key}.ttt{idx}"
            queries[ttt_key] = {
                "train": support_examples,
                "test": [{"input": held_out["input"]}],
            }
            replies[ttt_key] = [held_out["output"]]
            keys.append(ttt_key)
    if not keys:
        raise RuntimeError("Unable to build supervised TTT dataset from puzzle training examples.")
    return dataset.__class__(queries=queries, replies=replies, keys=keys)


def _normalize_notebook_ttt_dataset_mode(value: Any, *, default: str = "leave_one_out") -> str:
    mode = str(value or default).strip().lower().replace("-", "_")
    aliases = {
        "original": "direct",
        "task": "direct",
        "task_prompt": "direct",
        "full_prompt": "direct",
        "loo": "leave_one_out",
        "leaveout": "leave_one_out",
        "leave_one": "leave_one_out",
        "holdout": "leave_one_out",
        "hold_one_out": "leave_one_out",
    }
    mode = aliases.get(mode, mode)
    if mode not in {"direct", "leave_one_out"}:
        return default
    return mode


def _notebook_ttt_dataset_mode(training: dict[str, Any], *, default: str = "leave_one_out") -> str:
    return _normalize_notebook_ttt_dataset_mode(
        training.get("nvarc_notebook_ttt_dataset_mode")
        or os.environ.get("NVARC_TTT_DATASET_MODE"),
        default=default,
    )


def _notebook_train_aug_exact_count(training: dict[str, Any]) -> int | None:
    raw = training.get("nvarc_notebook_train_aug_exact_count") or os.environ.get("NVARC_TRAIN_AUG_EXACT_COUNT")
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _notebook_max_support_pairs(training: dict[str, Any]) -> int | None:
    raw = training.get("nvarc_notebook_max_support_pairs") or os.environ.get("NVARC_MAX_SUPPORT_PAIRS")
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _notebook_positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _limit_notebook_support_pairs(dataset: Any, max_support_pairs: int | None) -> Any:
    if not max_support_pairs:
        return dataset
    if hasattr(dataset, "limit_train_examples"):
        return dataset.limit_train_examples(max_support_pairs)
    return dataset


def _merge_notebook_prompt_batches(batches: list[list[str]], max_batch_size: int | None) -> list[list[str]]:
    if not max_batch_size:
        return batches
    max_batch_size = max(1, int(max_batch_size))
    merged: list[list[str]] = []
    current: list[str] = []
    for batch in batches:
        batch = list(batch)
        if not batch:
            continue
        if current and len(current) + len(batch) > max_batch_size:
            merged.append(current)
            current = []
        if len(batch) > max_batch_size:
            for start in range(0, len(batch), max_batch_size):
                merged.append(batch[start : start + max_batch_size])
            continue
        current.extend(batch)
    if current:
        merged.append(current)
    return merged


def _augment_notebook_ttt_dataset(
    dataset: Any,
    *,
    train_aug_count: int,
    train_aug_exact_count: int | None,
    shfl_keys: bool,
    seed: int,
) -> Any:
    if hasattr(dataset, "augment_count"):
        return dataset.augment_count(
            exact_count=train_aug_exact_count,
            permute_n=train_aug_count,
            shfl_keys=shfl_keys,
            seed=seed,
        )
    return dataset.augment(n=train_aug_count, shfl_keys=shfl_keys, seed=seed)


def _autocast_context(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _is_nonfinite_error(exc: BaseException) -> bool:
    lowered = str(exc).lower()
    return any(token in lowered for token in ("non-finite", "nonfinite", "nan", "inf"))


def _capture_model_state(model) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def _restore_model_state(model, base_state: dict[str, torch.Tensor]) -> None:
    model.load_state_dict(base_state, strict=True)


def _tokenize_targets(tokenizer, texts: list[str], *, max_length: int):
    try:
        return tokenizer(
            text_target=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
    except TypeError:
        ctx = tokenizer.as_target_tokenizer() if hasattr(tokenizer, "as_target_tokenizer") else nullcontext()
        with ctx:
            return tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )


def _prepare_seq2seq_rows(dataset, formatter: _Seq2SeqNotebookFormatter, tokenizer, *, max_input_length: int, max_target_length: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for sample in dataset.as_list(formatter):
        prompt = str(sample.get("input") or "")
        target = str(sample.get("reply") or "")
        if not prompt or not target:
            continue
        prompt_len = len(tokenizer.encode(prompt, add_special_tokens=True))
        target_len = len(tokenizer.encode(target, add_special_tokens=True))
        if prompt_len > max_input_length or target_len > max_target_length:
            continue
        rows.append({"prompt": prompt, "correct_answer": target})
    return rows


def _shift_causal_lm_tensors(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return logits[:, :-1, :].contiguous(), labels[:, 1:].contiguous()


def _build_causal_notebook_loss_trainer_class(base_trainer_cls, *, training_settings: dict[str, Any], tokenizer):
    loss_mode = str(training_settings.get("loss_mode") or "standard").strip().lower()
    loss_variant = str(training_settings.get("loss_variant") or "standard").strip().lower()
    label_smoothing = float(training_settings.get("label_smoothing") or 0.0)
    focal_gamma = float(training_settings.get("focal_gamma") or 2.0)
    focal_alpha = training_settings.get("focal_alpha")
    focal_gamma_scaling_enabled = bool(training_settings.get("focal_gamma_scaling_enabled", False))
    focal_gamma_start = float(training_settings.get("focal_gamma_start") or focal_gamma)
    focal_gamma_end = float(training_settings.get("focal_gamma_end") or focal_gamma)
    eos_weight = float(training_settings.get("eos_weight") or 1.0)
    position_weight_scheme = str(training_settings.get("position_weight_scheme") or "none")
    position_weight_max = float(training_settings.get("position_weight_max") or 1.0)

    class _NotebookCausalLossTrainer(base_trainer_cls):
        def _get_scaled_focal_gamma(self) -> float:
            current_lr = float(getattr(getattr(self, "args", None), "learning_rate", 0.0) or 0.0)
            optimizer = getattr(self, "optimizer", None)
            if optimizer is not None and getattr(optimizer, "param_groups", None):
                current_lr = float(optimizer.param_groups[0].get("lr", current_lr) or current_lr)
            initial_lr = float(getattr(getattr(self, "args", None), "learning_rate", current_lr) or current_lr)
            return scaled_focal_gamma(
                focal_gamma=focal_gamma,
                focal_gamma_scaling_enabled=focal_gamma_scaling_enabled,
                focal_gamma_start=focal_gamma_start,
                focal_gamma_end=focal_gamma_end,
                initial_lr=initial_lr,
                current_lr=current_lr,
            )

        def compute_loss(self, model, inputs, return_outputs: bool = False, **kwargs):
            prepare_inputs = getattr(self, "_prepare_inputs", None)
            if callable(prepare_inputs):
                inputs = prepare_inputs(inputs)
            labels = inputs.get("labels")
            model_inputs = {key: value for key, value in inputs.items() if key != "labels"}
            if labels is not None and loss_mode == "selective":
                if int(labels.shape[0]) != 1:
                    raise RuntimeError("Selective causal notebook loss requires per-device train batch size 1.")
                label_positions = torch.nonzero(labels[0] != -100, as_tuple=False).flatten()
                label_positions = label_positions[label_positions > 0]
                if int(label_positions.numel()) <= 0:
                    raise RuntimeError("Selective causal notebook loss found no supervised assistant positions.")
                logit_positions = label_positions - 1
                targets = labels[0, label_positions].contiguous()
                outputs = model(**model_inputs, logits_to_keep=logit_positions)
                logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
                loss = torch.nn.functional.cross_entropy(logits[0].float(), targets, reduction="mean")
                if hasattr(loss, "clone"):
                    loss = loss.clone()
                accelerator = getattr(self, "accelerator", None)
                if accelerator is not None and getattr(accelerator, "num_processes", 1) > 1:
                    loss = loss * accelerator.num_processes
                if return_outputs:
                    if isinstance(outputs, dict):
                        outputs["loss"] = loss
                    else:
                        outputs.loss = loss
                    return loss, outputs
                return loss
            outputs = model(**model_inputs)
            if labels is None:
                loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
                if hasattr(loss, "clone"):
                    loss = loss.clone()
                accelerator = getattr(self, "accelerator", None)
                if accelerator is not None and getattr(accelerator, "num_processes", 1) > 1:
                    loss = loss * accelerator.num_processes
                return (loss, outputs) if return_outputs else loss

            logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
            logits, labels = _shift_causal_lm_tensors(logits, labels)
            if logits.size(1) == 0 or labels.size(1) == 0:
                raise ValueError("Causal notebook loss received sequences too short for next-token supervision.")

            if loss_variant == "focal":
                per_token = token_focal_loss(
                    logits,
                    labels,
                    gamma=self._get_scaled_focal_gamma(),
                    alpha=focal_alpha,
                )
            elif loss_variant == "standard":
                per_token = token_ce_loss(logits, labels, label_smoothing=label_smoothing)
            else:
                raise ValueError(
                    f"Unsupported causal notebook loss_variant '{loss_variant}'. Expected 'standard' or 'focal'."
                )
            weights = token_loss_weights(
                labels,
                tokenizer,
                eos_weight=eos_weight,
                pos_scheme=position_weight_scheme,
                pos_max=position_weight_max,
            )
            loss = (per_token * weights).sum() / torch.clamp(weights.sum(), min=1.0)
            if hasattr(loss, "clone"):
                loss = loss.clone()
            accelerator = getattr(self, "accelerator", None)
            if accelerator is not None and getattr(accelerator, "num_processes", 1) > 1:
                loss = loss * accelerator.num_processes
            if return_outputs:
                if isinstance(outputs, dict):
                    outputs["loss"] = loss
                else:
                    outputs.loss = loss
                return loss, outputs
            return loss

    return _NotebookCausalLossTrainer


def _build_seq2seq_batches(eval_ds) -> list[list[str]]:
    base_key_to_subkeys: dict[str, list[str]] = {}
    for subkey in sorted(eval_ds.keys):
        base_key = subkey.split(".")[0]
        base_key_to_subkeys.setdefault(base_key, []).append(subkey)

    batches: list[list[str]] = []
    for _, subkeys in sorted(base_key_to_subkeys.items()):
        for offsets in ([0, 4], [2, 6], [8, 12], [10, 14]):
            batch: list[str] = []
            for offset in offsets:
                batch.extend(subkeys[offset : offset + 2])
            if batch:
                batches.append(batch)
    return batches


def _build_causal_notebook_batches(eval_ds) -> list[list[str]]:
    base_key_to_subkeys: dict[str, list[str]] = {}
    for subkey in sorted(eval_ds.keys):
        base_key = subkey.split(".")[0]
        base_key_to_subkeys.setdefault(base_key, []).append(subkey)

    batches: list[list[str]] = []
    for _, subkeys in sorted(base_key_to_subkeys.items()):
        for offsets in ([0, 4], [2, 6], [8, 12], [10, 14]):
            batch: list[str] = []
            for offset in offsets:
                batch.extend(subkeys[offset : offset + 2])
            if batch:
                batches.append(batch)
    return batches


def _score_causal_notebook_candidate(
    *,
    arc_loader,
    arc_solver,
    formatter,
    tokenizer,
    model,
    base_key: str,
    base_task: dict[str, Any],
    solution_grid: Any,
    max_input_length: int,
    aug_limit: int = 0,
    score_batch_size: int = 4,
    max_support_pairs: int | None = None,
) -> list[float]:
    aug_queries, aug_answers = _prepare_causal_notebook_score_payload(
        arc_loader=arc_loader,
        formatter=formatter,
        base_key=base_key,
        base_task=base_task,
        solution_grid=solution_grid,
        max_input_length=max_input_length,
        aug_limit=aug_limit,
        max_support_pairs=max_support_pairs,
    )

    augmented_scores: list[float] = []
    effective_batch_size = max(1, int(score_batch_size))
    for start in range(0, len(aug_queries), effective_batch_size):
        augmented_scores.extend(
            arc_solver.calc_scores(
                aug_queries[start : start + effective_batch_size],
                aug_answers[start : start + effective_batch_size],
                tokenizer,
                model,
            )
        )
    return augmented_scores


def _prepare_causal_notebook_score_payload(
    *,
    arc_loader,
    formatter,
    base_key: str,
    base_task: dict[str, Any],
    solution_grid: Any,
    max_input_length: int,
    aug_limit: int = 0,
    max_support_pairs: int | None = None,
) -> tuple[list[str], list[str]]:
    aug_dataset = arc_loader.ArcDataset(
        keys=[base_key],
        queries={base_key: base_task},
        replies={base_key: [np.asarray(solution_grid).tolist()]},
    )
    aug_dataset = aug_dataset.augment(seed=hash(base_key) % 1024**2)
    aug_dataset = _limit_notebook_support_pairs(aug_dataset, max_support_pairs)
    aug_dataset = aug_dataset.cut_to_len(
        formatter=formatter,
        name="input",
        max_len=max_input_length,
    )
    aug_queries: list[str] = []
    aug_answers: list[str] = []
    for augmented_sample in aug_dataset.as_list(formatter):
        aug_queries.append(augmented_sample["input"])
        aug_answers.append(augmented_sample["reply"])
    if aug_limit > 0:
        aug_queries = aug_queries[:aug_limit]
        aug_answers = aug_answers[:aug_limit]
    return aug_queries, aug_answers


def _score_causal_notebook_candidates_batched(
    *,
    arc_loader,
    arc_solver,
    formatter,
    tokenizer,
    model,
    requests: list[dict[str, Any]],
    max_input_length: int,
    aug_limit: int = 0,
    score_batch_size: int = 16,
    max_support_pairs: int | None = None,
) -> dict[Any, list[float]]:
    if not requests:
        return {}

    request_slices: list[tuple[Any, int, int]] = []
    flat_queries: list[str] = []
    flat_answers: list[str] = []
    for request in requests:
        aug_queries, aug_answers = _prepare_causal_notebook_score_payload(
            arc_loader=arc_loader,
            formatter=formatter,
            base_key=str(request["base_key"]),
            base_task=request["base_task"],
            solution_grid=request["solution_grid"],
            max_input_length=max_input_length,
            aug_limit=aug_limit,
            max_support_pairs=max_support_pairs,
        )
        start = len(flat_queries)
        flat_queries.extend(aug_queries)
        flat_answers.extend(aug_answers)
        request_slices.append((request["grid_key"], start, len(aug_queries)))

    flat_scores: list[float] = []
    effective_batch_size = max(1, int(score_batch_size))
    with tqdm(
        total=len(flat_queries),
        desc="[NVARC notebook][causal_combined] Notebook scoring",
        unit="aug",
        leave=True,
        dynamic_ncols=True,
        disable=len(flat_queries) <= 0,
    ) as scoring_pbar:
        start = 0
        while start < len(flat_queries):
            end = min(start + effective_batch_size, len(flat_queries))
            try:
                flat_scores.extend(
                    arc_solver.calc_scores(
                        flat_queries[start:end],
                        flat_answers[start:end],
                        tokenizer,
                        model,
                    )
                )
            except RuntimeError as exc:
                oom_error_type = getattr(torch, "OutOfMemoryError", None)
                is_oom = (
                    (oom_error_type is not None and isinstance(exc, oom_error_type))
                    or "out of memory" in str(exc).lower()
                )
                if not is_oom or effective_batch_size <= 1:
                    raise
                smaller_batch_size = max(1, effective_batch_size // 2)
                print(
                    "[NVARC notebook][causal_combined] "
                    f"Notebook scoring OOM at batch_size={effective_batch_size}; retrying with batch_size={smaller_batch_size}",
                    flush=True,
                )
                with suppress(Exception):
                    torch.cuda.empty_cache()
                gc.collect()
                effective_batch_size = smaller_batch_size
                continue
            scoring_pbar.update(end - start)
            start = end

    scored_requests: dict[Any, list[float]] = {}
    for grid_key, start, length in request_slices:
        scored_requests[grid_key] = list(flat_scores[start : start + length])
    return scored_requests


def _write_causal_inference_debug_artifact(
    *,
    debug_dir: Path,
    subkey: str,
    task_base: str,
    scored_beams: list[tuple[float, list[int]]],
    tokenizer,
) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    for beam_score, beam_tokens in scored_beams[:3]:
        decoded_preview = ""
        try:
            tokens_to_decode = beam_tokens[:-1] if len(beam_tokens) > 1 else beam_tokens
            decoded_preview = str(tokenizer.decode(tokens_to_decode))
        except Exception:
            decoded_preview = ""
        samples.append(
            {
                "beam_score": float(beam_score),
                "token_count": len(beam_tokens),
                "decoded_preview": decoded_preview[:400],
            }
        )
    payload = {
        "subkey": subkey,
        "task_base": task_base,
        "beam_count": len(scored_beams),
        "candidate_samples": samples,
    }
    (debug_dir / f"{subkey}.json").write_text(json.dumps(payload, indent=2))


def _load_causal_notebook_model(
    *,
    arc_solver,
    model_path: str,
    max_seq_length: int,
    load_in_4bit: bool,
    use_gradient_checkpointing: bool,
    peft_params: dict[str, Any] | None,
    adapter_path: Path | None = None,
):
    model, tokenizer = arc_solver.FastLanguageModel.from_pretrained(
        model_name=model_path,
        full_finetuning=False,
        load_in_4bit=load_in_4bit,
        local_files_only=True,
        use_gradient_checkpointing=use_gradient_checkpointing,
        max_seq_length=max_seq_length,
    )
    if peft_params and adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
    elif peft_params:
        model = arc_solver.FastLanguageModel.get_peft_model(model, **peft_params)
    elif adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def _load_causal_notebook_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _resolve_global_adapter_path(general: dict[str, Any], inference: dict[str, Any]) -> Path | None:
    raw_path = (
        inference.get("global_adapter_path")
        or inference.get("adapter_path")
        or general.get("global_adapter_path")
        or general.get("adapter_path")
    )
    if not raw_path:
        return None
    adapter_path = Path(str(raw_path)).expanduser().resolve()
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"NVARC notebook global adapter path does not exist: {adapter_path}")
    return adapter_path


def _configure_arc_solver_token_ids(arc_solver, tokenizer) -> None:
    def single_token(text: str) -> int:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) != 1:
            raise RuntimeError(f"NVARC notebook token {text!r} encoded to {token_ids}, expected one token.")
        return int(token_ids[0])

    arc_vocab = {str(digit): single_token(str(digit)) for digit in range(10)}
    arc_vocab["Ċ"] = single_token("\n")
    arc_vocab["<|im_end|>"] = single_token("<|im_end|>")
    arc_solver.ARC_VOCAB = arc_vocab
    arc_solver.ARC_TOKENS = list(arc_vocab.values())
    arc_solver.EOS_ID = int(arc_vocab["<|im_end|>"])
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is not None:
        arc_solver.PAD_ID = int(pad_token_id)
    print(
        "[NVARC notebook] configured ARC token ids: "
        f"digits={[arc_vocab[str(digit)] for digit in range(10)]}, "
        f"newline={arc_vocab['Ċ']}, im_end={arc_vocab['<|im_end|>']}, pad={arc_solver.PAD_ID}",
        flush=True,
    )


def _valid_arc_shape(shape: Any) -> tuple[int, int] | None:
    if not isinstance(shape, tuple) or len(shape) != 2:
        return None
    try:
        rows = int(shape[0])
        cols = int(shape[1])
    except (TypeError, ValueError):
        return None
    if 1 <= rows <= 30 and 1 <= cols <= 30:
        return rows, cols
    return None


def _append_unique_shape(shapes: list[tuple[int, int]], shape: Any) -> None:
    valid_shape = _valid_arc_shape(shape)
    if valid_shape is not None and valid_shape not in shapes:
        shapes.append(valid_shape)


def _shape_forced_candidates_for_subkey(eval_ds, subkey: str, *, max_shapes: int = 8) -> list[tuple[int, int]]:
    query = eval_ds.queries.get(subkey) or {}
    train_examples = list(query.get("train") or [])
    test_examples = list(query.get("test") or [])
    test_input = test_examples[0].get("input") if test_examples else None
    test_shape = _valid_arc_shape(tuple(np.asarray(test_input).shape)) if test_input is not None else None

    shapes: list[tuple[int, int]] = []
    output_shape_counts: dict[tuple[int, int], int] = defaultdict(int)
    matching_output_shapes: list[tuple[int, int]] = []

    for example in train_examples:
        input_shape = _valid_arc_shape(tuple(np.asarray(example.get("input")).shape))
        output_shape = _valid_arc_shape(tuple(np.asarray(example.get("output")).shape))
        if output_shape is not None:
            output_shape_counts[output_shape] += 1
            if input_shape == test_shape and output_shape not in matching_output_shapes:
                matching_output_shapes.append(output_shape)

    for shape in matching_output_shapes:
        _append_unique_shape(shapes, shape)
    if test_shape is not None:
        _append_unique_shape(shapes, test_shape)
        _append_unique_shape(shapes, (test_shape[1], test_shape[0]))
    for shape, _count in sorted(output_shape_counts.items(), key=lambda item: (-item[1], item[0][0] * item[0][1])):
        _append_unique_shape(shapes, shape)
    for example in train_examples:
        _append_unique_shape(shapes, tuple(np.asarray(example.get("input")).shape))

    return shapes[:max_shapes]


def _log_prob_for_token(logits: torch.Tensor, token_id: int) -> float:
    logits = logits.float()
    log_prob = logits[..., int(token_id)] - torch.logsumexp(logits, dim=-1)
    return float(log_prob.detach().cpu().item())


def _choose_digit_token(logits: torch.Tensor, digit_token_ids: list[int]) -> int:
    digit_ids = torch.tensor(digit_token_ids, device=logits.device, dtype=torch.long)
    digit_logits = logits.index_select(-1, digit_ids)
    best_idx = int(torch.argmax(digit_logits, dim=-1).detach().cpu().item())
    return int(digit_token_ids[best_idx])


def _advance_causal_cache(arc_solver, model, token_id: int, *, cache, pos: int):
    input_device = arc_solver._resolve_input_device(model)
    outputs = arc_solver._forward_with_token_inputs(
        model,
        torch.tensor([[int(token_id)]], device=input_device, dtype=torch.long),
        position_ids=torch.full((1, 1), int(pos), device=input_device),
        past_key_values=cache,
        use_cache=True,
    )
    return outputs.logits[:, -1], outputs.past_key_values


def _shape_token_pattern(rows: int, cols: int, *, newline_id: int, eos_id: int) -> list[list[int]]:
    pattern: list[list[int]] = []
    for row in range(rows):
        for _col in range(cols):
            pattern.append([])
        if row < rows - 1:
            pattern.append([newline_id])
    pattern.append([eos_id])
    return pattern


def _grid_to_notebook_reply_tokens(tokenizer, grid: np.ndarray) -> list[int]:
    rows = []
    for row in np.asarray(grid, dtype=int).tolist():
        rows.append("".join(str(int(cell)) for cell in row))
    return [int(token_id) for token_id in tokenizer.encode("\n".join(rows) + "<|im_end|>", add_special_tokens=False)]


def _large_shape_heuristic_beams(eval_ds, subkey: str, shape: tuple[int, int], tokenizer) -> list[tuple[float, list[int]]]:
    query = eval_ds.queries.get(subkey) or {}
    test_examples = list(query.get("test") or [])
    train_examples = list(query.get("train") or [])
    rows, cols = shape
    arrays: list[np.ndarray] = []

    if test_examples:
        test_input = np.asarray(test_examples[0].get("input"), dtype=int)
        if test_input.shape == shape:
            arrays.append(test_input)

    train_output_values: list[int] = []
    for example in train_examples:
        output = np.asarray(example.get("output"), dtype=int)
        if output.ndim == 2:
            train_output_values.extend(int(value) for value in output.reshape(-1).tolist())
    if train_output_values:
        values, counts = np.unique(np.asarray(train_output_values, dtype=int), return_counts=True)
        fill_color = int(values[int(np.argmax(counts))])
    else:
        fill_color = 0
    arrays.append(np.full((rows, cols), fill_color, dtype=int))
    if fill_color != 0:
        arrays.append(np.zeros((rows, cols), dtype=int))

    beams: list[tuple[float, list[int]]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for rank, array in enumerate(arrays):
        key = tuple(tuple(int(cell) for cell in row) for row in array.tolist())
        if key in seen:
            continue
        seen.add(key)
        beams.append((0.5 + 0.25 * rank, _grid_to_notebook_reply_tokens(tokenizer, array)))
    return beams


@torch.no_grad()
def _generate_shape_forced_causal_candidates(
    *,
    arc_solver,
    model,
    eval_ds,
    formatter,
    tokenizer,
    subkeys: list[str],
    prefix_tokens: list[list[int]],
    max_new_tokens: int,
    num_return_sequences: int,
    end_time: float,
) -> list[tuple[int, list[tuple[float, list[int]]]]]:
    from transformers import LogitsProcessor, LogitsProcessorList

    class ShapeConstraintLogitsProcessor(LogitsProcessor):
        def __init__(
            self,
            *,
            prompt_len: int,
            pattern: list[list[int]],
            digit_token_ids: list[int],
        ) -> None:
            self.prompt_len = int(prompt_len)
            self.pattern = pattern
            self.digit_token_ids = [int(token_id) for token_id in digit_token_ids]

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            step = int(input_ids.shape[1]) - self.prompt_len
            if 0 <= step < len(self.pattern):
                allowed = self.pattern[step] or self.digit_token_ids
            else:
                allowed = self.digit_token_ids
            masked = torch.full_like(scores, -torch.inf)
            allowed_ids = torch.tensor(allowed, device=scores.device, dtype=torch.long)
            masked.index_copy_(1, allowed_ids, scores.index_select(1, allowed_ids))
            return masked

    arc_vocab = getattr(arc_solver, "ARC_VOCAB")
    digit_token_ids = [int(arc_vocab[str(digit)]) for digit in range(10)]
    newline_id = int(arc_vocab["Ċ"])
    eos_id = int(getattr(arc_solver, "EOS_ID"))
    pad_id = int(getattr(tokenizer, "pad_token_id", None) or getattr(arc_solver, "PAD_ID", eos_id) or eos_id)
    try:
        requested_shape_limit = int(os.getenv("NVARC_NOTEBOOK_SHAPE_CANDIDATES", "0") or 0)
    except (TypeError, ValueError):
        requested_shape_limit = 0
    if requested_shape_limit <= 0:
        requested_shape_limit = int(num_return_sequences) + 1
    max_shapes = max(1, min(8, requested_shape_limit))
    try:
        heuristic_large_shape_cells = int(os.getenv("NVARC_NOTEBOOK_HEURISTIC_LARGE_SHAPE_CELLS", "400") or 400)
    except (TypeError, ValueError):
        heuristic_large_shape_cells = 400
    heuristic_large_shape_cells = max(0, heuristic_large_shape_cells)
    try:
        shape_batch_size = int(os.getenv("NVARC_NOTEBOOK_SHAPE_BATCH_SIZE", "8") or 8)
    except (TypeError, ValueError):
        shape_batch_size = 8
    shape_batch_size = max(1, min(32, shape_batch_size))
    shape_groups: dict[tuple[int, int], list[tuple[int, str, list[int], int]]] = defaultdict(list)
    beams_by_batch: dict[int, list[tuple[float, list[int]]]] = defaultdict(list)
    for batch_id, (subkey, tokens) in enumerate(zip(subkeys, prefix_tokens, strict=False)):
        if time.time() > end_time:
            raise TimeoutError("Causal notebook runner timeout during shape-forced inference.")
        shapes = _shape_forced_candidates_for_subkey(eval_ds, subkey, max_shapes=max_shapes)
        for shape_rank, (rows, cols) in enumerate(shapes):
            pattern = _shape_token_pattern(rows, cols, newline_id=newline_id, eos_id=eos_id)
            if len(pattern) > max_new_tokens:
                continue
            if heuristic_large_shape_cells and rows * cols > heuristic_large_shape_cells:
                for beam_score, beam_tokens in _large_shape_heuristic_beams(eval_ds, subkey, (rows, cols), tokenizer):
                    beams_by_batch[batch_id].append((beam_score + 0.25 * float(shape_rank), beam_tokens))
            else:
                shape_groups[(rows, cols)].append((batch_id, subkey, tokens, shape_rank))

    input_device = arc_solver._resolve_input_device(model)
    for (rows, cols), items in shape_groups.items():
        if time.time() > end_time:
            raise TimeoutError("Causal notebook runner timeout during shape-forced inference.")
        pattern = _shape_token_pattern(rows, cols, newline_id=newline_id, eos_id=eos_id)
        target_token_count = len(pattern)
        digit_steps = max(1, sum(1 for allowed in pattern if not allowed))
        for start in range(0, len(items), shape_batch_size):
            chunk = items[start : start + shape_batch_size]
            prompt_len = max(len(tokens) for _batch_id, _subkey, tokens, _shape_rank in chunk)
            padded_tokens = [
                [pad_id] * (prompt_len - len(tokens)) + list(tokens)
                for _batch_id, _subkey, tokens, _shape_rank in chunk
            ]
            attention_rows = [
                [0] * (prompt_len - len(tokens)) + [1] * len(tokens)
                for _batch_id, _subkey, tokens, _shape_rank in chunk
            ]
            input_ids = torch.tensor(padded_tokens, device=input_device, dtype=torch.long)
            attention_mask = torch.tensor(attention_rows, device=input_device, dtype=torch.long)
            processor = ShapeConstraintLogitsProcessor(
                prompt_len=prompt_len,
                pattern=pattern,
                digit_token_ids=digit_token_ids,
            )
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=target_token_count,
                min_new_tokens=target_token_count,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                logits_processor=LogitsProcessorList([processor]),
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            generated = outputs.sequences[:, prompt_len:].detach().cpu().tolist()
            for row_idx, (batch_id, _subkey, _tokens, shape_rank) in enumerate(chunk):
                out_tokens = [int(token_id) for token_id in generated[row_idx]]
                nll = 0.0
                for score_tensor, token_id in zip(outputs.scores, out_tokens, strict=False):
                    score_row = score_tensor[row_idx].float()
                    nll -= _log_prob_for_token(score_row, token_id)
                if formatter.convert_tokens_to_array(out_tokens) is not None:
                    beam_score = (float(nll) / float(digit_steps)) + (0.25 * float(shape_rank))
                    beams_by_batch[batch_id].append((beam_score, out_tokens))

    result: list[tuple[int, list[tuple[float, list[int]]]]] = []
    for batch_id in sorted(beams_by_batch):
        beams = beams_by_batch[batch_id]
        if beams:
            beams.sort(key=lambda item: item[0])
            deduped: list[tuple[float, list[int]]] = []
            seen_arrays: set[tuple[tuple[int, ...], ...]] = set()
            for beam_score, beam_tokens in beams:
                array = formatter.convert_tokens_to_array(beam_tokens)
                if array is None:
                    continue
                key = tuple(tuple(int(cell) for cell in row) for row in np.asarray(array).tolist())
                if key in seen_arrays:
                    continue
                seen_arrays.add(key)
                deduped.append((beam_score, beam_tokens))
            result.append((batch_id, deduped))

    return result


def _clone_peft_weights(arc_solver, model) -> dict[str, torch.Tensor]:
    state = arc_solver.get_peft_model_state_dict(model, adapter_name="default")
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def _resolve_vllm_runtime_settings() -> dict[str, Any]:
    tensor_parallel_size = max(1, int(os.getenv("NVARC_VLLM_TENSOR_PARALLEL_SIZE", "1")))
    gpu_memory_utilization = float(os.getenv("NVARC_VLLM_GPU_MEMORY_UTILIZATION", "0.85"))

    if not torch.cuda.is_available():
        return {
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
        }

    try:
        available_gpus = max(1, int(torch.cuda.device_count()))
    except Exception:
        available_gpus = 1
    if tensor_parallel_size > available_gpus:
        print(
            "[NVARC notebook][causal][vllm] "
            f"Requested tensor_parallel_size={tensor_parallel_size}, but only {available_gpus} CUDA device(s) are visible; "
            f"using tensor_parallel_size={available_gpus}.",
            flush=True,
        )
        tensor_parallel_size = available_gpus

    if tensor_parallel_size > 1:
        try:
            capability = torch.cuda.get_device_capability(0)
        except Exception:
            capability = None
        if capability is not None and int(capability[0]) < 8:
            print(
                "[NVARC notebook][causal][vllm] "
                f"Requested tensor_parallel_size={tensor_parallel_size} on compute capability {capability}; "
                "forcing tensor_parallel_size=1 because vLLM 0.10.x multi-GPU execution is unstable on pre-Ampere GPUs.",
                flush=True,
            )
            tensor_parallel_size = 1

    return {
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
    }


def _generate_causal_candidates_with_vllm_inprocess(
    *,
    model_path: str,
    adapter_path: Path | None,
    prompts: list[str],
    prompt_batches: list[list[str]] | None = None,
    tokenizer,
    num_return_sequences: int,
    max_new_tokens: int,
    max_model_len: int,
) -> list[list[tuple[float, list[int]]]]:
    apply_tokenizer_specials_compat_patch("nvarc_notebook_runner.inprocess_vllm")
    try:
        from vllm import LLM, SamplingParams  # type: ignore
    except Exception as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError(f"vLLM inference backend requested but unavailable: {exc}") from exc

    runtime_settings = _resolve_vllm_runtime_settings()
    temperature = float(os.getenv("NVARC_VLLM_TEMPERATURE", "0.0"))
    # vLLM 0.10.x treats temperature==0 as greedy sampling and rejects n>1.
    # Use a small non-zero fallback so we can request multiple candidates and rerank them downstream.
    if num_return_sequences > 1 and temperature <= 0.0:
        temperature = float(os.getenv("NVARC_VLLM_MULTI_CANDIDATE_TEMPERATURE", "0.8"))
    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "tokenizer": model_path,
        "trust_remote_code": True,
        "tensor_parallel_size": int(runtime_settings["tensor_parallel_size"]),
        "max_model_len": max_model_len,
        "dtype": "half",
        "gpu_memory_utilization": float(runtime_settings["gpu_memory_utilization"]),
        "enforce_eager": True,
    }
    lora_request = None
    if adapter_path is not None:
        try:
            from vllm.lora.request import LoRARequest  # type: ignore
        except Exception as exc:  # pragma: no cover - runtime dependency
            raise RuntimeError(f"vLLM LoRA support unavailable: {exc}") from exc
        max_lora_rank = max(16, _infer_vllm_lora_rank(adapter_path))
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = max_lora_rank
        lora_request = LoRARequest("nvarc_ttt_adapter", 1, str(adapter_path))

    llm = LLM(**llm_kwargs)
    try:
        sampling_params = SamplingParams(
            n=num_return_sequences,
            temperature=temperature,
            max_tokens=max_new_tokens,
            skip_special_tokens=False,
        )
        request_outputs = []
        generate_batches = prompt_batches or ([prompts] if prompts else [])
        for prompt_batch in generate_batches:
            if not prompt_batch:
                continue
            if lora_request is None:
                batch_outputs = llm.generate(prompt_batch, sampling_params)
            else:
                batch_outputs = llm.generate(prompt_batch, sampling_params, lora_request=lora_request)
            request_outputs.extend(batch_outputs)
    finally:
        with suppress(Exception):
            llm.llm_engine.shutdown()
        del llm

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    all_candidates: list[list[tuple[float, list[int]]]] = []
    for request_output in request_outputs:
        beam_group: list[tuple[float, list[int]]] = []
        for completion in getattr(request_output, "outputs", []) or []:
            token_ids = list(getattr(completion, "token_ids", []) or [])
            if eos_token_id is not None and (not token_ids or token_ids[-1] != int(eos_token_id)):
                token_ids.append(int(eos_token_id))
            cumulative_logprob = getattr(completion, "cumulative_logprob", None)
            beam_score = float(-cumulative_logprob) if cumulative_logprob is not None else float(len(beam_group))
            beam_group.append((beam_score, token_ids))
        all_candidates.append(beam_group)
    return all_candidates


def _build_vllm_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH", "").strip()
    if not pythonpath:
        env.pop("PYTHONPATH", None)
        return env

    vendor_root = os.getenv("ARC_KAGGLE_VENDOR_ROOT", "/tmp/arc2026_runtime_vendor").strip()
    filtered_parts = [
        part
        for part in pythonpath.split(os.pathsep)
        if part and part.strip() and Path(part).resolve() != Path(vendor_root).resolve()
    ]
    if filtered_parts:
        env["PYTHONPATH"] = os.pathsep.join(filtered_parts)
    else:
        env.pop("PYTHONPATH", None)
    return env


def _generate_causal_candidates_with_vllm_subprocess(
    *,
    model_path: str,
    adapter_path: Path | None,
    prompts: list[str],
    prompt_batches: list[list[str]] | None = None,
    eos_token_id: int | None,
    num_return_sequences: int,
    max_new_tokens: int,
    max_model_len: int,
) -> list[list[tuple[float, list[int]]]]:
    runtime_settings = _resolve_vllm_runtime_settings()
    payload = {
        "model_path": str(model_path),
        "adapter_path": str(adapter_path) if adapter_path is not None else None,
        "prompts": [str(prompt) for prompt in prompts],
        "prompt_batches": [[str(prompt) for prompt in batch] for batch in prompt_batches] if prompt_batches else None,
        "eos_token_id": int(eos_token_id) if eos_token_id is not None else None,
        "num_return_sequences": int(num_return_sequences),
        "max_new_tokens": int(max_new_tokens),
        "max_model_len": int(max_model_len),
        "tensor_parallel_size": int(runtime_settings["tensor_parallel_size"]),
        "gpu_memory_utilization": float(runtime_settings["gpu_memory_utilization"]),
        "temperature": float(os.getenv("NVARC_VLLM_TEMPERATURE", "0.0")),
        "multi_candidate_temperature": float(os.getenv("NVARC_VLLM_MULTI_CANDIDATE_TEMPERATURE", "0.8")),
        "max_lora_rank": max(16, _infer_vllm_lora_rank(adapter_path)) if adapter_path is not None else None,
    }
    script = """
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text())
output_path = Path(sys.argv[2])

from src.modules.hf_compat import apply_tokenizer_specials_compat_patch

apply_tokenizer_specials_compat_patch("nvarc_notebook_runner.subprocess_vllm")
from vllm import LLM, SamplingParams

temperature = float(payload["temperature"])
if int(payload["num_return_sequences"]) > 1 and temperature <= 0.0:
    temperature = float(payload["multi_candidate_temperature"])

llm_kwargs = {
    "model": payload["model_path"],
    "tokenizer": payload["model_path"],
    "trust_remote_code": True,
    "tensor_parallel_size": int(payload["tensor_parallel_size"]),
    "max_model_len": int(payload["max_model_len"]),
    "dtype": "half",
    "gpu_memory_utilization": float(payload["gpu_memory_utilization"]),
    "enforce_eager": True,
}
lora_request = None
if payload.get("adapter_path"):
    from vllm.lora.request import LoRARequest

    llm_kwargs["enable_lora"] = True
    llm_kwargs["max_lora_rank"] = int(payload["max_lora_rank"])
    lora_request = LoRARequest("nvarc_ttt_adapter", 1, payload["adapter_path"])

llm = LLM(**llm_kwargs)
try:
    sampling_params = SamplingParams(
        n=int(payload["num_return_sequences"]),
        temperature=temperature,
        max_tokens=int(payload["max_new_tokens"]),
        skip_special_tokens=False,
    )
    request_outputs = []
    prompt_batches = payload.get("prompt_batches") or ([payload["prompts"]] if payload.get("prompts") else [])
    for prompt_batch in prompt_batches:
        if not prompt_batch:
            continue
        if lora_request is None:
            batch_outputs = llm.generate(prompt_batch, sampling_params)
        else:
            batch_outputs = llm.generate(prompt_batch, sampling_params, lora_request=lora_request)
        request_outputs.extend(batch_outputs)
finally:
    try:
        llm.llm_engine.shutdown()
    except Exception:
        pass
    del llm

all_candidates = []
eos_token_id = payload.get("eos_token_id")
for request_output in request_outputs:
    beam_group = []
    for completion in getattr(request_output, "outputs", []) or []:
        token_ids = list(getattr(completion, "token_ids", []) or [])
        if eos_token_id is not None and (not token_ids or token_ids[-1] != int(eos_token_id)):
            token_ids.append(int(eos_token_id))
        cumulative_logprob = getattr(completion, "cumulative_logprob", None)
        beam_score = float(-cumulative_logprob) if cumulative_logprob is not None else float(len(beam_group))
        beam_group.append([beam_score, token_ids])
    all_candidates.append(beam_group)

output_path.write_text(json.dumps(all_candidates))
"""

    with tempfile.TemporaryDirectory(prefix="nvarc-vllm-subprocess-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        payload_path = tmp_root / "payload.json"
        output_path = tmp_root / "outputs.json"
        payload_path.write_text(json.dumps(payload))
        proc = subprocess.run(
            [sys.executable, "-c", script, str(payload_path), str(output_path)],
            capture_output=True,
            text=True,
            env=_build_vllm_subprocess_env(),
        )
        if proc.returncode != 0:
            details: list[str] = []
            stdout = (proc.stdout or "").strip()
            stderr = (proc.stderr or "").strip()
            if stdout:
                details.append(f"stdout:\n{stdout}")
            if stderr:
                details.append(f"stderr:\n{stderr}")
            raise RuntimeError("vLLM subprocess execution failed." + (f"\n{'\n'.join(details)}" if details else ""))
        output_payload = json.loads(output_path.read_text())
    return [
        [(float(score), [int(token) for token in token_ids]) for score, token_ids in beam_group]
        for beam_group in output_payload
    ]


def _generate_causal_candidates_with_vllm(
    *,
    model_path: str,
    adapter_path: Path | None,
    prompts: list[str],
    prompt_batches: list[list[str]] | None = None,
    tokenizer,
    num_return_sequences: int,
    max_new_tokens: int,
    max_model_len: int,
) -> list[list[tuple[float, list[int]]]]:
    prefer_subprocess = str(os.getenv("NVARC_VLLM_USE_SUBPROCESS", "1")).strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    if prefer_subprocess:
        try:
            return _generate_causal_candidates_with_vllm_subprocess(
                model_path=model_path,
                adapter_path=adapter_path,
                prompts=prompts,
                prompt_batches=prompt_batches,
                eos_token_id=getattr(tokenizer, "eos_token_id", None),
                num_return_sequences=num_return_sequences,
                max_new_tokens=max_new_tokens,
                max_model_len=max_model_len,
            )
        except Exception as sub_exc:
            print(
                "[NVARC notebook][causal][vllm] "
                f"Subprocess vLLM backend unavailable ({sub_exc}); retrying in-process.",
                flush=True,
            )
            return _generate_causal_candidates_with_vllm_inprocess(
                model_path=model_path,
                adapter_path=adapter_path,
                prompts=prompts,
                prompt_batches=prompt_batches,
                tokenizer=tokenizer,
                num_return_sequences=num_return_sequences,
                max_new_tokens=max_new_tokens,
                max_model_len=max_model_len,
            )

    try:
        return _generate_causal_candidates_with_vllm_inprocess(
            model_path=model_path,
            adapter_path=adapter_path,
            prompts=prompts,
            prompt_batches=prompt_batches,
            tokenizer=tokenizer,
            num_return_sequences=num_return_sequences,
            max_new_tokens=max_new_tokens,
            max_model_len=max_model_len,
        )
    except Exception as exc:
        print(
            "[NVARC notebook][causal][vllm] "
            f"In-process vLLM backend unavailable ({exc}); retrying in a clean subprocess.",
            flush=True,
        )
        try:
            return _generate_causal_candidates_with_vllm_subprocess(
                model_path=model_path,
                adapter_path=adapter_path,
                prompts=prompts,
                prompt_batches=prompt_batches,
                eos_token_id=getattr(tokenizer, "eos_token_id", None),
                num_return_sequences=num_return_sequences,
                max_new_tokens=max_new_tokens,
                max_model_len=max_model_len,
            )
        except Exception as sub_exc:
            raise RuntimeError(
                "vLLM inference backend requested but unavailable. "
                f"in-process error: {exc}; subprocess error: {sub_exc}"
            ) from sub_exc


def _infer_vllm_lora_rank(adapter_path: Path) -> int:
    override = os.getenv("NVARC_VLLM_MAX_LORA_RANK")
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            pass
    config_path = Path(adapter_path) / "adapter_config.json"
    try:
        payload = json.loads(config_path.read_text())
    except Exception:
        return 16
    rank_value = payload.get("r", 16)
    try:
        return max(1, int(rank_value))
    except (TypeError, ValueError):
        return 16


def _create_optimizer(model, training_settings: dict[str, Any]):
    optim_name = str(training_settings.get("optimizer") or "adamw").strip().lower()
    learning_rate = float(training_settings.get("learning_rate") or 5e-5)
    weight_decay = float(training_settings.get("weight_decay") or 0.0)
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if optim_name == "adafactor":
        from transformers.optimization import Adafactor

        return Adafactor(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    return torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)


def _train_seq2seq_for_puzzle(
    *,
    model,
    tokenizer,
    device: torch.device,
    rows: list[dict[str, str]],
    training_settings: dict[str, Any],
    max_input_length: int,
    max_target_length: int,
    use_mixed_precision: bool,
    end_time: float | None = None,
) -> dict[str, Any]:
    if not rows:
        return {"train_rows": 0, "train_steps": 0, "loss_mean": None}

    batch_size = max(
        1,
        int(
            training_settings.get("per_device_train_batch_size")
            or training_settings.get("train_batch_size")
            or 1
        ),
    )
    grad_accum = max(1, int(training_settings.get("gradient_accumulation_steps") or 1))
    num_epochs = max(1, int(training_settings.get("num_train_epochs") or 1))

    if bool(training_settings.get("gradient_checkpointing")) and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass

    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        try:
            model.config.use_cache = False
        except Exception:
            pass

    optimizer = _create_optimizer(model, training_settings)
    initial_lr = float(training_settings.get("learning_rate") or 5e-5)
    model.train()
    step_count = 0
    loss_values: list[float] = []
    optimizer.zero_grad(set_to_none=True)

    for _ in range(num_epochs):
        for start in range(0, len(rows), batch_size):
            if end_time is not None and time.time() > end_time:
                raise TimeoutError("Seq2seq notebook runner deadline reached during TTT training.")
            batch_rows = rows[start : start + batch_size]
            prompts = [row["prompt"] for row in batch_rows]
            targets = [row["correct_answer"] for row in batch_rows]
            model_inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_length,
            )
            labels_batch = _tokenize_targets(
                tokenizer,
                targets,
                max_length=max_target_length,
            )
            labels = labels_batch["input_ids"]
            pad_id = tokenizer.pad_token_id
            if pad_id is not None:
                labels = labels.masked_fill(labels.eq(int(pad_id)), -100)
            model_inputs = {key: value.to(device) for key, value in model_inputs.items()}
            labels = labels.to(device)
            forward_inputs = dict(model_inputs)
            prepare_ids = getattr(model, "prepare_decoder_input_ids_from_labels", None)
            decoder_input_ids = None
            if callable(prepare_ids):
                with torch.no_grad():
                    decoder_input_ids = prepare_ids(labels=labels)
            else:
                shift = getattr(model, "_shift_right", None)
                if callable(shift):
                    decoder_input_ids = shift(labels)
            if decoder_input_ids is not None:
                forward_inputs["decoder_input_ids"] = decoder_input_ids
            else:
                forward_inputs["labels"] = labels

            with _autocast_context(device, use_mixed_precision):
                outputs = model(**forward_inputs)
                current_lr = optimizer.param_groups[0].get("lr", initial_lr)
                loss = compute_seq2seq_loss(
                    outputs.logits,
                    labels,
                    loss_variant=str(training_settings.get("loss_variant") or "standard"),
                    label_smoothing=float(training_settings.get("label_smoothing") or 0.0),
                    focal_gamma=float(training_settings.get("focal_gamma") or 2.0),
                    focal_alpha=training_settings.get("focal_alpha"),
                    focal_gamma_scaling_enabled=bool(training_settings.get("focal_gamma_scaling_enabled", False)),
                    focal_gamma_start=float(training_settings.get("focal_gamma_start") or training_settings.get("focal_gamma") or 2.0),
                    focal_gamma_end=float(training_settings.get("focal_gamma_end") or training_settings.get("focal_gamma") or 2.0),
                    focal_dice_weight=float(training_settings.get("focal_dice_weight") or 0.0),
                    poly_epsilon=float(training_settings.get("poly_epsilon") or 0.0),
                    poly_degree=int(training_settings.get("poly_degree") or 1),
                    eos_weight=float(training_settings.get("eos_weight") or 1.0),
                    position_weight_scheme=str(training_settings.get("position_weight_scheme") or "none"),
                    position_weight_max=float(training_settings.get("position_weight_max") or 1.0),
                    proc_or_tok=tokenizer,
                    initial_lr=initial_lr,
                    current_lr=current_lr,
                )
            loss_values.append(float(loss.detach().cpu().item()))
            (loss / grad_accum).backward()
            step_count += 1
            if step_count % grad_accum == 0 or start + batch_size >= len(rows):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        try:
            model.config.use_cache = True
        except Exception:
            pass
    return {
        "train_rows": len(rows),
        "train_steps": step_count,
        "loss_mean": (sum(loss_values) / len(loss_values)) if loss_values else None,
    }


def _generate_seq2seq_candidates(
    *,
    model,
    tokenizer,
    device: torch.device,
    prompts: list[str],
    inference_settings: dict[str, Any],
    max_input_length: int,
    max_generation_length: int,
    use_mixed_precision: bool,
) -> list[list[tuple[float, str]]]:
    if not prompts:
        return []

    tokenized = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_length,
    )
    model_inputs = {key: value.to(device) for key, value in tokenized.items()}

    num_beams = max(1, int(inference_settings.get("num_beams") or 1))
    num_return_sequences = max(1, int(inference_settings.get("num_return_sequences") or 1))
    temperature = float(inference_settings.get("temperature") or 0.0)
    do_sample = num_beams <= 1

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_generation_length,
        "num_beams": num_beams,
        "num_return_sequences": num_return_sequences,
        "return_dict_in_generate": True,
        "output_scores": True,
    }
    if tokenizer.pad_token_id is not None:
        gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        gen_kwargs["eos_token_id"] = tokenizer.eos_token_id
    if do_sample:
        gen_kwargs["do_sample"] = temperature > 0.0
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
        top_k = inference_settings.get("top_k")
        top_p = inference_settings.get("top_p")
        if top_k is not None:
            gen_kwargs["top_k"] = int(top_k)
        if top_p is not None:
            gen_kwargs["top_p"] = float(top_p)
    else:
        gen_kwargs["do_sample"] = False
        gen_kwargs["early_stopping"] = True

    with torch.no_grad(), _autocast_context(device, use_mixed_precision):
        outputs = model.generate(**model_inputs, **gen_kwargs)

    sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
    decoded = tokenizer.batch_decode(sequences, skip_special_tokens=True)
    sequence_scores = getattr(outputs, "sequences_scores", None)
    if sequence_scores is not None:
        flat_scores = [-float(score) for score in sequence_scores.detach().cpu().tolist()]
    else:
        flat_scores = [float(idx % num_return_sequences) for idx in range(len(decoded))]

    grouped: list[list[tuple[float, str]]] = []
    for idx in range(len(prompts)):
        start = idx * num_return_sequences
        end = start + num_return_sequences
        grouped.append(list(zip(flat_scores[start:end], decoded[start:end], strict=False)))
    return grouped


_SEQ2SEQ_NOTEBOOK_SCORE_CACHE: dict[tuple[str, tuple[tuple[int, ...], ...]], tuple[float, ...]] = {}


def _seq2seq_grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _format_seq2seq_query(task: dict[str, Any], formatter: _Seq2SeqNotebookFormatter) -> str:
    return f"{formatter.fmt_train(task.get('train', []))}{formatter.fmt_query(task.get('test', []))}"


def _trim_seq2seq_scoring_task(
    task: dict[str, Any],
    formatter: _Seq2SeqNotebookFormatter,
    tokenizer,
    max_query_tokens: int,
) -> tuple[dict[str, Any], str]:
    working_task = {
        "train": copy.deepcopy(list(task.get("train", []) or [])),
        "test": copy.deepcopy(list(task.get("test", []) or [])),
    }
    query_text = _format_seq2seq_query(working_task, formatter)
    while len(tokenizer.encode(query_text, add_special_tokens=True)) > max_query_tokens and working_task["train"]:
        working_task["train"] = working_task["train"][1:]
        query_text = _format_seq2seq_query(working_task, formatter)
    return working_task, query_text


def _seq2seq_calc_scores(
    *,
    queries: list[str],
    answers: list[str],
    tokenizer,
    model,
    device: torch.device,
    use_mixed_precision: bool,
    max_input_length: int,
    max_target_length: int,
) -> list[float]:
    if not queries or not answers:
        return []

    enc = tokenizer(
        queries,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_length,
    )
    target_batch = _tokenize_targets(
        tokenizer,
        answers,
        max_length=max_target_length,
    )
    labels = target_batch["input_ids"]
    pad_id = tokenizer.pad_token_id
    if pad_id is not None:
        labels = labels.masked_fill(labels.eq(int(pad_id)), -100)

    model_inputs = {key: value.to(device) for key, value in enc.items()}
    labels = labels.to(device)
    with torch.no_grad(), _autocast_context(device, use_mixed_precision):
        outputs = model(**model_inputs, labels=labels)
    logits = outputs.logits.float()
    log_probs = logits.log_softmax(dim=-1)
    safe_labels = labels.masked_fill(labels.eq(-100), 0)
    gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    mask = labels.ne(-100)
    token_scores = gathered.masked_fill(~mask, 0.0)
    return [float(-score.item()) for score in token_scores.sum(dim=-1).detach().cpu()]


def _score_seq2seq_notebook_candidate(
    *,
    base_key: str,
    base_task: dict[str, Any],
    solution_grid: list[list[int]],
    formatter: _Seq2SeqNotebookFormatter,
    tokenizer,
    model,
    device: torch.device,
    max_input_length: int,
    max_target_length: int,
    use_mixed_precision: bool,
) -> list[float]:
    cache_key = (str(base_key), _seq2seq_grid_key(solution_grid))
    cached = _SEQ2SEQ_NOTEBOOK_SCORE_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    from .inference_worker import _build_nvarc_notebook_scoring_tasks

    scoring_tasks = _build_nvarc_notebook_scoring_tasks(
        base_task,
        solution_grid,
        seed=hash(str(base_key)) % (1024**2),
    )
    if not scoring_tasks:
        return []

    queries: list[str] = []
    answers: list[str] = []
    for scoring_task in scoring_tasks:
        trimmed_task, query_text = _trim_seq2seq_scoring_task(
            scoring_task,
            formatter,
            tokenizer,
            max_input_length,
        )
        test_examples = trimmed_task.get("test", []) or []
        if not test_examples:
            continue
        candidate_output = test_examples[0].get("output")
        if not is_grid(candidate_output):
            continue
        queries.append(query_text)
        answers.append(formatter.fmt_reply([candidate_output]))

    scores: list[float] = []
    for start in range(0, len(queries), 4):
        scores.extend(
            _seq2seq_calc_scores(
                queries=queries[start : start + 4],
                answers=answers[start : start + 4],
                tokenizer=tokenizer,
                model=model,
                device=device,
                use_mixed_precision=use_mixed_precision,
                max_input_length=max_input_length,
                max_target_length=max_target_length,
            )
        )

    if scores:
        _SEQ2SEQ_NOTEBOOK_SCORE_CACHE[cache_key] = tuple(float(score) for score in scores)
    return scores


def _run_seq2seq_notebook_subset(
    *,
    model_path: str,
    all_task_data: dict[str, Any],
    selected_keys: list[str],
    settings: dict[str, Any],
    run_id: str,
    run_num: int,
    end_time: float,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if not selected_keys:
        return {}, {}

    try:
        from .hf_compat import load_auto_tokenizer_with_local_fallback, load_seq2seq_model_with_local_bin_fallback
    except Exception:  # pragma: no cover - script mode fallback
        from hf_compat import load_auto_tokenizer_with_local_fallback, load_seq2seq_model_with_local_bin_fallback  # type: ignore

    arc_loader, arc_decoder = _import_external_loader_decoder()
    artifact_root = _repo_root() / "artifacts" / "nvarc_notebook_runner" / f"{run_id}_run{run_num + 1}"
    output_dir = artifact_root / "inference_outputs"
    debug_dir = artifact_root / "failed_inference_debug"
    artifact_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    subset_data = {key: all_task_data[key] for key in selected_keys if key in all_task_data}
    result_key_map, parent_task_map = _build_notebook_key_maps(subset_data)
    subset_path = artifact_root / "subset_challenges.json"
    subset_path.write_text(json.dumps(subset_data))

    general = settings.get("general") if isinstance(settings, dict) else {}
    training = settings.get("training") if isinstance(settings, dict) else {}
    inference = settings.get("inference") if isinstance(settings, dict) else {}
    if not isinstance(general, dict):
        general = {}
    if not isinstance(training, dict):
        training = {}
    if not isinstance(inference, dict):
        inference = {}

    max_input_length = int(general.get("max_input_length") or general.get("max_length") or 3072)
    max_target_length = int(general.get("max_target_length") or general.get("max_generation_length") or 800)
    max_generation_length = int(general.get("max_generation_length") or max_target_length)
    ttt_enabled = bool(general.get("ttt_enabled", True))
    train_aug_count = int(training.get("nvarc_notebook_train_augs") or 16)
    ttt_dataset_mode = _notebook_ttt_dataset_mode(training)
    train_aug_exact_count = _notebook_train_aug_exact_count(training)
    eval_aug_count = int(inference.get("nvarc_notebook_eval_augs") or 2)
    target_ttt_items = _positive_limit(training.get("target_total_ttt_items"))
    target_inference_items = _positive_limit(inference.get("target_total_inference_items"))
    configured_group_size = training.get("task_group_size")
    if configured_group_size in (None, ""):
        configured_group_size = None
    else:
        configured_group_size = int(configured_group_size)
    configured_puzzle_timeout = int(
        inference.get("nvarc_notebook_puzzle_timeout") or training.get("nvarc_notebook_puzzle_timeout") or 1200
    )
    puzzle_timeout = configured_puzzle_timeout if configured_group_size == 1 else None
    train_mixed_precision = bool(training.get("use_fp16") or training.get("use_bf16"))
    inference_mixed_precision = bool(inference.get("use_mixed_precision_inference"))
    active_train_mixed_precision = train_mixed_precision

    tokenizer = load_auto_tokenizer_with_local_fallback(model_path)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {"trust_remote_code": True}
    if "codet5" in str(model_path).lower() and not Path(str(model_path)).is_dir():
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        model_kwargs["use_safetensors"] = False
        print(
            "[NVARC notebook][seq2seq] Remote CodeT5 load: forcing use_safetensors=False "
            "to avoid slow safetensors auto-conversion.",
            flush=True,
        )
    model = load_seq2seq_model_with_local_bin_fallback(model_path, **model_kwargs)

    if _seq2seq_cuda_required():
        device = _require_healthy_cuda("[NVARC notebook][seq2seq] startup")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    base_state = _capture_model_state(model)
    formatter = _Seq2SeqNotebookFormatter(tokenizer, max_target_length=max_target_length)

    print(
        "[NVARC notebook][seq2seq] "
        f"Starting run {run_num + 1} for {len(selected_keys)} task(s) on {device.type}: "
        f"train_augs={train_aug_count}, eval_augs={eval_aug_count}, ttt_mode={ttt_dataset_mode}, "
        f"max_input={max_input_length}, max_target={max_target_length}, "
        f"scope_timeout={'disabled' if puzzle_timeout is None else f'{puzzle_timeout}s'}",
        flush=True,
    )

    start_ts = time.time()
    interrupted = False
    worker_exc: BaseException | None = None
    per_task_metrics: dict[str, Any] = {}
    try:
        arc_test_set = arc_loader.ArcDataset.from_file(str(subset_path))
        if time.time() > end_time:
            raise TimeoutError("Notebook runner deadline reached before seq2seq run start.")
        run_scope = "all selected tasks" if len(selected_keys) > 1 else selected_keys[0]
        print(f"[NVARC notebook][seq2seq] Scope: {run_scope}", flush=True)
        _restore_model_state(model, base_state)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ttt_source_ds = arc_test_set if ttt_dataset_mode == "direct" else _build_seq2seq_ttt_dataset(arc_test_set)
        train_ds = _augment_notebook_ttt_dataset(
            ttt_source_ds,
            train_aug_count=train_aug_count,
            train_aug_exact_count=train_aug_exact_count,
            shfl_keys=True,
            seed=1,
        )
        train_ds = train_ds.cut_to_len(formatter=formatter, name="input", max_len=max_input_length)
        train_ds = _limit_notebook_dataset_keys(
            train_ds,
            limit=target_ttt_items,
            log_prefix="[NVARC notebook][seq2seq]",
            item_label="combined TTT rows",
            config_path="training.target_total_ttt_items",
        )
        train_rows = _prepare_seq2seq_rows(
            train_ds,
            formatter,
            tokenizer,
            max_input_length=max_input_length,
            max_target_length=max_target_length,
        )
        print(
            f"[NVARC notebook][seq2seq] Combined TTT rows={len(train_rows)} "
            f"across {len(selected_keys)} task(s)",
            flush=True,
        )
        ttt_start = time.time()
        try:
            train_metrics = _train_seq2seq_for_puzzle(
                model=model,
                tokenizer=tokenizer,
                device=device,
                rows=train_rows,
                training_settings=training,
                max_input_length=max_input_length,
                max_target_length=max_target_length,
                use_mixed_precision=active_train_mixed_precision,
                end_time=end_time,
            )
        except FloatingPointError as exc:
            if not (active_train_mixed_precision and _is_nonfinite_error(exc)):
                raise
            print(
                "[NVARC notebook][seq2seq] TTT produced non-finite values; "
                "restoring base weights and retrying once in full precision.",
                flush=True,
            )
            _restore_model_state(model, base_state)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            active_train_mixed_precision = False
            train_metrics = _train_seq2seq_for_puzzle(
                model=model,
                tokenizer=tokenizer,
                device=device,
                rows=train_rows,
                training_settings=training,
                max_input_length=max_input_length,
                max_target_length=max_target_length,
                use_mixed_precision=active_train_mixed_precision,
                end_time=end_time,
            )
        print(
            f"[NVARC notebook][seq2seq] Combined TTT complete in {time.time() - ttt_start:.1f}s "
            f"(steps={int(train_metrics.get('train_steps') or 0)}, "
            f"loss_mean={train_metrics.get('loss_mean') if train_metrics.get('loss_mean') is not None else 'n/a'})",
            flush=True,
        )
        if device.type == "cuda":
            _require_healthy_cuda("[NVARC notebook][seq2seq] post-TTT")

        eval_start = time.time()
        eval_ds_base = arc_test_set.split_multi_replies()
        eval_ds = eval_ds_base.augment(n=eval_aug_count, seed=2)
        eval_ds = eval_ds.cut_to_len(formatter=formatter, name="input", max_len=max_input_length)
        eval_ds = _limit_notebook_dataset_keys(
            eval_ds,
            limit=target_inference_items,
            log_prefix="[NVARC notebook][seq2seq]",
            item_label="combined inference prompts",
            config_path="inference.target_total_inference_items",
        )
        batches = _build_seq2seq_batches(eval_ds)
        known_scores: dict[tuple[str, tuple[tuple[int, ...], ...]], list[float]] = {}
        written_per_task: dict[str, int] = {key: 0 for key in selected_keys}
        total_prompts = sum(len(subkeys) for subkeys in batches)
        print(
            f"[NVARC notebook][seq2seq] Combined inference prompts={total_prompts} "
            f"across {len(batches)} batch(es)",
            flush=True,
        )

        with tqdm(
            total=total_prompts,
            desc="[NVARC notebook][seq2seq] Inference",
            unit="prompt",
            leave=True,
            dynamic_ncols=True,
            disable=total_prompts <= 0,
        ) as inference_pbar:
            for batch_idx, subkeys in enumerate(batches, start=1):
                spend_time = time.time() - eval_start
                if (puzzle_timeout is not None and spend_time > puzzle_timeout) or time.time() > end_time:
                    raise TimeoutError("Seq2seq notebook runner timeout during combined inference.")
                progress_interval = max(1, len(batches) // 6) if batches else 1
                if batch_idx == 1 or batch_idx == len(batches) or batch_idx % progress_interval == 0:
                    print(
                        f"[NVARC notebook][seq2seq] Combined batch {batch_idx}/{len(batches)} "
                        f"(prompts={len(subkeys)})",
                        flush=True,
                    )
                prompts = [str(eval_ds.get(subkey, formatter).get("input") or "") for subkey in subkeys]
                generated = _generate_seq2seq_candidates(
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    prompts=prompts,
                    inference_settings=inference,
                    max_input_length=max_input_length,
                    max_generation_length=max_generation_length,
                    use_mixed_precision=inference_mixed_precision,
                )

                for subkey, beam_group in zip(subkeys, generated, strict=False):
                    bk = subkey.split(".")[0]
                    task_base = parent_task_map.get(bk, result_key_map.get(bk, bk))
                    decoded_result: list[dict[str, Any]] = []
                    for beam_score, text in beam_group:
                        parsed_grid = output_to_grid(text)
                        if not is_grid(parsed_grid):
                            continue
                        solution = _to_builtin_grid(
                            eval_ds_base.invert_mod(np.asarray(parsed_grid, dtype=int), subkey, inv_perm=True)
                        )
                        if solution is None:
                            continue
                        grid_key = (bk, _seq2seq_grid_key(solution))
                        if grid_key in known_scores:
                            augmented_scores = known_scores[grid_key]
                        else:
                            augmented_scores = _score_seq2seq_notebook_candidate(
                                base_key=bk,
                                base_task=eval_ds_base.queries.get(bk) or {},
                                solution_grid=solution,
                                formatter=formatter,
                                tokenizer=tokenizer,
                                model=model,
                                device=device,
                                max_input_length=max_input_length,
                                max_target_length=max_target_length,
                                use_mixed_precision=inference_mixed_precision,
                            )
                            known_scores[grid_key] = list(augmented_scores)
                        decoded_result.append(
                            {
                                "beam_score": float(beam_score),
                                "score_aug": list(augmented_scores),
                                "solution": np.asarray(solution, dtype=int),
                            }
                        )
                    if decoded_result:
                        with bz2.BZ2File(output_dir / subkey, "w") as fh:
                            pickle.dump(decoded_result, fh)
                        if task_base in written_per_task:
                            written_per_task[task_base] += 1
                inference_pbar.update(len(subkeys))

        elapsed_scope = time.time() - start_ts
        for key in selected_keys:
            per_task_metrics[key] = {
                "train_rows": int(train_metrics.get("train_rows") or 0),
                "train_steps": int(train_metrics.get("train_steps") or 0),
                "loss_mean": train_metrics.get("loss_mean"),
                "written_prediction_files": written_per_task.get(key, 0),
                "elapsed_seconds": elapsed_scope,
            }
            print(
                f"[NVARC notebook][seq2seq] {key}: wrote {written_per_task.get(key, 0)} prediction file(s)",
                flush=True,
            )
    except BaseException as exc:
        worker_exc = exc
        interrupted = True
        print(f"⚠️ Seq2seq NVARC notebook runner interrupted: {type(exc).__name__}: {exc}")
        if not _is_timeout_like_error(exc):
            traceback.print_exc()

    elapsed_seconds = time.time() - start_ts
    raw_pred, decode_metrics = _decode_output_dir(
        arc_loader=arc_loader,
        arc_decoder=arc_decoder,
        output_dir=output_dir,
        subset_path=subset_path,
        selected_keys=selected_keys,
        settings=settings,
        result_key_map=result_key_map,
    )
    print(
        "[NVARC notebook][seq2seq] "
        f"Decode complete: preserved {len(raw_pred)} task key(s) in {elapsed_seconds:.1f}s",
        flush=True,
    )

    metrics = {
        "nvarc_notebook_runner": {
            "runner_mode": "seq2seq",
            "selected_task_count": len(selected_keys),
            "elapsed_seconds": elapsed_seconds,
            "artifact_dir": str(artifact_root),
            "per_task": per_task_metrics,
            **decode_metrics,
        }
    }
    if interrupted and worker_exc is not None:
        metrics["nvarc_notebook_runner"].update(
            {
                "interrupted": True,
                "error_type": type(worker_exc).__name__,
                "error_message": str(worker_exc),
                "timed_out": _is_timeout_like_error(worker_exc),
                "partial_predictions_preserved": bool(raw_pred),
            }
        )
        if raw_pred and _is_timeout_like_error(worker_exc):
            print(
                "⚠️ Returning partial seq2seq notebook predictions after timeout/interruption "
                f"({len(raw_pred)} task keys preserved)."
            )
        elif not _is_timeout_like_error(worker_exc):
            raise worker_exc
    return raw_pred, metrics


def _run_causal_combined_notebook_subset(
    *,
    model_path: str,
    all_task_data: dict[str, Any],
    selected_keys: list[str],
    settings: dict[str, Any],
    run_id: str,
    run_num: int,
    end_time: float,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if not selected_keys:
        return {}, {}

    arc_loader, arc_solver, arc_decoder = _import_external_modules()
    artifact_root = _repo_root() / "artifacts" / "nvarc_notebook_runner" / f"{run_id}_run{run_num + 1}"
    output_dir = artifact_root / "inference_outputs"
    debug_dir = artifact_root / "failed_inference_debug"
    artifact_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    subset_data = {key: all_task_data[key] for key in selected_keys if key in all_task_data}
    result_key_map, parent_task_map = _build_notebook_key_maps(subset_data)
    subset_path = artifact_root / "subset_challenges.json"
    subset_path.write_text(json.dumps(subset_data))

    general = settings.get("general") if isinstance(settings, dict) else {}
    training = settings.get("training") if isinstance(settings, dict) else {}
    inference = settings.get("inference") if isinstance(settings, dict) else {}
    if not isinstance(general, dict):
        general = {}
    if not isinstance(training, dict):
        training = {}
    if not isinstance(inference, dict):
        inference = {}
    bitsandbytes = general.get("bitsandbytes") if isinstance(general, dict) else {}
    lora = training.get("lora") if isinstance(training, dict) else {}
    unsloth_cfg = general.get("unsloth") if isinstance(general, dict) else {}
    if not isinstance(bitsandbytes, dict):
        bitsandbytes = {}
    if not isinstance(lora, dict):
        lora = {}
    if not isinstance(unsloth_cfg, dict):
        unsloth_cfg = {}

    if not torch.cuda.is_available():
        raise RuntimeError("NVARC causal notebook runner requires a CUDA GPU.")
    device_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    supported_arches = set(getattr(torch.cuda, "get_arch_list", lambda: [])())
    _validate_cuda_runtime_arch(device_name, capability, supported_arches)

    use_bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    weight_dtype = torch.bfloat16 if use_bf16 else torch.float16
    max_seq_length = int(general.get("max_length") or 3072)
    ttt_enabled = bool(general.get("ttt_enabled", True))
    train_aug_count = int(training.get("nvarc_notebook_train_augs") or 16)
    ttt_dataset_mode = _notebook_ttt_dataset_mode(training, default="direct")
    train_aug_exact_count = _notebook_train_aug_exact_count(training)
    max_support_pairs = _notebook_max_support_pairs(training)
    max_ttt_prompt_tokens = _notebook_positive_int(
        training.get("nvarc_notebook_max_ttt_prompt_tokens") or os.getenv("NVARC_MAX_TTT_PROMPT_TOKENS")
    )
    eval_aug_count = int(inference.get("nvarc_notebook_eval_augs") or 2)
    max_inference_prompt_tokens = _notebook_positive_int(
        inference.get("nvarc_notebook_max_inference_prompt_tokens")
        or os.getenv("NVARC_MAX_INFERENCE_PROMPT_TOKENS")
    )
    dfs_batch_size = _notebook_positive_int(
        inference.get("nvarc_notebook_dfs_batch_size")
        or os.getenv("NVARC_NOTEBOOK_DFS_BATCH_SIZE")
        or inference.get("eval_batch_size")
        or os.getenv("NVARC_EVAL_BATCH_SIZE")
    )
    target_ttt_items = _positive_limit(training.get("target_total_ttt_items"))
    target_inference_items = _positive_limit(inference.get("target_total_inference_items"))
    load_in_4bit = bool(bitsandbytes.get("load_in_4bit", True))
    trainable_fp32 = bool(general.get("trainable_fp32", False))
    use_gradient_checkpointing = bool(training.get("gradient_checkpointing", True))
    use_mixed_precision = bool(training.get("use_fp16") or training.get("use_bf16"))
    rerank_enabled = bool(inference.get("nvarc_notebook_rerank_enabled", True))
    rerank_score_mode = _normalize_rerank_score_mode(inference.get("nvarc_notebook_rerank_score_mode"))
    generation_score_rerank = bool(rerank_enabled and _use_generation_score_rerank(inference))
    requires_model_rerank_scoring = bool(rerank_enabled and not generation_score_rerank)
    inference_backend = _normalize_global_inference_backend(
        _resolve_global_inference_backend(settings),
        capability,
    )
    optim_name = str(training.get("optimizer") or "adamw").strip().lower()
    if optim_name == "adamw":
        optim_name = "adamw_torch"
    temporary_location = str(unsloth_cfg.get("temporary_location") or "/tmp/unsloth_offload")
    os.makedirs(temporary_location, exist_ok=True)
    lora_r = int(lora.get("r") or 64)
    lora_alpha_value = float(lora.get("alpha") or 64.0)
    learning_rate = float(training.get("learning_rate") or 2e-5)
    global_adapter_path = _resolve_global_adapter_path(general, inference)
    try:
        dfs_min_prob = float(inference.get("dfs_min_prob") or os.getenv("NVARC_NOTEBOOK_DFS_MIN_PROB") or 0.2)
    except (TypeError, ValueError):
        dfs_min_prob = 0.2
    dfs_min_prob = min(max(dfs_min_prob, 1e-8), 1.0)
    unsloth_generation_mode = str(
        inference.get("nvarc_notebook_unsloth_generation_mode")
        or os.getenv("NVARC_NOTEBOOK_UNSLOTH_GENERATION_MODE")
        or "shape_forced"
    ).strip().lower()
    if unsloth_generation_mode not in {"shape_forced", "dfs"}:
        unsloth_generation_mode = "shape_forced"

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if bool(general.get("enable_embed_lora")):
        target_modules.extend(["embed_tokens", "lm_head"])

    peft_params = dict(
        r=lora_r,
        target_modules=target_modules,
        lora_alpha=int(lora_alpha_value) if float(lora_alpha_value).is_integer() else lora_alpha_value,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth" if use_gradient_checkpointing else False,
        random_state=42,
        temporary_location=temporary_location,
        use_rslora=True,
        loftq_config=None,
    )
    train_args = dict(
        per_device_eval_batch_size=1,
        per_device_train_batch_size=int(training.get("per_device_train_batch_size") or training.get("train_batch_size") or 1),
        gradient_accumulation_steps=int(training.get("gradient_accumulation_steps") or 1),
        num_train_epochs=int(training.get("num_train_epochs") or 1),
        max_steps=int(training.get("max_steps") or -1),
        warmup_steps=int(training.get("warmup_steps") or 0),
        warmup_ratio=float(training.get("warmup_ratio") or 0.1),
        max_grad_norm=float(training.get("max_grad_norm") or 1.0),
        learning_rate=learning_rate,
        optim=optim_name,
        weight_decay=float(training.get("weight_decay") or 0.0),
        lr_scheduler_type=str(training.get("lr_scheduler_type") or "cosine"),
        seed=42,
        report_to="none",
        save_strategy="no",
        eval_strategy="no",
        logging_strategy="no",
        fp16=use_mixed_precision and not use_bf16,
        bf16=use_mixed_precision and use_bf16,
        fsdp="",
        ddp_find_unused_parameters=False,
        dataloader_num_workers=0,
        gradient_checkpointing=use_gradient_checkpointing,
    )

    print(
        "[NVARC notebook][causal_combined] "
        f"Starting run {run_num + 1} for {len(selected_keys)} task(s) on cuda: "
        f"train_augs={train_aug_count}, eval_augs={eval_aug_count}, ttt_mode={ttt_dataset_mode}, "
        f"train_aug_exact_count={train_aug_exact_count or 'none'}, "
        f"max_support_pairs={max_support_pairs or 'none'}, max_seq={max_seq_length}, "
        f"max_ttt_prompt_tokens={max_ttt_prompt_tokens or 'none'}, "
        f"max_inference_prompt_tokens={max_inference_prompt_tokens or 'none'}, "
        f"dfs_batch_size={dfs_batch_size or 'default'}, "
        f"4bit={load_in_4bit}, trainable_fp32={trainable_fp32}, grad_ckpt={use_gradient_checkpointing}, inference_backend={inference_backend}, "
        f"rerank_score_mode={rerank_score_mode}, dfs_min_prob={dfs_min_prob:g}, "
        f"unsloth_generation={unsloth_generation_mode}, "
        f"global_adapter={str(global_adapter_path) if global_adapter_path is not None else 'none'}",
        flush=True,
    )
    if global_adapter_path is not None and ttt_enabled:
        print(
            "[NVARC notebook][causal_combined] "
            "global_adapter_path is configured; combined TTT will start from that trainable adapter.",
            flush=True,
        )

    model = None
    tokenizer = None
    if ttt_enabled or inference_backend != "vllm" or requires_model_rerank_scoring:
        model, tokenizer = _load_causal_notebook_model(
            arc_solver=arc_solver,
            model_path=model_path,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
            use_gradient_checkpointing=use_gradient_checkpointing,
            peft_params=peft_params if ttt_enabled else None,
            adapter_path=global_adapter_path,
        )
    else:
        tokenizer = _load_causal_notebook_tokenizer(model_path)
        print(
            "[NVARC notebook][causal_combined] "
            "Skipping initial Unsloth model load for inference-only raw vLLM mode; tokenizer-only setup.",
            flush=True,
        )

    if ttt_enabled and not load_in_4bit and trainable_fp32:
        assert model is not None
        model = model.to(weight_dtype)
        trainable_param_count = 0
        for _, param in model.named_parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()
                trainable_param_count += param.numel()
        if trainable_param_count:
            print(
                "[NVARC notebook][causal_combined] "
                f"restored {trainable_param_count} trainable parameters to fp32",
                flush=True,
            )

    assert tokenizer is not None
    _configure_arc_solver_token_ids(arc_solver, tokenizer)
    default_weights = None
    if ttt_enabled:
        assert model is not None
        default_weights = arc_solver.get_peft_model_state_dict(model, adapter_name="default")
        default_weights = {key: value.clone().detach() for key, value in default_weights.items()}
    collator = arc_solver.QwenDataCollatorForCompletionOnlyLM(tokenizer=tokenizer, mlm=False) if ttt_enabled else None
    formatter = arc_loader.QwenFormatter(tokenizer=tokenizer)
    max_new_tokens = formatter.max_new_tokens()
    max_score = -np.log(dfs_min_prob)

    start_ts = time.time()
    interrupted = False
    worker_exc: BaseException | None = None
    combined_train_rows = 0
    combined_train_steps = 0
    combined_loss_mean: float | None = None
    phase_timings: dict[str, float] = {
        "train_seconds": 0.0,
        "vllm_inference_seconds": 0.0,
        "reload_seconds": 0.0,
        "decode_candidates_seconds": 0.0,
        "notebook_scoring_seconds": 0.0,
        "write_outputs_seconds": 0.0,
        "final_decode_seconds": 0.0,
    }
    try:
        arc_test_set = arc_loader.ArcDataset.from_file(str(subset_path))
        if time.time() > end_time:
            raise TimeoutError("Notebook runner deadline reached before combined causal run start.")
        print(
            f"[NVARC notebook][causal_combined] Scope: {len(selected_keys)} selected task(s) in one shared run",
            flush=True,
        )

        if ttt_enabled:
            torch.cuda.reset_peak_memory_stats()
            assert model is not None
            assert collator is not None
            arc_solver.set_peft_model_state_dict(
                model,
                default_weights.copy(),
                adapter_name="default",
            )
            model = arc_solver.FastLanguageModel.for_training(model)

            if ttt_dataset_mode == "direct":
                ttt_source_ds = arc_test_set
            else:
                ttt_source_ds = arc_solver.build_ttt_dataset(arc_test_set)
            train_ds = _augment_notebook_ttt_dataset(
                ttt_source_ds,
                train_aug_count=train_aug_count,
                train_aug_exact_count=train_aug_exact_count,
                shfl_keys=True,
                seed=1,
            )
            train_ds = _limit_notebook_support_pairs(train_ds, max_support_pairs)
            train_max_len = min(max_seq_length, max_ttt_prompt_tokens) if max_ttt_prompt_tokens else max_seq_length
            train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=train_max_len)
            train_ds = _limit_notebook_dataset_keys(
                train_ds,
                limit=target_ttt_items,
                log_prefix="[NVARC notebook][causal_combined]",
                item_label="combined TTT examples",
                config_path="training.target_total_ttt_items",
            )
            combined_train_rows = len(getattr(train_ds, "keys", []) or [])
            print(
                "[NVARC notebook][causal_combined] "
                f"Combined TTT examples={combined_train_rows} across {len(selected_keys)} task(s)",
                flush=True,
            )

            train_phase_start = time.time()
            trainer_cls = _build_causal_notebook_loss_trainer_class(
                arc_solver.UnslothFixedTrainer,
                training_settings=training,
                tokenizer=tokenizer,
            )
            trainer = trainer_cls(
                model=model,
                tokenizer=tokenizer,
                data_collator=collator,
                train_dataset=arc_solver.Dataset.from_list(train_ds.as_list(formatter)),
                dataset_text_field="text",
                max_seq_length=max_seq_length,
                args=arc_solver.UnslothTrainingArguments(**train_args),
            )
            if hasattr(trainer, "add_callback"):
                trainer.add_callback(
                    _build_training_deadline_callback(
                        end_time,
                        label="[NVARC notebook][causal_combined]",
                    )
                )
            train_stats = trainer.train()
            if time.time() > end_time:
                raise TimeoutError("Causal notebook runner deadline reached during combined TTT training.")
            model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
            del trainer
            phase_timings["train_seconds"] = time.time() - train_phase_start

            model = arc_solver.FastLanguageModel.for_inference(model)
            gc.collect()
            torch.cuda.empty_cache()
            train_memory_allocated = torch.cuda.max_memory_allocated() // 1024**2
            print(
                f"[NVARC notebook][causal_combined] allocated {train_memory_allocated}MB for combined training",
                flush=True,
            )
            print(
                f"[NVARC notebook][causal_combined] training stats: {train_stats}",
                flush=True,
            )
            if isinstance(train_stats, dict):
                combined_train_steps = int(train_stats.get("global_step") or 0)
                combined_loss_mean = train_stats.get("training_loss")
            else:
                combined_train_steps = int(getattr(train_stats, "global_step", 0) or 0)
                combined_loss_mean = getattr(train_stats, "training_loss", None)
        else:
            print(
                "[NVARC notebook][causal_combined] Skipping combined TTT because ttt_enabled=False; running inference-only.",
                flush=True,
            )
            if model is not None:
                model = arc_solver.FastLanguageModel.for_inference(model)
                gc.collect()
                torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()
        eval_ds_base = arc_test_set.split_multi_replies()
        eval_ds = eval_ds_base.augment(n=eval_aug_count, seed=2)
        eval_ds = _limit_notebook_support_pairs(eval_ds, max_support_pairs)
        inference_max_len = max_seq_length - max_new_tokens
        if max_inference_prompt_tokens:
            inference_max_len = min(inference_max_len, max_inference_prompt_tokens)
        eval_ds = eval_ds.cut_to_len(
            formatter=formatter,
            name="input",
            max_len=inference_max_len,
        )
        eval_ds = _limit_notebook_dataset_keys(
            eval_ds,
            limit=target_inference_items,
            log_prefix="[NVARC notebook][causal_combined]",
            item_label="combined inference prompts",
            config_path="inference.target_total_inference_items",
        )
        if inference_backend != "vllm" and unsloth_generation_mode == "shape_forced":
            try:
                shape_prompt_group_size = int(os.getenv("NVARC_NOTEBOOK_SHAPE_PROMPT_GROUP_SIZE", "64") or 64)
            except (TypeError, ValueError):
                shape_prompt_group_size = 64
            shape_prompt_group_size = max(1, min(256, shape_prompt_group_size))
            eval_keys = list(getattr(eval_ds, "keys", []) or [])
            batches = [
                eval_keys[start : start + shape_prompt_group_size]
                for start in range(0, len(eval_keys), shape_prompt_group_size)
            ]
        else:
            batches = _merge_notebook_prompt_batches(
                _build_causal_notebook_batches(eval_ds),
                dfs_batch_size,
            )
        total_prompts = sum(len(subkeys) for subkeys in batches)
        print(
            "[NVARC notebook][causal_combined] "
            f"Combined inference prompts={total_prompts} across {len(batches)} batch(es)",
            flush=True,
        )
        known_scores: dict[tuple[str, tuple[tuple[int, ...], ...]], list[float]] = {}
        written_per_task: dict[str, int] = {key: 0 for key in selected_keys}
        generated_by_subkey: dict[str, list[tuple[float, list[int]]]] = {
            str(subkey): [] for subkey in getattr(eval_ds, "keys", []) or []
        }
        rerank_aug_limit = max(0, int(inference.get("nvarc_notebook_rerank_aug_limit") or 0))
        rerank_score_batch_size = max(
            1,
            int(inference.get("nvarc_notebook_rerank_score_batch_size") or 16),
        )
        if inference_backend == "vllm":
            tuned_weights: dict[str, torch.Tensor] | None = None
            adapter_dir: Path | None = global_adapter_path if not ttt_enabled else None
            if ttt_enabled:
                assert model is not None
                tuned_weights = _clone_peft_weights(arc_solver, model)
                adapter_dir = artifact_root / "vllm_adapter"
                adapter_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(adapter_dir))
            if model is not None:
                del model
                model = None
                gc.collect()
                torch.cuda.empty_cache()

            flat_subkeys = [subkey for subkeys in batches for subkey in subkeys]
            vllm_phase_start = time.time()
            with tqdm(
                total=total_prompts,
                desc="[NVARC notebook][causal][vllm] Inference",
                unit="prompt",
                leave=True,
                dynamic_ncols=True,
                disable=total_prompts <= 0,
            ) as inference_pbar:
                if flat_subkeys:
                    if time.time() > end_time:
                        raise TimeoutError("Causal notebook runner timeout during combined vLLM inference.")
                    prompt_batches = [
                        [str(eval_ds.get(subkey, formatter).get("input") or "") for subkey in subkeys]
                        for subkeys in batches
                        if subkeys
                    ]
                    prompts = [prompt for batch in prompt_batches for prompt in batch]
                    print(
                        "[NVARC notebook][causal][vllm] "
                        f"Dispatching {len(prompts)} prompt(s) across {len(prompt_batches)} internal batch(es); "
                        "progress updates after generation returns.",
                        flush=True,
                    )
                    generated = _generate_causal_candidates_with_vllm(
                        model_path=model_path,
                        adapter_path=adapter_dir,
                        prompts=prompts,
                        prompt_batches=prompt_batches,
                        tokenizer=tokenizer,
                        num_return_sequences=int(inference.get("nvarc_notebook_num_guesses") or 2),
                        max_new_tokens=max_new_tokens,
                        max_model_len=max_seq_length,
                    )
                    for subkey, beam_group in zip(flat_subkeys, generated, strict=False):
                        generated_by_subkey[subkey] = beam_group
                    inference_pbar.update(len(flat_subkeys))
            phase_timings["vllm_inference_seconds"] = time.time() - vllm_phase_start

            if requires_model_rerank_scoring:
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    "[NVARC notebook][causal_combined] "
                    "Reloading tuned model for notebook scoring/reranking after vLLM generation",
                    flush=True,
                )
                reload_phase_start = time.time()
                model, _ = _load_causal_notebook_model(
                    arc_solver=arc_solver,
                    model_path=model_path,
                    max_seq_length=max_seq_length,
                    load_in_4bit=load_in_4bit,
                    use_gradient_checkpointing=False,
                    peft_params=peft_params if ttt_enabled else None,
                    adapter_path=global_adapter_path,
                )
                if ttt_enabled and tuned_weights is not None:
                    arc_solver.set_peft_model_state_dict(
                        model,
                        tuned_weights.copy(),
                        adapter_name="default",
                    )
                model = arc_solver.FastLanguageModel.for_inference(model)
                gc.collect()
                torch.cuda.empty_cache()
                phase_timings["reload_seconds"] = time.time() - reload_phase_start
            elif rerank_enabled:
                print(
                    "[NVARC notebook][causal_combined] "
                    "Using generation NLLs for KGmon reranking after vLLM generation; skipping model reload and "
                    "augmented notebook scoring",
                    flush=True,
                )
            else:
                print(
                    "[NVARC notebook][causal_combined] "
                    "Skipping notebook scoring/reranking after vLLM generation; using raw vLLM candidate ordering",
                    flush=True,
                )
        else:
            inference_phase_start = time.time()
            with torch.inference_mode():
                with tqdm(
                    total=total_prompts,
                    desc="[NVARC notebook][causal] Inference",
                    unit="prompt",
                    leave=True,
                    dynamic_ncols=True,
                    disable=total_prompts <= 0,
                ) as inference_pbar:
                    for batch_idx, subkeys in enumerate(batches, start=1):
                        if time.time() > end_time:
                            raise TimeoutError("Causal notebook runner timeout during combined inference.")
                        if not subkeys:
                            continue
                        progress_interval = max(1, len(batches) // 6) if batches else 1
                        if batch_idx == 1 or batch_idx == len(batches) or batch_idx % progress_interval == 0:
                            print(
                                f"[NVARC notebook][causal_combined] Combined batch {batch_idx}/{len(batches)} "
                                f"(prompts={len(subkeys)})",
                                flush=True,
                            )

                        tokens = []
                        for subkey in subkeys:
                            data = eval_ds.get(subkey, formatter)
                            tokens.append(tokenizer.encode(data["input"]))
                        if unsloth_generation_mode == "dfs":
                            dfs_result = arc_solver.inference_turbo_dfs(
                                model,
                                tokens,
                                max_new_tokens,
                                max_score,
                                end_time,
                            )
                        else:
                            dfs_result = _generate_shape_forced_causal_candidates(
                                arc_solver=arc_solver,
                                model=model,
                                eval_ds=eval_ds,
                                formatter=formatter,
                                tokenizer=tokenizer,
                                subkeys=subkeys,
                                prefix_tokens=tokens,
                                max_new_tokens=max_new_tokens,
                                num_return_sequences=int(inference.get("nvarc_notebook_num_guesses") or 2),
                                end_time=end_time,
                            )
                        for subkey_id, scored_beams in dfs_result:
                            generated_by_subkey[subkeys[subkey_id]] = [
                                (float(beam_score), list(beam_tokens))
                                for beam_score, beam_tokens in scored_beams
                            ]
                        inference_pbar.update(len(subkeys))
            phase_timings["vllm_inference_seconds"] = time.time() - inference_phase_start

        with torch.inference_mode():
            print(
                "[NVARC notebook][causal_combined] "
                + (
                    f"Decoding and notebook-scoring candidate beams for {len(generated_by_subkey)} subkey(s)"
                    if rerank_enabled
                    else f"Decoding raw vLLM candidate beams for {len(generated_by_subkey)} subkey(s)"
                ),
                flush=True,
            )
            empty_decoded_subkeys = 0
            pending_score_requests: dict[tuple[str, tuple[tuple[int, ...], ...]], dict[str, Any]] = {}
            decoded_by_subkey: dict[str, dict[str, Any]] = {}
            decode_candidates_start = time.time()
            with tqdm(
                total=len(generated_by_subkey),
                desc="[NVARC notebook][causal_combined] Decode candidates",
                unit="subkey",
                leave=True,
                dynamic_ncols=True,
                disable=len(generated_by_subkey) <= 0,
            ) as decode_pbar:
                for subkey, scored_beams in generated_by_subkey.items():
                    base_key = subkey.split(".")[0]
                    task_base = parent_task_map.get(base_key, result_key_map.get(base_key, base_key))
                    decoded_items: list[dict[str, Any]] = []
                    for beam_score, beam_tokens in scored_beams:
                        array = formatter.convert_tokens_to_array(beam_tokens)
                        if array is None:
                            continue
                        solution = eval_ds_base.invert_mod(array, subkey, inv_perm=True)
                        grid_key = (base_key, tuple(tuple(int(cell) for cell in row) for row in np.asarray(solution).tolist()))
                        item = {
                            "beam_score": float(beam_score),
                            "solution": solution,
                            "grid_key": grid_key,
                        }
                        if generation_score_rerank:
                            item["score_aug"] = _finite_score_list(beam_score)
                        elif grid_key in known_scores:
                            item["score_aug"] = list(known_scores[grid_key])
                        elif requires_model_rerank_scoring:
                            pending_score_requests.setdefault(
                                grid_key,
                                {
                                    "grid_key": grid_key,
                                    "base_key": base_key,
                                    "base_task": eval_ds_base.queries.get(base_key) or {},
                                    "solution_grid": solution,
                                },
                            )
                        decoded_items.append(item)
                    decoded_by_subkey[subkey] = {
                        "task_base": task_base,
                        "decoded_items": decoded_items,
                        "scored_beams": scored_beams,
                    }
                    decode_pbar.update(1)
            phase_timings["decode_candidates_seconds"] = time.time() - decode_candidates_start

            if pending_score_requests:
                print(
                    "[NVARC notebook][causal_combined] "
                    f"Notebook scoring {len(pending_score_requests)} unique candidate grid(s) "
                    f"(aug_limit={'all' if rerank_aug_limit <= 0 else rerank_aug_limit}, "
                    f"score_batch_size={rerank_score_batch_size})",
                    flush=True,
                )
                scoring_phase_start = time.time()
                scored_requests = _score_causal_notebook_candidates_batched(
                    arc_loader=arc_loader,
                    arc_solver=arc_solver,
                    formatter=formatter,
                    tokenizer=tokenizer,
                    model=model,
                    requests=list(pending_score_requests.values()),
                    max_input_length=inference_max_len,
                    aug_limit=rerank_aug_limit,
                    score_batch_size=rerank_score_batch_size,
                    max_support_pairs=max_support_pairs,
                )
                for grid_key, augmented_scores in scored_requests.items():
                    known_scores[grid_key] = list(augmented_scores)
                phase_timings["notebook_scoring_seconds"] = time.time() - scoring_phase_start

            write_phase_start = time.time()
            with tqdm(
                total=len(decoded_by_subkey),
                desc="[NVARC notebook][causal_combined] Write decoded outputs",
                unit="subkey",
                leave=True,
                dynamic_ncols=True,
                disable=len(decoded_by_subkey) <= 0,
            ) as write_pbar:
                for subkey, subkey_payload in decoded_by_subkey.items():
                    task_base = str(subkey_payload["task_base"])
                    decoded_result: list[dict[str, Any]] = []
                    for item in subkey_payload["decoded_items"]:
                        augmented_scores = item.get("score_aug")
                        if augmented_scores is None:
                            augmented_scores = known_scores.get(item["grid_key"])
                        if rerank_enabled and not augmented_scores:
                            continue
                        decoded_result.append(
                            {
                                "beam_score": float(item["beam_score"]),
                                "score_aug": list(augmented_scores or []),
                                "solution": item["solution"],
                            }
                        )
                    if decoded_result:
                        with bz2.BZ2File(output_dir / subkey, "w") as fh:
                            pickle.dump(decoded_result, fh)
                        if task_base in written_per_task:
                            written_per_task[task_base] += 1
                    else:
                        empty_decoded_subkeys += 1
                        _write_causal_inference_debug_artifact(
                            debug_dir=debug_dir,
                            subkey=subkey,
                            task_base=task_base,
                            scored_beams=subkey_payload["scored_beams"],
                            tokenizer=tokenizer,
                        )
                    write_pbar.update(1)
            phase_timings["write_outputs_seconds"] = time.time() - write_phase_start

        inference_memory_allocated = torch.cuda.max_memory_allocated() // 1024**2
        print(
            f"[NVARC notebook][causal_combined] allocated {inference_memory_allocated}MB for combined inference",
            flush=True,
        )
        if empty_decoded_subkeys:
            print(
                "[NVARC notebook][causal_combined] "
                f"{empty_decoded_subkeys} subkey(s) produced no decodable notebook output; "
                f"debug artifacts written to {debug_dir}",
                flush=True,
            )
        elapsed_scope = time.time() - start_ts
        print(
            f"[NVARC notebook][causal_combined] finished shared run in {elapsed_scope:.1f}s",
            flush=True,
        )
    except BaseException as exc:
        worker_exc = exc
        interrupted = True
        print(f"⚠️ Causal combined NVARC notebook runner interrupted: {type(exc).__name__}: {exc}")
        if not _is_timeout_like_error(exc):
            traceback.print_exc()

    elapsed_seconds = time.time() - start_ts
    final_decode_start = time.time()
    raw_pred, decode_metrics = _decode_output_dir(
        arc_loader=arc_loader,
        arc_decoder=arc_decoder,
        output_dir=output_dir,
        subset_path=subset_path,
        selected_keys=selected_keys,
        settings=settings,
        result_key_map=result_key_map,
    )
    phase_timings["final_decode_seconds"] = time.time() - final_decode_start
    output_file_metrics = _collect_output_file_metrics(
        output_dir=output_dir,
        selected_keys=selected_keys,
        raw_pred=raw_pred,
    )
    per_task_metrics: dict[str, dict[str, Any]] = {}
    for key in selected_keys:
        per_task_metrics[key] = {
            "train_rows": combined_train_rows,
            "train_steps": combined_train_steps,
            "loss_mean": combined_loss_mean,
            "elapsed_seconds": elapsed_seconds,
            **output_file_metrics.get(key, {}),
        }

    metrics = {
        "nvarc_notebook_runner": {
            "runner_mode": "causal_combined",
            "inference_backend": inference_backend,
            "rerank_score_mode": rerank_score_mode,
            "generation_score_rerank": generation_score_rerank,
            "global_adapter_path": str(global_adapter_path) if global_adapter_path is not None else None,
            "selected_task_count": len(selected_keys),
            "elapsed_seconds": elapsed_seconds,
            "artifact_dir": str(artifact_root),
            "failed_inference_debug_dir": str(debug_dir),
            "phase_timings": phase_timings,
            "per_task": per_task_metrics,
            **decode_metrics,
        }
    }
    print(
        "[NVARC notebook][causal_combined] Timing summary: "
        f"train={phase_timings['train_seconds']:.1f}s, "
        f"generate={phase_timings['vllm_inference_seconds']:.1f}s, "
        f"reload={phase_timings['reload_seconds']:.1f}s, "
        f"decode={phase_timings['decode_candidates_seconds']:.1f}s, "
        f"score={phase_timings['notebook_scoring_seconds']:.1f}s, "
        f"write={phase_timings['write_outputs_seconds']:.1f}s, "
        f"final_decode={phase_timings['final_decode_seconds']:.1f}s, "
        f"total={elapsed_seconds:.1f}s",
        flush=True,
    )
    if interrupted and worker_exc is not None:
        metrics["nvarc_notebook_runner"].update(
            {
                "interrupted": True,
                "error_type": type(worker_exc).__name__,
                "error_message": str(worker_exc),
                "timed_out": _is_timeout_like_error(worker_exc),
                "partial_predictions_preserved": bool(raw_pred),
            }
        )
        if raw_pred and _is_timeout_like_error(worker_exc):
            print(
                "⚠️ Returning partial causal combined notebook predictions after timeout/interruption "
                f"({len(raw_pred)} task keys preserved)."
            )
        elif not _is_timeout_like_error(worker_exc):
            raise worker_exc
    return raw_pred, metrics


def _nvarc_legacy_worker_process(
    rank: int,
    env_overrides: dict[str, str],
    task_queue: Any,
    end_time: float,
    barrier_dir: str,
    device_ids: list[str],
) -> None:
    os.environ.update(env_overrides)
    if rank < len(device_ids):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device_ids[rank])
    torch.set_default_device("cpu")

    barrier_root = Path(barrier_dir)
    barrier_root.mkdir(parents=True, exist_ok=True)
    if rank > 0:
        previous_ready = barrier_root / f"worker{rank - 1}.ready"
        while not previous_ready.exists():
            if end_time and time.time() > end_time:
                raise TimeoutError(f"NVARC worker {rank} timed out waiting for worker {rank - 1} startup.")
            time.sleep(2)

    with _sys_path(_external_dir()):
        arc_solver = importlib.import_module("arc_solver")

    (barrier_root / f"worker{rank}.ready").write_text("ok\n")
    print(
        f"[NVARC notebook][legacy_mp][Rank {rank}] "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')} start",
        flush=True,
    )
    arc_solver.worker(rank, task_queue, end_time)
    print(f"[NVARC notebook][legacy_mp][Rank {rank}] done", flush=True)


def _run_causal_legacy_multiprocess_notebook_subset(
    *,
    model_path: str,
    all_task_data: dict[str, Any],
    selected_keys: list[str],
    settings: dict[str, Any],
    run_id: str,
    run_num: int,
    end_time: float,
    worker_processes: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if not selected_keys:
        return {}, {}

    arc_loader, arc_decoder = _import_external_loader_decoder()
    artifact_root = _repo_root() / "artifacts" / "nvarc_notebook_runner" / f"{run_id}_run{run_num + 1}"
    output_dir = artifact_root / "inference_outputs"
    artifact_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    subset_data, notebook_keys, result_key_map = _collapse_itemized_subset_for_notebook(all_task_data, selected_keys)
    subset_path = artifact_root / "subset_challenges.json"
    subset_path.write_text(json.dumps(subset_data))

    device_ids = _visible_cuda_device_ids()
    nprocs = max(1, min(int(worker_processes), len(device_ids), len(notebook_keys)))
    if nprocs <= 1:
        raise ValueError("_run_causal_legacy_multiprocess_notebook_subset requires worker_processes > 1")

    env_overrides = _build_runner_env(model_path, settings, subset_path, output_dir)
    env_overrides["NVARC_NUM_PROCS"] = str(nprocs)

    print(
        "[NVARC notebook][legacy_mp] "
        f"Launching {nprocs} worker process(es) for {len(notebook_keys)} notebook puzzle(s) "
        f"from {len(selected_keys)} selected task item(s); "
        f"max_seq={env_overrides.get('NVARC_MAX_SEQ_LENGTH')}, devices={device_ids[:nprocs]}",
        flush=True,
    )

    start_ts = time.time()
    worker_exc: BaseException | None = None
    try:
        env = os.environ.copy()
        env.update(env_overrides)
        env["NVARC_NUM_PROCS"] = str(nprocs)
        env["NVARC_CUDA_DEVICE_IDS"] = ",".join(device_ids[:nprocs])
        env.setdefault("NVARC_MAX_PUBLIC_PUZZLES", "0")
        env.setdefault("PYTHONUNBUFFERED", "1")
        proc = subprocess.run(
            [
                sys.executable,
                str(_external_dir() / "starter.py"),
                "--end-time",
                format(float(end_time or 0.0), ".6f"),
            ],
            cwd=str(_external_dir()),
            env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"NVARC starter subprocess exited with code {proc.returncode}")
    except BaseException as exc:
        worker_exc = exc
        print(f"⚠️ Multiprocess NVARC notebook runner interrupted: {type(exc).__name__}: {exc}")
        if not _is_timeout_like_error(exc):
            traceback.print_exc()

    elapsed_seconds = time.time() - start_ts
    raw_pred, decode_metrics = _decode_output_dir(
        arc_loader=arc_loader,
        arc_decoder=arc_decoder,
        output_dir=output_dir,
        subset_path=subset_path,
        selected_keys=notebook_keys,
        settings=settings,
        result_key_map=result_key_map,
    )
    print(
        "[NVARC notebook][legacy_mp] decoded outputs: "
        f"files={len(decode_metrics.get('decoded_store_files') or [])}, "
        f"decoded_items={len(decode_metrics.get('decoded_result_keys') or [])}, "
        f"result_items={len(decode_metrics.get('result_keys') or [])}, "
        f"normalized_items={len(decode_metrics.get('normalized_result_keys') or [])}",
        flush=True,
    )
    per_task_metrics = _collect_output_file_metrics(
        output_dir=output_dir,
        selected_keys=selected_keys,
        raw_pred=raw_pred,
    )

    metrics = {
        "nvarc_notebook_runner": {
            "runner_mode": "legacy_multiprocess_worker",
            "worker_processes": nprocs,
            "selected_task_count": len(selected_keys),
            "notebook_puzzle_count": len(notebook_keys),
            "elapsed_seconds": elapsed_seconds,
            "artifact_dir": str(artifact_root),
            "per_task": per_task_metrics,
            **decode_metrics,
        }
    }
    if worker_exc is not None:
        metrics["nvarc_notebook_runner"].update(
            {
                "interrupted": True,
                "error_type": type(worker_exc).__name__,
                "error_message": str(worker_exc),
                "timed_out": _is_timeout_like_error(worker_exc),
                "partial_predictions_preserved": bool(raw_pred),
            }
        )
        if raw_pred and _is_timeout_like_error(worker_exc):
            print(
                "⚠️ Returning partial multiprocess NVARC notebook predictions after timeout/interruption "
                f"({len(raw_pred)} task keys preserved)."
            )
        elif not _is_timeout_like_error(worker_exc):
            raise worker_exc
    return raw_pred, metrics


def run_nvarc_notebook_subset(
    *,
    model_path: str,
    all_task_data: dict[str, Any],
    selected_keys: list[str],
    settings: dict[str, Any],
    run_id: str,
    run_num: int,
    end_time: float,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if not selected_keys:
        return {}, {}

    model_type = _resolve_model_type(settings)
    print(
        "[NVARC notebook] dispatch: "
        f"model_type={model_type}, selected_keys={len(selected_keys)}",
        flush=True,
    )
    if model_type == "seq2seq":
        print("[NVARC notebook] runner_mode=seq2seq_subset", flush=True)
        return _run_seq2seq_notebook_subset(
            model_path=model_path,
            all_task_data=all_task_data,
            selected_keys=selected_keys,
            settings=settings,
            run_id=run_id,
            run_num=run_num,
            end_time=end_time,
        )
    inference_settings = settings.get("inference") if isinstance(settings, dict) else {}
    if not isinstance(inference_settings, dict):
        inference_settings = {}
    force_single_task_worker = bool(inference_settings.get("nvarc_notebook_force_single_task_worker", False))
    worker_processes = _resolve_notebook_worker_processes(settings, selected_keys)
    if model_type == "causal_lm" and len(selected_keys) > 1 and worker_processes > 1:
        print(
            f"[NVARC notebook] runner_mode=legacy_multiprocess_worker processes={worker_processes}",
            flush=True,
        )
        return _run_causal_legacy_multiprocess_notebook_subset(
            model_path=model_path,
            all_task_data=all_task_data,
            selected_keys=selected_keys,
            settings=settings,
            run_id=run_id,
            run_num=run_num,
            end_time=end_time,
            worker_processes=worker_processes,
        )
    if model_type == "causal_lm" and len(selected_keys) > 1 and not force_single_task_worker:
        print("[NVARC notebook] runner_mode=causal_combined", flush=True)
        return _run_causal_combined_notebook_subset(
            model_path=model_path,
            all_task_data=all_task_data,
            selected_keys=selected_keys,
            settings=settings,
            run_id=run_id,
            run_num=run_num,
            end_time=end_time,
        )
    print("[NVARC notebook] runner_mode=legacy_single_task_worker", flush=True)

    arc_loader, arc_solver, arc_decoder = _import_external_modules()
    artifact_root = _repo_root() / "artifacts" / "nvarc_notebook_runner" / f"{run_id}_run{run_num + 1}"
    output_dir = artifact_root / "inference_outputs"
    artifact_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    subset_data, notebook_keys, result_key_map = _collapse_itemized_subset_for_notebook(all_task_data, selected_keys)
    subset_path = artifact_root / "subset_challenges.json"
    subset_path.write_text(json.dumps(subset_data))

    env_overrides = _build_runner_env(model_path, settings, subset_path, output_dir)
    task_queue: queue.Queue[str | None] = queue.Queue()
    for key in notebook_keys:
        if key in subset_data:
            task_queue.put(key)
    task_queue.put(None)

    start_ts = time.time()
    worker_exc: BaseException | None = None
    try:
        with _temporary_env(env_overrides):
            arc_solver.worker(0, task_queue, end_time)
    except BaseException as exc:  # preserve notebook outputs already written to disk
        worker_exc = exc
        print(f"⚠️ NVARC notebook runner interrupted: {type(exc).__name__}: {exc}")
        if not _is_timeout_like_error(exc):
            traceback.print_exc()
    elapsed_seconds = time.time() - start_ts

    raw_pred, decode_metrics = _decode_output_dir(
        arc_loader=arc_loader,
        arc_decoder=arc_decoder,
        output_dir=output_dir,
        subset_path=subset_path,
        selected_keys=notebook_keys,
        settings=settings,
        result_key_map=result_key_map,
    )
    per_task_metrics = _collect_output_file_metrics(
        output_dir=output_dir,
        selected_keys=selected_keys,
        raw_pred=raw_pred,
    )

    metrics = {
        "nvarc_notebook_runner": {
            "selected_task_count": len(selected_keys),
            "elapsed_seconds": elapsed_seconds,
            "artifact_dir": str(artifact_root),
            "per_task": per_task_metrics,
            **decode_metrics,
        }
    }
    if worker_exc is not None:
        worker_meta = {
            "interrupted": True,
            "error_type": type(worker_exc).__name__,
            "error_message": str(worker_exc),
            "timed_out": _is_timeout_like_error(worker_exc),
            "partial_predictions_preserved": bool(raw_pred),
        }
        metrics["nvarc_notebook_runner"].update(worker_meta)
        if raw_pred and _is_timeout_like_error(worker_exc):
            print(
                "⚠️ Returning partial NVARC notebook predictions after timeout/interruption "
                f"({len(raw_pred)} task keys preserved)."
            )
        elif not _is_timeout_like_error(worker_exc):
            raise worker_exc
    return raw_pred, metrics
