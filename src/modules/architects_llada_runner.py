from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import copy
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import random
import time
import traceback
from typing import Any

import numpy as np

from .grid_utils import grid_to_nvarc_string, is_grid


MASK_TOKEN = "<|mdm_mask|>"
DEFAULT_MODEL_PATH = "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/Fraser__LLaDA-8B-Recursive-ARC"


def _as_bool(value: Any, default: bool = False) -> bool:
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


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _safe_task_id(task_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in str(task_id))


def _split_task_key(task_key: str) -> tuple[str, int]:
    base, idx = str(task_key).rsplit("_", 1)
    return base, int(idx)


def _to_array(grid: Any) -> np.ndarray:
    return np.asarray(grid, dtype=int)


def _to_grid(array: np.ndarray) -> list[list[int]] | None:
    data = array.tolist()
    if is_grid(data):
        return [[int(cell) for cell in row] for row in data]
    return None


def _apply_transform(array: Any, transforms: list[str], *, invert: bool = False) -> np.ndarray:
    out = _to_array(array)
    active = list(reversed(transforms)) if invert else list(transforms)
    for transform in active:
        if transform == "tp":
            out = np.swapaxes(out, 0, 1)
        elif transform == "rt":
            out = np.rot90(np.rot90(np.rot90(out)) if invert else out)
        elif transform.startswith("perm"):
            perm = [int(ch) for ch in transform[4:] if ch.isdigit()]
            if len(perm) == 10:
                if invert:
                    perm = np.argsort(perm).tolist()
                lut = np.asarray(perm + list(range(10, max(int(out.max(initial=0)), 9) + 1)), dtype=int)
                out = lut[out]
    return np.asarray(out, dtype=int)


def _fmt_array(
    array: Any,
    *,
    transforms: list[str],
    lines_sep: str = "\n",
    borders: dict[str, str] | None = None,
    min_size: tuple[int, int] = (32, 31),
    pad_token: str = ".",
    special_tok: list[str] | None = None,
) -> str:
    borders = borders or {"x": "|", "y": "-", "xy": "+"}
    special_tok = special_tok or [MASK_TOKEN]
    arr = _apply_transform(array, transforms, invert=False)
    lines: list[list[str]] = []
    for row in arr:
        line = [str(int(cell)) if int(cell) < 10 else special_tok[int(cell) - 10] for cell in row]
        if "x" in borders:
            line.append(borders["x"])
        lines.append(line)
    if "y" in borders or "xy" in borders:
        line = []
        if "y" in borders:
            line.extend([borders["y"]] * arr.shape[-1])
        if "xy" in borders:
            line.append(borders["xy"])
        lines.append(line)
    min_y, min_x = min_size
    while len(lines) < min_y:
        lines.append([])
    for line in lines:
        while len(line) < min_x:
            line.append(pad_token)
    return lines_sep.join("".join(line) for line in lines)


def _build_prompt(task: dict[str, Any], shape: tuple[int, int], transforms: list[str]) -> str:
    parts: list[str] = []
    for ex in task.get("train") or []:
        parts.append("I")
        parts.append(_fmt_array(ex["input"], transforms=transforms))
        parts.append("O")
        parts.append(_fmt_array(ex["output"], transforms=transforms))
    parts.append("I")
    test_input = ((task.get("test") or [{}])[0] or {}).get("input")
    parts.append(_fmt_array(test_input, transforms=transforms))
    parts.append("O")
    mask_grid = np.full(shape, 10, dtype=int)
    mask_grid = _apply_transform(mask_grid, transforms, invert=False)
    parts.append(_fmt_array(mask_grid, transforms=[]))
    return "".join(parts)


def _load_solutions_shapes(path: str | None) -> dict[str, tuple[int, int]]:
    if not path:
        return {}
    solutions_path = Path(path)
    if not solutions_path.is_file():
        return {}
    with solutions_path.open() as f:
        data = json.load(f)
    shapes: dict[str, tuple[int, int]] = {}
    for base_key, outputs in data.items():
        if not isinstance(outputs, list):
            continue
        for idx, grid in enumerate(outputs):
            arr = np.asarray(grid)
            if arr.ndim == 2:
                shapes[f"{base_key}_{idx}"] = (int(arr.shape[0]), int(arr.shape[1]))
    return shapes


def _shape_from_task(task: dict[str, Any], *, allow_constant_output: bool, fallback: str) -> tuple[int, int] | None:
    train = task.get("train") or []
    test_input = ((task.get("test") or [{}])[0] or {}).get("input")
    if not is_grid(test_input):
        return None
    test_shape = tuple(int(v) for v in np.asarray(test_input).shape)
    pairs = [
        (np.asarray(ex.get("input")), np.asarray(ex.get("output")))
        for ex in train
        if is_grid(ex.get("input")) and is_grid(ex.get("output"))
    ]
    if pairs:
        if all(inp.shape == out.shape for inp, out in pairs):
            return test_shape
        input_shapes = {tuple(inp.shape) for inp, _ in pairs}
        output_shapes = {tuple(out.shape) for _, out in pairs}
        if len(input_shapes) == 1 and len(output_shapes) == 1 and next(iter(input_shapes)) == test_shape:
            return tuple(int(v) for v in next(iter(output_shapes)))
        if allow_constant_output and len(output_shapes) == 1:
            return tuple(int(v) for v in next(iter(output_shapes)))
    if fallback == "input":
        return test_shape
    return None


def _candidate_transforms(count: int, *, seed: int, permute: bool = True) -> list[list[str]]:
    rng = random.Random(seed)
    transforms: list[list[str]] = [[]]
    geom = [
        [],
        ["tp"],
        ["rt"],
        ["rt", "rt"],
        ["rt", "rt", "rt"],
        ["tp", "rt"],
        ["tp", "rt", "rt"],
        ["tp", "rt", "rt", "rt"],
    ]
    for idx in range(max(0, count - 1)):
        t = list(geom[(idx + 1) % len(geom)])
        if permute:
            perm = list(range(10))
            rng.shuffle(perm)
            t.append("perm" + "".join(str(v) for v in perm))
        transforms.append(t)
    return transforms[: max(1, count)]


@dataclass
class _LoadedLLaDA:
    model: Any
    tokenizer: Any
    device: Any
    mask_token_id: int
    dot_token_id: int
    digit_token_to_value: dict[int, int]


def _load_model(model_path: str, general: dict[str, Any], inference: dict[str, Any]) -> _LoadedLLaDA:
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    model_path = model_path or DEFAULT_MODEL_PATH
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    vocab = tokenizer.get_vocab()
    digit_token_to_value = {int(vocab[str(i)]): i for i in range(10) if str(i) in vocab}
    mask_token_id = int(vocab.get(MASK_TOKEN, getattr(tokenizer, "mask_token_id", 78)))
    dot_token_id = int(vocab.get(".", 5))
    dtype_name = str(general.get("architects_llada_dtype") or inference.get("architects_llada_dtype") or "bf16").lower()
    dtype = (
        torch.bfloat16
        if dtype_name in {"bf16", "bfloat16"}
        else torch.float16
        if dtype_name in {"fp16", "float16"}
        else torch.float32
    )
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "local_files_only": True,
        "torch_dtype": dtype,
    }
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if _as_bool(general.get("architects_llada_disable_flash_attention"), False):
        config.flash_attention = False
    kwargs["config"] = config
    if _as_bool(general.get("architects_llada_load_in_4bit"), False):
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    manual_single_cuda = False
    if torch.cuda.is_available():
        device_map = str(general.get("architects_llada_device_map") or "single_cuda").strip().lower()
        if device_map == "cpu":
            kwargs["device_map"] = {"": "cpu"}
        elif device_map in {"single_cuda", "cuda", "cuda:0"}:
            manual_single_cuda = True
        elif device_map not in {"", "none", "false", "off"}:
            kwargs["device_map"] = device_map
    if manual_single_cuda:
        # Transformers 5 initializes every `from_pretrained` model on meta. This
        # checkpoint's custom rotary code mixes a meta tensor with a CPU tensor
        # in its constructor, so `device_map` and `low_cpu_mem_usage` cannot fix
        # it. Build the custom class normally, assign the exact safetensors state,
        # then move the complete module to the single GPU.
        from safetensors.torch import load_file

        model = AutoModel.from_config(config, trust_remote_code=True, torch_dtype=dtype)
        state_dict = load_file(str(Path(model_path) / "model.safetensors"), device="cpu")
        model.load_state_dict(state_dict, strict=True, assign=True)
        del state_dict
        model.tie_weights()
        model = model.to(torch.device("cuda:0"))
    else:
        model = AutoModel.from_pretrained(model_path, **kwargs)
    wrapper_source = str(general.get("architects_llada_recursive_wrapper_source") or "").strip()
    if wrapper_source:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        recursive_class = get_class_from_dynamic_module(
            "modeling_recursive.RecursiveMaskedLM",
            wrapper_source,
            local_files_only=True,
        )
        model = recursive_class.from_base_model(
            model,
            num_recursions=_as_int(
                inference.get("architects_llada_recursions"),
                _as_int(general.get("architects_llada_recursions"), 4),
            ),
            normalization="softmax",
            loss_weight="linear",
            mask_token_id=mask_token_id,
            schedule="linear",
            causal_strength=1.0,
            use_recursion_checkpointing=False,
            soft_embedding_method="softmax",
            soft_embedding_ema_step=1.0,
        )
    model.eval()
    device = next(model.parameters()).device
    return _LoadedLLaDA(model, tokenizer, device, mask_token_id, dot_token_id, digit_token_to_value)


def _encode_prompt(loaded: _LoadedLLaDA, prompt: str):
    import torch

    encoded = loaded.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"][0]
    attention_mask = torch.ones_like(input_ids)
    attention_mask[input_ids == loaded.dot_token_id] = 0
    position_ids = torch.arange(input_ids.numel(), dtype=torch.long)
    keep = attention_mask.bool()
    return {
        "input_ids": input_ids[keep],
        "attention_mask": attention_mask[keep],
        "position_ids": position_ids[keep],
    }


def _encode_prompts(loaded: _LoadedLLaDA, prompts: list[str]) -> dict[str, Any]:
    import torch

    if not prompts:
        raise ValueError("cannot encode an empty LLaDA request batch")
    rows = [_encode_prompt(loaded, prompt) for prompt in prompts]
    max_length = max(int(row["input_ids"].numel()) for row in rows)
    input_ids = torch.full(
        (len(rows), max_length),
        loaded.dot_token_id,
        dtype=torch.long,
    )
    attention_mask = torch.zeros((len(rows), max_length), dtype=torch.long)
    position_ids = torch.zeros((len(rows), max_length), dtype=torch.long)
    for index, row in enumerate(rows):
        length = int(row["input_ids"].numel())
        input_ids[index, :length] = row["input_ids"]
        attention_mask[index, :length] = row["attention_mask"]
        position_ids[index, :length] = row["position_ids"]
    return {
        "input_ids": input_ids.to(loaded.device),
        "attention_mask": attention_mask.to(loaded.device),
        "position_ids": position_ids.to(loaded.device),
        "sequence_lengths": [int(row["input_ids"].numel()) for row in rows],
    }


@dataclass(frozen=True)
class _GenerationRequest:
    task_key: str
    task: dict[str, Any]
    shape: tuple[int, int]
    transforms: list[str]


def _generate_many(
    loaded: _LoadedLLaDA,
    requests: list[_GenerationRequest],
    *,
    recursions: int,
) -> tuple[list[list[list[int]] | None], dict[str, Any]]:
    import torch

    if not requests:
        return [], {"batch_size": 0, "duration_seconds": 0.0}
    prompts = [_build_prompt(request.task, request.shape, request.transforms) for request in requests]
    batch = _encode_prompts(loaded, prompts)
    mask_positions = batch["input_ids"] == loaded.mask_token_id
    expected_masks = [
        int(np.prod(_apply_transform(np.zeros(request.shape, dtype=int), request.transforms).shape))
        for request in requests
    ]
    observed_masks = [int(value) for value in mask_positions.sum(dim=1).detach().cpu().tolist()]
    if observed_masks != expected_masks:
        raise ValueError(f"LLaDA mask-count mismatch: observed={observed_masks}, expected={expected_masks}")
    cuda_device = loaded.device if getattr(loaded.device, "type", None) == "cuda" else None
    if cuda_device is not None:
        torch.cuda.synchronize(cuda_device)
        torch.cuda.reset_peak_memory_stats(cuda_device)
        free_before, total_memory = torch.cuda.mem_get_info(cuda_device)
    else:
        free_before, total_memory = None, None
    started = time.time()
    # Quantized LLaDA checkpoints retain a few floating-point modules in fp32.
    # Without autocast those values promote Q/K/V to fp32, which disables the
    # fused CUDA SDPA kernel and materializes the quadratic attention matrix.
    # The configured inference contract is bf16, so keep the entire generation
    # forward in bf16 on CUDA.  This is especially important for 8K-token ARC
    # prompts on 24 GiB L4/RTX 3090 devices.
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if cuda_device is not None
        else nullcontext()
    )
    with torch.inference_mode(), autocast:
        output = loaded.model.generate(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            position_ids=batch["position_ids"],
            num_recursions=recursions,
        )
    if cuda_device is not None:
        torch.cuda.synchronize(cuda_device)
    duration = time.time() - started
    grids: list[list[list[int]] | None] = []
    invalid_token_counts: list[int] = []
    for index, request in enumerate(requests):
        token_ids = output[index][mask_positions[index]].detach().cpu().tolist()
        values: list[int] = []
        invalid_tokens = 0
        for token_id in token_ids:
            value = loaded.digit_token_to_value.get(int(token_id))
            if value is None:
                invalid_tokens += 1
            else:
                values.append(value)
        invalid_token_counts.append(invalid_tokens)
        if invalid_tokens:
            grids.append(None)
            continue
        aug_shape = _apply_transform(np.zeros(request.shape, dtype=int), request.transforms).shape
        aug_grid = np.asarray(values, dtype=int).reshape(aug_shape)
        grid = _apply_transform(aug_grid, request.transforms, invert=True)
        grids.append(_to_grid(grid))
    metrics: dict[str, Any] = {
        "batch_size": len(requests),
        "duration_seconds": duration,
        "sequence_lengths": batch["sequence_lengths"],
        "max_sequence_length": max(batch["sequence_lengths"]),
        "mask_tokens": observed_masks,
        "recursions": recursions,
        "recursive_forwards": len(requests) * recursions,
        "inference_autocast_dtype": "bfloat16" if cuda_device is not None else None,
        "invalid_output_token_counts": invalid_token_counts,
    }
    if cuda_device is not None:
        free_after, _ = torch.cuda.mem_get_info(cuda_device)
        metrics.update(
            {
                "cuda_total_memory_bytes": int(total_memory),
                "cuda_free_before_bytes": int(free_before),
                "cuda_free_after_bytes": int(free_after),
                "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(cuda_device)),
                "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(cuda_device)),
            }
        )
    return grids, metrics


def run_architects_llada_subset(  # noqa: PLR0912, PLR0915
    *,
    model_path: str,
    all_task_data: dict[str, Any],
    selected_keys: list[str],
    settings: dict[str, Any],
    run_id: str,
    run_num: int,
    end_time: float | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    started = time.time()
    general = settings.get("general") if isinstance(settings.get("general"), dict) else {}
    training = settings.get("training") if isinstance(settings.get("training"), dict) else {}
    inference = settings.get("inference") if isinstance(settings.get("inference"), dict) else {}
    if _as_bool(general.get("ttt_enabled"), False):
        print(
            "[ARChitects LLaDA runner] TTT is not wired yet; using the public recursive demasking checkpoint directly.",
            flush=True,
        )

    artifact_root = Path("artifacts") / "architects_llada_runner" / f"{run_id}_run{run_num + 1}"
    artifact_root.mkdir(parents=True, exist_ok=True)
    recursions = _as_int(
        inference.get("architects_llada_recursions"), _as_int(general.get("architects_llada_recursions"), 32)
    )
    aug_count = _as_int(inference.get("architects_llada_infer_augs"), 1)
    batch_size = max(1, _as_int(inference.get("architects_llada_batch_size"), 1))
    return_top_k = _as_int(
        inference.get("architects_llada_num_guesses"), _as_int(inference.get("num_return_sequences"), 2)
    )
    allow_constant_shape = _as_bool(inference.get("architects_llada_allow_constant_output_shape"), False)
    shape_source = str(inference.get("architects_llada_shape_source") or "symbolic").strip().lower()
    shape_fallback = str(inference.get("architects_llada_shape_fallback") or "input").strip().lower()
    solution_shapes = _load_solutions_shapes(settings.get("solutions_path") if shape_source == "solutions" else None)

    raw_pred: dict[str, list[dict[str, Any]]] = {}
    per_task: dict[str, Any] = {}
    request_counters: dict[str, Counter[tuple[tuple[int, ...], ...]]] = {}
    requests: list[_GenerationRequest] = []
    generation_batches: list[dict[str, Any]] = []
    generation_errors: list[dict[str, Any]] = []
    model_load_started = time.time()
    loaded = _load_model(model_path, general, inference)
    model_load_seconds = time.time() - model_load_started
    try:
        for offset, task_key in enumerate(selected_keys):
            if end_time is not None and time.time() > float(end_time) - 30.0:
                per_task[str(task_key)] = {"skipped": True, "reason": "deadline"}
                continue
            task = copy.deepcopy(all_task_data.get(task_key) or {})
            if shape_source == "solutions":
                shape = solution_shapes.get(str(task_key))
            else:
                shape = _shape_from_task(task, allow_constant_output=allow_constant_shape, fallback=shape_fallback)
            if shape is None:
                per_task[str(task_key)] = {"skipped": True, "reason": "no_output_shape"}
                continue
            transform_list = _candidate_transforms(aug_count, seed=_as_int(training.get("seed"), 42) + offset)
            request_counters[str(task_key)] = Counter()
            per_task[str(task_key)] = {
                "shape": list(shape),
                "shape_source": shape_source,
                "recursions": recursions,
                "augmentations": len(transform_list),
                "request_count": len(transform_list),
                "completed_requests": 0,
                "decoded_candidates": 0,
                "unique_candidates": 0,
                "shared_generation_seconds": 0.0,
                "errors": [],
            }
            for transforms in transform_list:
                requests.append(
                    _GenerationRequest(
                        task_key=str(task_key),
                        task=task,
                        shape=shape,
                        transforms=transforms,
                    )
                )

        generation_started = time.time()
        for batch_index, start in enumerate(range(0, len(requests), batch_size)):
            chunk = requests[start : start + batch_size]
            if end_time is not None and time.time() > float(end_time) - 30.0:
                for request in chunk:
                    task_metrics = per_task[request.task_key]
                    task_metrics["errors"].append("deadline_before_batch")
                continue
            task_keys = [request.task_key for request in chunk]
            try:
                grids, batch_metrics = _generate_many(loaded, chunk, recursions=recursions)
                batch_metrics.update({"batch_index": batch_index, "task_keys": task_keys})
                generation_batches.append(batch_metrics)
                shared_seconds = float(batch_metrics["duration_seconds"])
                for request, grid in zip(chunk, grids, strict=True):
                    task_metrics = per_task[request.task_key]
                    task_metrics["completed_requests"] += 1
                    task_metrics["shared_generation_seconds"] += shared_seconds
                    if grid is not None:
                        request_counters[request.task_key][tuple(tuple(int(cell) for cell in row) for row in grid)] += 1
            except Exception as exc:
                error = {
                    "batch_index": batch_index,
                    "task_keys": task_keys,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                generation_errors.append(error)
                for request in chunk:
                    per_task[request.task_key]["errors"].append(error["error"])
                traceback.print_exc()

        generation_seconds = time.time() - generation_started
        for task_key, counter in request_counters.items():
            selected = [_to_grid(np.asarray(grid, dtype=int)) for grid, _ in counter.most_common(return_top_k)]
            selected = [grid for grid in selected if grid is not None]
            per_task[task_key]["decoded_candidates"] = sum(counter.values())
            per_task[task_key]["unique_candidates"] = len(counter)
            per_task[task_key]["duration_seconds"] = per_task[task_key]["shared_generation_seconds"]
            per_task[task_key]["errors"] = per_task[task_key]["errors"][:3]
            if selected:
                raw_pred[task_key] = [
                    {
                        "prompt": "[architects_llada_runner]",
                        "texts": [grid_to_nvarc_string(grid) for grid in selected],
                        "decoder": {
                            "architects_llada_votes": [count for _, count in counter.most_common(return_top_k)]
                        },
                        "predecoded_grids": selected,
                    }
                ]
    finally:
        del loaded
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    return raw_pred, {
        "architects_llada_runner": {
            "artifact_dir": str(artifact_root),
            "model_load_seconds": model_load_seconds,
            "generation_seconds": generation_seconds if "generation_seconds" in locals() else 0.0,
            "requested_batch_size": batch_size,
            "request_count": len(requests),
            "completed_request_count": sum(
                int(task_metrics.get("completed_requests") or 0) for task_metrics in per_task.values()
            ),
            "decoded_request_count": sum(
                int(task_metrics.get("decoded_candidates") or 0) for task_metrics in per_task.values()
            ),
            "generation_batch_count": len(generation_batches),
            "generation_batches": generation_batches,
            "generation_errors": generation_errors,
            "recursive_forwards": sum(int(batch.get("recursive_forwards") or 0) for batch in generation_batches),
            "selected_keys": list(selected_keys),
            "normalized_result_keys": sorted(raw_pred.keys()),
            "duration_seconds": time.time() - started,
            "per_task": per_task,
        }
    }
