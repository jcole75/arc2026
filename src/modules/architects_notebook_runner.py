from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
import copy
import gc
import importlib
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import torch

from .grid_utils import grid_to_nvarc_string, is_grid


_ARCHITECTS_MODULE_NAMES = (
    "easy_logging",
    "arc_loader",
    "model_runner",
    "selection",
    "async_tools",
    "resource_monitor",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _external_dir() -> Path:
    return _repo_root() / "external" / "architects_2025"


def _as_scalar(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _as_bool(value: Any, default: bool = False) -> bool:
    value = _as_scalar(value)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _as_int(value: Any, default: int) -> int:
    value = _as_scalar(value)
    try:
        return int(value) if value is not None else default
    except Exception:
        return default


def _as_float(value: Any, default: float) -> float:
    value = _as_scalar(value)
    try:
        return float(value) if value is not None else default
    except Exception:
        return default


def _patch_trl_completion_collator() -> None:
    """Provide the TRL pre-0.24 completion collator API used by ARChitects."""
    try:
        import trl
    except Exception:
        return
    if hasattr(trl, "DataCollatorForCompletionOnlyLM"):
        return

    from transformers import DataCollatorForLanguageModeling

    def _template_ids(tokenizer: Any, template: Any) -> list[int]:
        if template is None:
            return []
        ids = tokenizer.encode(template, add_special_tokens=False) if isinstance(template, str) else list(template)
        return [int(token_id) for token_id in ids]

    def _find_subsequence(values: list[int], needle: list[int]) -> list[int]:
        if not needle or len(needle) > len(values):
            return []
        width = len(needle)
        return [idx for idx in range(0, len(values) - width + 1) if values[idx : idx + width] == needle]

    class DataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):
        def __init__(
            self,
            *args: Any,
            response_template: Any = None,
            instruction_template: Any = None,
            ignore_index: int = -100,
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self.response_template = response_template
            self.instruction_template = instruction_template
            self.ignore_index = int(ignore_index)
            self.response_token_ids = _template_ids(self.tokenizer, response_template)
            self.instruction_token_ids = _template_ids(self.tokenizer, instruction_template)

        def torch_call(self, examples: list[Any]) -> dict[str, Any]:
            batch = super().torch_call(examples)
            input_ids = batch.get("input_ids")
            labels = batch.get("labels")
            if input_ids is None or labels is None or not self.response_token_ids:
                return batch

            attention_mask = batch.get("attention_mask")
            for row_idx in range(labels.shape[0]):
                if attention_mask is not None:
                    seq_len = int(attention_mask[row_idx].sum().item())
                else:
                    seq_len = int(input_ids[row_idx].shape[0])
                ids = [int(token_id) for token_id in input_ids[row_idx][:seq_len].tolist()]
                response_starts = _find_subsequence(ids, self.response_token_ids)
                if not response_starts:
                    labels[row_idx, :] = self.ignore_index
                    continue

                keep_mask = torch.zeros_like(labels[row_idx], dtype=torch.bool)
                response_ends = [start + len(self.response_token_ids) for start in response_starts]
                instruction_starts = _find_subsequence(ids, self.instruction_token_ids)
                for response_end in response_ends:
                    if response_end >= seq_len:
                        continue
                    next_instruction = next(
                        (start for start in instruction_starts if start > response_end),
                        seq_len,
                    )
                    keep_mask[response_end:next_instruction] = True
                labels[row_idx, ~keep_mask] = self.ignore_index
            return batch

    trl.DataCollatorForCompletionOnlyLM = DataCollatorForCompletionOnlyLM


@contextmanager
def _architects_modules() -> Iterator[tuple[Any, Any, Any]]:
    module_dir = _external_dir().resolve()
    if not module_dir.is_dir():
        raise FileNotFoundError(f"Missing extracted ARChitects sources: {module_dir}")

    sentinel = object()
    previous_modules = {name: sys.modules.get(name, sentinel) for name in _ARCHITECTS_MODULE_NAMES}
    previous_path = list(sys.path)
    try:
        _patch_trl_completion_collator()
        for name in _ARCHITECTS_MODULE_NAMES:
            sys.modules.pop(name, None)
        sys.path.insert(0, str(module_dir))
        importlib.invalidate_caches()
        arc_loader = importlib.import_module("arc_loader")
        model_runner = importlib.import_module("model_runner")
        selection = importlib.import_module("selection")
        yield arc_loader, model_runner, selection
    finally:
        for name in _ARCHITECTS_MODULE_NAMES:
            sys.modules.pop(name, None)
            old = previous_modules.get(name, sentinel)
            if old is not sentinel:
                sys.modules[name] = old
        sys.path[:] = previous_path
        importlib.invalidate_caches()


def _to_builtin_grid(grid: Any) -> list[list[int]] | None:
    try:
        if hasattr(grid, "tolist"):
            grid = grid.tolist()
        if is_grid(grid):
            return [[int(cell) for cell in row] for row in grid]
    except Exception:
        return None
    return None


def _safe_task_id(task_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in str(task_id))


def _build_arc_dataset(arc_loader: Any, all_task_data: dict[str, Any], selected_keys: list[str]):
    queries: dict[str, Any] = {}
    keys: list[str] = []
    for key in selected_keys:
        task = all_task_data.get(key)
        if isinstance(task, dict):
            queries[str(key)] = copy.deepcopy(task)
            keys.append(str(key))
    return arc_loader.ArcDataset(queries=queries, replies={}, keys=keys, is_orig=True)


def _get_formatter_factory(arc_loader: Any, name: str):
    factory = getattr(arc_loader, name, None)
    if callable(factory):
        return factory
    available = getattr(arc_loader, "available_formatters", {}) or {}
    factory = available.get(name)
    if callable(factory):
        return factory
    raise ValueError(f"Unknown ARChitects formatter: {name}")


def _prepare_model(
    *,
    model_runner: Any,
    model_path: str,
    formatter_factory: Any,
    general: dict[str, Any],
    training: dict[str, Any],
    seed: int,
    train: bool,
) -> tuple[Any, Any]:
    mode = str(_as_scalar(general.get("architects_load_mode") or general.get("fast_backend") or "unsloth_4bit"))
    mode = {"unsloth": "unsloth_4bit", "transformers_4bit": "transformers_bf16_4bit"}.get(mode, mode)
    max_seq_length = _as_int(general.get("max_length"), 8192)
    peft: list[Any] = []
    if train:
        lora = training.get("lora") if isinstance(training.get("lora"), dict) else {}
        peft.append(
            {
                "r": _as_int(lora.get("r"), 4),
                "target_modules": lora.get(
                    "target_modules",
                    [
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                        "embed_tokens",
                        "lm_head",
                    ],
                ),
                "lora_alpha": _as_float(lora.get("alpha"), 16.0),
                "lora_dropout": _as_float(lora.get("dropout"), 0.0),
                "bias": str(lora.get("bias") or "none"),
                "use_gradient_checkpointing": _as_bool(
                    lora.get("use_gradient_checkpointing", training.get("gradient_checkpointing")),
                    True,
                ),
                "random_state": _as_int(lora.get("random_state"), seed),
                "use_rslora": _as_bool(lora.get("use_rslora"), True),
                "loftq_config": None,
            }
        )

    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if str(mode).startswith("unsloth"):
        kwargs["max_seq_length"] = max_seq_length

    model, _tokenizer, formatter = model_runner.prepare_model(
        model=model_path,
        mode=mode,
        formatter=formatter_factory,
        peft=peft,
        local_files_only=_as_bool(general.get("local_files_only"), True),
        **kwargs,
    )
    return model, formatter


def _prepare_train_dataset(
    *,
    arc_dataset: Any,
    formatter: Any,
    task_id: str,
    training: dict[str, Any],
    general: dict[str, Any],
    seed: int,
):
    train_epochs = _as_int(training.get("architects_train_augs"), _as_int(training.get("num_train_epochs"), 10))
    perm_aug = str(_as_scalar(training.get("architects_perm_aug") or general.get("architects_perm_aug") or "rnd_all"))
    max_len = _as_int(training.get("max_length") or general.get("max_length"), 8192)
    ds = arc_dataset.change_keys([task_id]).remove_replies()
    ds = ds.augment(
        tp=True,
        rot=True,
        perm=perm_aug,
        n=train_epochs,
        shfl_ex=True,
        shfl_keys=True,
        seed=seed,
    )
    return ds.cut_to_len(formatter=formatter, name="text", max_len=max_len, max_new_tokens=0)


def _prepare_infer_dataset(
    *,
    arc_dataset: Any,
    formatter: Any,
    task_id: str,
    inference: dict[str, Any],
    general: dict[str, Any],
    seed: int,
):
    perm_aug = str(_as_scalar(inference.get("architects_perm_aug") or general.get("architects_perm_aug") or "rnd_all"))
    max_len = _as_int(inference.get("max_length") or general.get("max_length"), 8192)
    aug_n = _as_int(inference.get("architects_infer_aug_n"), 1)
    ds = arc_dataset.change_keys([task_id])
    ds = ds.augment(tp=True, rot=True, seed=seed + 1, perm=perm_aug, shfl_ex=True, n=aug_n)
    ds = ds.interleave(ds.length())
    return ds.cut_to_len(formatter=formatter, name="input", max_len=max_len)


def _run_task(  # noqa: PLR0913
    *,
    arc_loader: Any,
    model_runner: Any,
    selection: Any,
    model_path: str,
    arc_dataset: Any,
    task_id: str,
    general: dict[str, Any],
    training: dict[str, Any],
    inference: dict[str, Any],
    artifact_root: Path,
    seed: int,
    ttt_enabled: bool,
) -> tuple[list[list[list[int]]], dict[str, Any]]:
    started = time.time()
    formatter_name = str(_as_scalar(general.get("architects_formatter") or "ArcFormatter_premix_3"))
    formatter_factory = _get_formatter_factory(arc_loader, formatter_name)
    model, formatter = _prepare_model(
        model_runner=model_runner,
        model_path=model_path,
        formatter_factory=formatter_factory,
        general=general,
        training=training,
        seed=seed,
        train=ttt_enabled,
    )
    try:
        if ttt_enabled:
            train_ds = _prepare_train_dataset(
                arc_dataset=arc_dataset,
                formatter=formatter,
                task_id=task_id,
                training=training,
                general=general,
                seed=seed,
            )
            if not train_ds.keys:
                raise RuntimeError(f"No ARChitects TTT rows survived max-length filtering for {task_id}")
            train_args = {
                "per_device_train_batch_size": _as_int(training.get("per_device_train_batch_size"), 1),
                "gradient_accumulation_steps": _as_int(training.get("gradient_accumulation_steps"), 1),
                "warmup_ratio": _as_float(training.get("warmup_ratio"), 0.1),
                "num_train_epochs": 1,
                "max_steps": _as_int(training.get("max_steps"), -1),
                "learning_rate": _as_float(training.get("learning_rate"), 2e-4),
                "logging_steps": _as_int(training.get("logging_steps"), 10),
                "optim": str(_as_scalar(training.get("optimizer") or "adamw_8bit")),
                "weight_decay": _as_float(training.get("weight_decay"), 0.01),
                "lr_scheduler_type": str(_as_scalar(training.get("lr_scheduler_type") or "cosine")),
                "seed": seed,
                "output_dir": str(artifact_root / "checkpoints" / _safe_task_id(task_id)),
                "save_strategy": "no",
                "report_to": "none",
            }
            load_mode = str(
                _as_scalar(general.get("architects_load_mode") or general.get("fast_backend") or "unsloth")
            )
            if load_mode.startswith("unsloth"):
                train_args["embedding_learning_rate"] = _as_float(
                    training.get("embedding_learning_rate"),
                    _as_float(training.get("learning_rate"), 2e-4) / 10.0,
                )
            model_runner.training_run(
                model,
                formatter,
                train_ds,
                store=None,
                max_seq_length=_as_int(training.get("max_length") or general.get("max_length"), 8192),
                grad_acc_fix=_as_bool(training.get("architects_grad_acc_fix"), False),
                train_args=train_args,
            )

        infer_ds = _prepare_infer_dataset(
            arc_dataset=arc_dataset,
            formatter=formatter,
            task_id=task_id,
            inference=inference,
            general=general,
            seed=seed,
        )
        decoder = model_runner.Decoder(
            formatter,
            arc_dataset.change_keys([task_id]),
            n_guesses=_as_int(inference.get("architects_num_guesses"), 2),
            prob_baseline=_as_float(inference.get("architects_prob_baseline"), 0.05),
        )
        task_store = artifact_root / "inference_outputs" / _safe_task_id(task_id)
        infer_kwargs = {
            "min_prob": _as_float(inference.get("architects_min_prob"), 0.13),
            "store": str(task_store),
            "use_turbo": _as_bool(inference.get("architects_use_turbo"), True),
        }
        model_runner.inference_run_v2(model, formatter, infer_ds, decoder, retrain=None, **infer_kwargs)

        if _as_bool(inference.get("architects_use_aug_score"), True):
            score_store = artifact_root / "inference_scoring" / _safe_task_id(task_id)
            decoder.calc_augmented_scores(
                model=model,
                store=str(score_store),
                tp=True,
                rot=True,
                perm=str(
                    _as_scalar(
                        inference.get("architects_perm_aug")
                        or general.get("architects_perm_aug")
                        or "rnd_all"
                    )
                ),
                shfl_ex=True,
                make_unique=True,
                max_len=_as_int(inference.get("max_length") or general.get("max_length"), 8192),
            )
            selection_algorithm = selection.score_full_probmul_3
        else:
            selection_algorithm = selection.score_all_probsum

        try:
            selected = decoder.run_selection_algo(selection_algorithm)
        except Exception:
            traceback.print_exc()
            selected = decoder.run_selection_algo(selection.score_all_probsum)

        grids: list[list[list[int]]] = []
        for guess in (selected.get(task_id) or [])[: _as_int(inference.get("architects_num_guesses"), 2)]:
            grid = _to_builtin_grid(guess)
            if grid is not None:
                grids.append(grid)
        return grids, {
            "duration_seconds": time.time() - started,
            "decoded_prediction_groups": len(decoder.decoded_results.get(task_id) or {}),
            "selected_predictions": len(grids),
        }
    finally:
        with suppress(Exception):
            del model
        with suppress(Exception):
            del formatter
        with suppress(Exception):
            torch.cuda.empty_cache()
        gc.collect()


def run_architects_2025_subset(
    *,
    model_path: str,
    all_task_data: dict[str, Any],
    selected_keys: list[str],
    settings: dict[str, Any],
    run_id: str,
    run_num: int,
    end_time: float | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    general = settings.get("general") if isinstance(settings.get("general"), dict) else {}
    training = settings.get("training") if isinstance(settings.get("training"), dict) else {}
    inference = settings.get("inference") if isinstance(settings.get("inference"), dict) else {}
    base_seed = _as_int(training.get("seed"), int(time.time()) % 1_000_000)
    ttt_enabled = _as_bool(general.get("ttt_enabled"), True)
    artifact_root = _repo_root() / "artifacts" / "architects_2025_runner" / f"{run_id}_run{run_num + 1}"
    artifact_root.mkdir(parents=True, exist_ok=True)

    raw_pred: dict[str, list[dict[str, Any]]] = {}
    per_task: dict[str, Any] = {}
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    with _architects_modules() as (arc_loader, model_runner, selection):
        arc_dataset = _build_arc_dataset(arc_loader, all_task_data, selected_keys)
        for offset, task_id in enumerate(arc_dataset.keys):
            if end_time is not None and time.time() > float(end_time) - 30.0:
                per_task[task_id] = {"skipped": True, "reason": "deadline"}
                break
            try:
                grids, metrics = _run_task(
                    arc_loader=arc_loader,
                    model_runner=model_runner,
                    selection=selection,
                    model_path=model_path,
                    arc_dataset=arc_dataset,
                    task_id=task_id,
                    general=general,
                    training=training,
                    inference=inference,
                    artifact_root=artifact_root,
                    seed=base_seed + offset,
                    ttt_enabled=ttt_enabled,
                )
                per_task[task_id] = metrics
                if grids:
                    raw_pred[task_id] = [
                        {
                            "prompt": "[architects_2025_runner]",
                            "texts": [grid_to_nvarc_string(grid) for grid in grids],
                            "decoder": {},
                            "predecoded_grids": grids,
                        }
                    ]
            except Exception as exc:
                per_task[task_id] = {
                    "error": str(exc),
                    "traceback": traceback.format_exc(limit=8),
                }
                print(f"[ARChitects 2025 runner] task {task_id} failed: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()

    return raw_pred, {
        "architects_2025_runner": {
            "artifact_dir": str(artifact_root),
            "selected_keys": list(selected_keys),
            "normalized_result_keys": sorted(raw_pred.keys()),
            "per_task": per_task,
        }
    }
