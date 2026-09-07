#!/usr/bin/env python3
"""Run task-specific nested-LOO TTT followed by label-safe AIRV4 inference.

The generator deliberately has no solution-file argument.  For each ARC task,
an outer leave-one-demonstration-out loop selects an optimizer-update budget
using only visible training outputs.  The selected budget is then refit from
all visible demonstrations before the real test inputs are generated.  Hidden
test outputs are available only to a separate offline scorer.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_qwen38_light_ttt_airv as shared  # noqa: E402

from src.modules.qwen38_light_ttt_airv import (  # noqa: E402
    DEFAULT_VIEWS,
    Grid,
    TttRow,
    build_inference_rows,
    grid_key,
    rank_whole_task_candidates,
)
from src.modules.qwen38_nested_loo_ttt import (  # noqa: E402
    LooStepMetric,
    NestedLooFold,
    build_final_all_demo_rows,
    build_nested_loo_folds,
    choose_loo_update_budget,
)


JSON_GRID_PREFILL = shared.JSON_GRID_PREFILL
FROZEN_BUDGETS = (0, 1, 3)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _pixel_accuracy(prediction: Grid | None, target: Grid) -> float:
    if prediction is None or len(prediction) != len(target):
        return 0.0
    if any(len(left) != len(right) for left, right in zip(prediction, target, strict=True)):
        return 0.0
    cells = sum(len(row) for row in target)
    hits = sum(
        left == right
        for predicted_row, target_row in zip(prediction, target, strict=True)
        for left, right in zip(predicted_row, target_row, strict=True)
    )
    return hits / cells


def _validation_ttt_rows(fold: NestedLooFold) -> list[TttRow]:
    return [
        TttRow(
            task_id=row.task_id,
            heldout_train_index=fold.heldout_train_index,
            view=row.view,
            prompt=row.prompt,
            target=target,
        )
        for row, target in zip(fold.validation_rows, fold.validation_targets, strict=True)
    ]


def _target_nll(
    model: Any,
    tokenizer: Any,
    rows: list[shared.EncodedTttRow],
    device: torch.device,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.inference_mode():
        for row in rows:
            batch = shared._move(
                shared._collate_training([row], int(tokenizer.pad_token_id)),
                device,
            )
            losses.append(float(model(**batch).loss.detach().cpu()))
    return sum(losses) / len(losses)


def _generate_predictions(
    model: Any,
    tokenizer: Any,
    rows: list[shared.EncodedInferenceRow],
    device: torch.device,
    *,
    batch_size: int,
    max_new_tokens: int,
    assistant_prefill: str,
) -> tuple[list[dict[str, Any]], float]:
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    for offset in range(0, len(rows), batch_size):
        batch_rows = rows[offset : offset + batch_size]
        encoded = tokenizer(
            [row.prompt for row in batch_rows],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        encoded = shared._move(encoded, device)
        input_width = int(encoded["input_ids"].shape[1])
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for index, row in enumerate(batch_rows):
            token_ids = generated[index, input_width:]
            raw_completion = tokenizer.decode(token_ids, skip_special_tokens=False)
            raw = assistant_prefill + raw_completion
            completion_tokens = sum(
                int(value) != int(tokenizer.pad_token_id) for value in token_ids.tolist()
            )
            prediction = shared._parse_explicit_grid(raw)
            records.append(
                {
                    **asdict(row.metadata),
                    "prediction": prediction,
                    "parsed": prediction is not None,
                    "prompt_tokens": row.prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "hit_token_cap": completion_tokens >= max_new_tokens,
                    "raw": raw,
                    "raw_completion": raw_completion,
                }
            )
    return records, time.perf_counter() - started


def _fold_observation(
    model: Any,
    tokenizer: Any,
    fold: NestedLooFold,
    device: torch.device,
    *,
    batch_size: int,
    max_length: int,
    max_new_tokens: int,
    assistant_prefill: str,
) -> dict[str, Any]:
    encoded_inference = shared._encode_inference_rows(
        tokenizer,
        list(fold.validation_rows),
        max_length,
        max_new_tokens,
        assistant_prefill,
    )
    encoded_targets = shared._encode_ttt_rows(
        tokenizer,
        _validation_ttt_rows(fold),
        max_length,
        assistant_prefill,
    )
    records, generation_seconds = _generate_predictions(
        model,
        tokenizer,
        encoded_inference,
        device,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        assistant_prefill=assistant_prefill,
    )
    exact_views = 0
    accuracies: list[float] = []
    for record, target in zip(records, fold.validation_targets, strict=True):
        prediction = record.get("prediction")
        exact_views += int(prediction is not None and grid_key(prediction) == grid_key(target))
        accuracies.append(_pixel_accuracy(prediction, target))
    return {
        "heldout_train_index": fold.heldout_train_index,
        "view_count": len(records),
        "exact_views": exact_views,
        "fold_exact_3_of_4": exact_views * 4 >= len(records) * 3,
        "pixel_accuracy": sum(accuracies) / len(accuracies),
        "mean_target_nll": _target_nll(model, tokenizer, encoded_targets, device),
        "generation_seconds": generation_seconds,
        "records": records,
    }


def _summarize_budget(
    task_id: str,
    updates: int,
    observations: list[dict[str, Any]],
) -> LooStepMetric:
    if not observations:
        raise ValueError(f"no LOO observations for {task_id}/{updates}")
    exact_folds = sum(bool(row["fold_exact_3_of_4"]) for row in observations)
    return LooStepMetric(
        updates=updates,
        exact_folds=exact_folds,
        total_folds=len(observations),
        exact_tasks=int(exact_folds == len(observations)),
        total_tasks=1,
        pixel_accuracy=sum(float(row["pixel_accuracy"]) for row in observations) / len(observations),
        mean_target_nll=sum(float(row["mean_target_nll"]) for row in observations) / len(observations),
    )


def _new_lora(base_model: Any, args: argparse.Namespace) -> Any:
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=shared._language_linear_targets(base_model),
    )
    return get_peft_model(base_model, config)


def _optimizer(model: Any, learning_rate: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.0,
    )


def _train_update(
    model: Any,
    tokenizer: Any,
    rows: list[shared.EncodedTttRow],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    *,
    batch_size: int,
) -> dict[str, Any]:
    model.train()
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    optimizer.zero_grad(set_to_none=True)
    microbatches = (len(rows) + batch_size - 1) // batch_size
    losses: list[float] = []
    started = time.perf_counter()
    for offset in range(0, len(rows), batch_size):
        batch = shared._move(
            shared._collate_training(rows[offset : offset + batch_size], int(tokenizer.pad_token_id)),
            device,
        )
        output = model(**batch)
        (output.loss / microbatches).backward()
        losses.append(float(output.loss.detach().cpu()))
    grad_norm = torch.nn.utils.clip_grad_norm_(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        max_norm=1.0,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.config.use_cache = True
    return {
        "mean_unscaled_loss": sum(losses) / len(losses),
        "grad_norm": float(grad_norm.detach().cpu()),
        "elapsed_seconds": time.perf_counter() - started,
        "rows": len(rows),
        "microbatches": microbatches,
    }


def _unload_adapter(model: Any) -> Any:
    unload = getattr(model, "unload", None)
    if not callable(unload):
        unload = getattr(getattr(model, "base_model", None), "unload", None)
    if not callable(unload):
        raise RuntimeError("PEFT LoRA model does not expose unload(); cannot prove fold isolation")
    base_model = unload()
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return base_model


def _task_nested_loo(
    base_model: Any,
    tokenizer: Any,
    challenges: dict[str, Any],
    task_id: str,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    folds = build_nested_loo_folds(challenges, [task_id], views=DEFAULT_VIEWS)
    observations: dict[int, list[dict[str, Any]]] = {budget: [] for budget in FROZEN_BUDGETS}
    train_events: list[dict[str, Any]] = []
    for fold in folds:
        observations[0].append(
            _fold_observation(
                base_model,
                tokenizer,
                fold,
                device,
                batch_size=args.inference_batch_size,
                max_length=args.max_length,
                max_new_tokens=args.max_new_tokens,
                assistant_prefill=args.assistant_prefill,
            )
        )
        model = _new_lora(base_model, args)
        encoded_rows = shared._encode_ttt_rows(
            tokenizer,
            list(fold.adaptation_rows),
            args.max_length,
            args.assistant_prefill,
        )
        optimizer = _optimizer(model, args.learning_rate)
        for update in range(1, max(FROZEN_BUDGETS) + 1):
            event = _train_update(
                model,
                tokenizer,
                encoded_rows,
                device,
                optimizer,
                batch_size=args.train_batch_size,
            )
            event.update({"heldout_train_index": fold.heldout_train_index, "update": update})
            train_events.append(event)
            if update in FROZEN_BUDGETS:
                with shared._adapter_merged(model):
                    observations[update].append(
                        _fold_observation(
                            model,
                            tokenizer,
                            fold,
                            device,
                            batch_size=args.inference_batch_size,
                            max_length=args.max_length,
                            max_new_tokens=args.max_new_tokens,
                            assistant_prefill=args.assistant_prefill,
                        )
                    )
        del optimizer
        base_model = _unload_adapter(model)

    metrics = [_summarize_budget(task_id, budget, observations[budget]) for budget in FROZEN_BUDGETS]
    selected = choose_loo_update_budget(metrics)
    task_report: dict[str, Any] = {
        "task_id": task_id,
        "fold_count": len(folds),
        "budgets": [asdict(row) for row in metrics],
        "selected_budget": selected.updates,
        "selection_order": [
            "exact_tasks",
            "exact_folds",
            "pixel_accuracy",
            "negative_mean_target_nll",
            "negative_updates",
        ],
        "outer_observations": observations,
        "training_events": train_events,
    }

    inference_rows = build_inference_rows(challenges, [task_id], views=DEFAULT_VIEWS)
    encoded_inference = shared._encode_inference_rows(
        tokenizer,
        inference_rows,
        args.max_length,
        args.max_new_tokens,
        args.assistant_prefill,
    )
    if selected.updates == 0:
        records, seconds = _generate_predictions(
            base_model,
            tokenizer,
            encoded_inference,
            device,
            batch_size=args.inference_batch_size,
            max_new_tokens=args.max_new_tokens,
            assistant_prefill=args.assistant_prefill,
        )
        task_report["final_refit"] = {"optimizer_updates": 0, "elapsed_seconds": 0.0}
    else:
        model = _new_lora(base_model, args)
        final_rows = shared._encode_ttt_rows(
            tokenizer,
            list(build_final_all_demo_rows(challenges, task_id, views=DEFAULT_VIEWS)),
            args.max_length,
            args.assistant_prefill,
        )
        optimizer = _optimizer(model, args.learning_rate)
        refit_events = []
        for update in range(1, selected.updates + 1):
            event = _train_update(
                model,
                tokenizer,
                final_rows,
                device,
                optimizer,
                batch_size=args.train_batch_size,
            )
            event["update"] = update
            refit_events.append(event)
        adapter_dir = args.output_dir / "task_adapters" / task_id
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_dir)
        with shared._adapter_merged(model):
            records, seconds = _generate_predictions(
                model,
                tokenizer,
                encoded_inference,
                device,
                batch_size=args.inference_batch_size,
                max_new_tokens=args.max_new_tokens,
                assistant_prefill=args.assistant_prefill,
            )
        task_report["final_refit"] = {
            "optimizer_updates": selected.updates,
            "events": refit_events,
            "adapter_model_sha256": _sha256(adapter_dir / "adapter_model.safetensors"),
            "adapter_config_sha256": _sha256(adapter_dir / "adapter_config.json"),
        }
        del optimizer
        base_model = _unload_adapter(model)
    task_report["test_generation_seconds"] = seconds
    return base_model, task_report, records


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--inference-batch-size", type=int, default=4)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--assistant-prefill", choices=(JSON_GRID_PREFILL,), default=JSON_GRID_PREFILL)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if (
        args.max_length != 8192
        or args.max_new_tokens != 2048
        or args.inference_batch_size != 4
        or args.train_batch_size != 1
    ):
        raise ValueError("the first nested gate is frozen to 8K/2K, inference c4, train c1")
    if args.lora_r != 8 or args.lora_alpha != 16 or args.learning_rate != 1e-5:
        raise ValueError("the first nested gate is frozen to LoRA r8 alpha16 lr1e-5")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    challenges = json.loads(args.challenges.read_text(encoding="utf-8"))
    if not isinstance(challenges, dict):
        raise TypeError("challenge file must be a JSON object")
    task_ids = shared._task_ids(args.task_ids, challenges)
    if len(task_ids) != 4:
        raise ValueError("the first nested gate is frozen to exactly four tasks")
    contract = shared._validate_challenges_only(challenges, task_ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_path = args.output_dir / "run.json"
    protocol_path = args.output_dir / "protocol.json"
    if any(args.output_dir.iterdir()):
        raise RuntimeError(f"refusing non-empty output directory: {args.output_dir}")

    protocol = {
        "protocol": "qwen38-task-specific-nested-loo-ttt-airv4-v1",
        "query_labels_used_for_training": False,
        "solution_file_argument_supported": False,
        "outer_heldout_demo_used_for_adaptation": False,
        "final_refit_occurs_after_budget_selection": True,
        "ttpo_enabled": False,
        "task_ids": task_ids,
        "views": list(DEFAULT_VIEWS),
        "challenge_sha256": _sha256(args.challenges),
        "runner_sha256": _sha256(Path(__file__)),
        "nested_module_sha256": _sha256(ROOT / "src/modules/qwen38_nested_loo_ttt.py"),
        "contract": contract,
        "settings": {
            "seed": args.seed,
            "candidate_update_budgets": list(FROZEN_BUDGETS),
            "max_length": args.max_length,
            "max_new_tokens": args.max_new_tokens,
            "inference_batch_size": args.inference_batch_size,
            "train_batch_size": args.train_batch_size,
            "learning_rate": args.learning_rate,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "thinking": False,
            "temperature": 0.0,
            "assistant_prefill": args.assistant_prefill,
            "fold_acceptance": "at_least_3_of_4_exact_views",
        },
    }
    _atomic_json(protocol_path, protocol)
    run: dict[str, Any] = {
        "status": "running",
        "protocol_sha256": _sha256(protocol_path),
        "query_labels_used_for_training": False,
        "started_unix": time.time(),
        "arms": {},
        "tasks": {},
    }
    _atomic_json(run_path, run)

    device = torch.device("cuda")
    model, tokenizer = shared._load_model(args.model_path, args.trust_remote_code)
    model.to(device)
    all_inference = shared._encode_inference_rows(
        tokenizer,
        build_inference_rows(challenges, task_ids, views=DEFAULT_VIEWS),
        args.max_length,
        args.max_new_tokens,
        args.assistant_prefill,
    )
    base_records, base_seconds = _generate_predictions(
        model,
        tokenizer,
        all_inference,
        device,
        batch_size=args.inference_batch_size,
        max_new_tokens=args.max_new_tokens,
        assistant_prefill=args.assistant_prefill,
    )
    run["arms"]["base_airv4"] = {
        "status": "complete",
        "records": base_records,
        "completed_rows": len(base_records),
        "expected_rows": len(all_inference),
        "elapsed_seconds": base_seconds,
        "generated_tokens": sum(int(row["completion_tokens"]) for row in base_records),
        "parsed_rows": sum(bool(row["parsed"]) for row in base_records),
        "capped_rows": sum(bool(row["hit_token_cap"]) for row in base_records),
        "consensus": rank_whole_task_candidates(base_records, challenges, task_ids),
    }
    _atomic_json(run_path, run)

    nested_records: list[dict[str, Any]] = []
    for task_id in task_ids:
        task_started = time.perf_counter()
        model, task_report, records = _task_nested_loo(
            model,
            tokenizer,
            challenges,
            task_id,
            device,
            args,
        )
        task_report["elapsed_seconds"] = time.perf_counter() - task_started
        run["tasks"][task_id] = task_report
        nested_records.extend(records)
        run["arms"]["nested_loo_airv4"] = {
            "status": "running",
            "records": nested_records,
            "completed_tasks": len(run["tasks"]),
            "expected_tasks": len(task_ids),
        }
        _atomic_json(run_path, run)
        print(
            f"[nested-loo] {len(run['tasks'])}/{len(task_ids)} tasks "
            f"last={task_id} selected_updates={task_report['selected_budget']}",
            flush=True,
        )

    nested_seconds = sum(float(row["elapsed_seconds"]) for row in run["tasks"].values())
    run["arms"]["nested_loo_airv4"] = {
        "status": "complete",
        "records": nested_records,
        "completed_rows": len(nested_records),
        "expected_rows": len(all_inference),
        "elapsed_seconds": nested_seconds,
        "generated_tokens": sum(int(row["completion_tokens"]) for row in nested_records),
        "parsed_rows": sum(bool(row["parsed"]) for row in nested_records),
        "capped_rows": sum(bool(row["hit_token_cap"]) for row in nested_records),
        "consensus": rank_whole_task_candidates(nested_records, challenges, task_ids),
    }
    run["status"] = "complete"
    run["finished_unix"] = time.time()
    run["total_wall_seconds"] = run["finished_unix"] - run["started_unix"]
    _atomic_json(run_path, run)
    print(json.dumps({"status": "complete", "run": str(run_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
