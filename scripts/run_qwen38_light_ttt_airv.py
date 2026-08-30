#!/usr/bin/env python3
"""Run a challenges-only Qwen3.8 direct AIRV4 base/one-update TTT gate.

This generator deliberately has no solution-file argument.  Its adapter sees
only leave-one-out examples constructed from visible training pairs.  A
separate offline scorer may consume the completed artifact afterward.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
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

from src.modules.qwen38_light_ttt_airv import (  # noqa: E402
    DEFAULT_VIEWS,
    InferenceRow,
    TttRow,
    build_inference_rows,
    build_leave_one_out_ttt_rows,
    normalize_grid,
    rank_whole_task_candidates,
)


SYSTEM_PROMPT = (
    "You solve ARC-AGI grid transformations. Infer the one rule shared by all "
    "training examples. Return only the final query output as a JSON 2D integer array."
)

# Qwen3.8 can continue with prose even when its chat template has thinking
# disabled.  A JSON assistant prefill is an opt-in, inference-contract-level
# constraint: the model continues an already-started grid instead of deciding
# whether to emit analysis.  Keep the empty default so archived v1 runs remain
# exactly reproducible.
JSON_GRID_PREFILL = "[["


def _parse_explicit_grid(text: str) -> list[list[int]] | None:
    clean = str(text)
    for stop in ("<|im_end|>", "<|endoftext|>", "</s>"):
        if stop in clean:
            clean = clean.split(stop, 1)[0]
    clean = clean.replace("```json", "").replace("```", "").strip()
    decoder = json.JSONDecoder()
    candidates: list[list[list[int]]] = []
    for index, char in enumerate(clean):
        if char != "[":
            continue
        try:
            value, _consumed = decoder.raw_decode(clean[index:])
        except json.JSONDecodeError:
            continue
        grid = normalize_grid(value)
        if grid is not None:
            candidates.append(grid)
    return candidates[-1] if candidates else None


@dataclass(frozen=True)
class EncodedTttRow:
    metadata: TttRow
    input_ids: list[int]
    labels: list[int]


@dataclass(frozen=True)
class EncodedInferenceRow:
    metadata: InferenceRow
    prompt: str
    prompt_tokens: int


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


def _task_ids(spec: str, challenges: dict[str, Any]) -> list[str]:
    values = [value.strip() for value in spec.split(",") if value.strip()]
    if not values or len(values) != len(set(values)):
        raise ValueError("--task-ids must contain a non-empty unique sequence")
    missing = [value for value in values if value not in challenges]
    if missing:
        raise ValueError(f"unknown task ids: {missing}")
    return values


def _validate_challenges_only(challenges: dict[str, Any], task_ids: list[str]) -> dict[str, Any]:
    query_count = 0
    train_pair_count = 0
    for task_id in task_ids:
        task = challenges.get(task_id)
        if not isinstance(task, dict):
            raise ValueError(f"missing task {task_id}")
        train = task.get("train")
        tests = task.get("test")
        if not isinstance(train, list) or len(train) < 2 or not isinstance(tests, list) or not tests:
            raise ValueError(f"task {task_id} has invalid train/test structure")
        for test_index, test in enumerate(tests):
            if not isinstance(test, dict) or set(test) != {"input"}:
                raise ValueError(f"task {task_id} test {test_index} is not label-free")
        query_count += len(tests)
        train_pair_count += len(train)
    return {
        "task_count": len(task_ids),
        "query_count": query_count,
        "train_pair_count": train_pair_count,
        "test_output_keys_present": False,
    }


def _chat_prompt(tokenizer: Any, user_prompt: str, assistant_prefill: str = "") -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except ImportError:
        rendered = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    except TypeError:
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except ImportError:
            rendered = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
    if not isinstance(rendered, str) or not rendered:
        raise RuntimeError("tokenizer returned an empty chat prompt")
    return rendered + assistant_prefill


def _encode_ttt_rows(
    tokenizer: Any,
    rows: list[TttRow],
    max_length: int,
    assistant_prefill: str = "",
) -> list[EncodedTttRow]:
    encoded: list[EncodedTttRow] = []
    end_token = tokenizer.eos_token or "<|im_end|>"
    for row in rows:
        prompt = _chat_prompt(tokenizer, row.prompt, assistant_prefill)
        target = json.dumps(row.target, separators=(",", ":"))
        if assistant_prefill:
            if not target.startswith(assistant_prefill):
                raise RuntimeError("assistant prefill is not a prefix of the target grid")
            target = target[len(assistant_prefill) :]
        target += end_token
        prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        target_ids = list(tokenizer(target, add_special_tokens=False)["input_ids"])
        input_ids = [*prompt_ids, *target_ids]
        if len(input_ids) > max_length:
            raise RuntimeError(
                f"TTT row exceeds frozen max length: {row.task_id}/{row.heldout_train_index}/{row.view} "
                f"tokens={len(input_ids)} limit={max_length}"
            )
        encoded.append(
            EncodedTttRow(
                metadata=row,
                input_ids=input_ids,
                labels=[-100] * len(prompt_ids) + target_ids,
            )
        )
    return encoded


def _encode_inference_rows(
    tokenizer: Any,
    rows: list[InferenceRow],
    max_length: int,
    max_new_tokens: int,
    assistant_prefill: str = "",
) -> list[EncodedInferenceRow]:
    encoded: list[EncodedInferenceRow] = []
    for row in rows:
        prompt = _chat_prompt(tokenizer, row.prompt, assistant_prefill)
        prompt_tokens = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if prompt_tokens + max_new_tokens > max_length:
            raise RuntimeError(
                f"inference prompt exceeds frozen context: {row.task_id}/{row.test_index}/{row.view} "
                f"prompt_tokens={prompt_tokens} generation_budget={max_new_tokens} limit={max_length}"
            )
        encoded.append(EncodedInferenceRow(row, prompt, prompt_tokens))
    return encoded


def _collate_training(
    rows: list[EncodedTttRow],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    width = max(len(row.input_ids) for row in rows)
    input_ids = torch.full((len(rows), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    for index, row in enumerate(rows):
        length = len(row.input_ids)
        input_ids[index, :length] = torch.tensor(row.input_ids, dtype=torch.long)
        attention_mask[index, :length] = 1
        labels[index, :length] = torch.tensor(row.labels, dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _language_linear_targets(model: Any) -> list[str]:
    from torch import nn

    excluded = {"lm_head", "embed_tokens", "classifier"}
    excluded_markers = ("vision", "visual", "projector", "merger", "mtp")
    leaves: set[str] = set()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        lowered = name.lower()
        if any(marker in lowered for marker in excluded_markers):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in excluded:
            leaves.add(leaf)
    if not leaves:
        raise RuntimeError("no language-model Linear modules found for LoRA")
    return sorted(leaves)


def _load_model(model_path: str, trust_remote_code: bool) -> tuple[Any, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token_id is None:
        raise RuntimeError("tokenizer has no padding token")
    model_class = None
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5ForConditionalGeneration,
        )

        model_class = Qwen3_5ForConditionalGeneration
    except (AttributeError, ImportError):
        from transformers import AutoModelForCausalLM

        model_class = AutoModelForCausalLM
    model = model_class.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    return model, tokenizer


@contextmanager
def _adapter_merged(model: Any) -> Any:
    base_model = getattr(model, "base_model", None)
    merge = getattr(base_model, "merge_adapter", None)
    unmerge = getattr(base_model, "unmerge_adapter", None)
    if not callable(merge) or not callable(unmerge):
        yield False
        return
    merge()
    try:
        yield True
    finally:
        unmerge()


def _probe_inference_batch(
    model: Any,
    tokenizer: Any,
    rows: list[EncodedInferenceRow],
    device: torch.device,
    maximum: int,
    memory_fraction: float,
) -> dict[str, Any]:
    candidates = [1]
    while candidates[-1] * 2 <= maximum:
        candidates.append(candidates[-1] * 2)
    representative = sorted(rows, key=lambda row: row.prompt_tokens, reverse=True)
    total_memory = torch.cuda.get_device_properties(device).total_memory
    records: list[dict[str, Any]] = []
    selected = 0
    model.eval()
    tokenizer.padding_side = "left"
    for batch_size in candidates:
        batch_rows = representative[:batch_size]
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            batch = tokenizer(
                [row.prompt for row in batch_rows],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            )
            batch = _move(batch, device)
            with torch.inference_mode():
                model.generate(
                    **batch,
                    max_new_tokens=16,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            peak = int(torch.cuda.max_memory_allocated())
            safe = peak <= int(total_memory * memory_fraction)
            records.append(
                {
                    "batch_size": batch_size,
                    "status": "safe" if safe else "headroom_exceeded",
                    "peak_memory_mib": peak / (1024 * 1024),
                    "seconds": time.perf_counter() - started,
                }
            )
            if not safe:
                break
            selected = batch_size
        except torch.cuda.OutOfMemoryError as exc:
            records.append({"batch_size": batch_size, "status": "oom", "error": str(exc)[:400]})
            break
        finally:
            torch.cuda.empty_cache()
            gc.collect()
    if selected <= 0:
        raise RuntimeError(f"no safe inference batch size: {records}")
    return {"selected_batch_size": selected, "memory_fraction": memory_fraction, "records": records}


def _run_inference(
    model: Any,
    tokenizer: Any,
    rows: list[EncodedInferenceRow],
    device: torch.device,
    *,
    arm: str,
    batch_size: int,
    max_new_tokens: int,
    assistant_prefill: str,
    run: dict[str, Any],
    run_path: Path,
) -> dict[str, Any]:
    existing = ((run.get("arms") or {}).get(arm) or {}).get("records") or []
    records = list(existing)
    completed = {
        (str(row.get("task_id")), int(row.get("test_index", -1)), str(row.get("view")))
        for row in records
    }
    pending = [
        row
        for row in rows
        if (row.metadata.task_id, row.metadata.test_index, row.metadata.view) not in completed
    ]
    generated_tokens = sum(int(row.get("completion_tokens", 0)) for row in records)
    started = time.perf_counter()
    model.eval()
    tokenizer.padding_side = "left"
    for offset in range(0, len(pending), batch_size):
        batch_rows = pending[offset : offset + batch_size]
        encoded = tokenizer(
            [row.prompt for row in batch_rows],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        encoded = _move(encoded, device)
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
            attempt_1 = _parse_explicit_grid(raw)
            records.append(
                {
                    **asdict(row.metadata),
                    "prediction": attempt_1,
                    "parsed": attempt_1 is not None,
                    "prompt_tokens": row.prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "hit_token_cap": completion_tokens >= max_new_tokens,
                    "raw": raw,
                    "raw_completion": raw_completion,
                }
            )
            generated_tokens += completion_tokens
        elapsed = time.perf_counter() - started
        run.setdefault("arms", {})[arm] = {
            "status": "running",
            "records": records,
            "completed_rows": len(records),
            "expected_rows": len(rows),
            "elapsed_seconds_current_process": elapsed,
            "generated_tokens": generated_tokens,
        }
        _atomic_json(run_path, run)
        print(
            f"[{arm}] {len(records)}/{len(rows)} rows elapsed={elapsed:.1f}s "
            f"generated_tokens={generated_tokens}",
            flush=True,
        )
    elapsed = time.perf_counter() - started
    result = {
        "status": "complete",
        "records": records,
        "completed_rows": len(records),
        "expected_rows": len(rows),
        "elapsed_seconds": elapsed,
        "generated_tokens": generated_tokens,
        "parsed_rows": sum(bool(row.get("parsed")) for row in records),
        "capped_rows": sum(bool(row.get("hit_token_cap")) for row in records),
    }
    return result


def _train_one_pool_update(
    model: Any,
    tokenizer: Any,
    rows: list[EncodedTttRow],
    device: torch.device,
    *,
    batch_size: int,
    learning_rate: float,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.0,
    )
    model.train()
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    optimizer.zero_grad(set_to_none=True)
    batch_count = (len(rows) + batch_size - 1) // batch_size
    losses: list[float] = []
    started = time.perf_counter()
    for offset in range(0, len(rows), batch_size):
        batch = _move(
            _collate_training(rows[offset : offset + batch_size], int(tokenizer.pad_token_id)),
            device,
        )
        outputs = model(**batch)
        loss = outputs.loss / batch_count
        loss.backward()
        losses.append(float(outputs.loss.detach().cpu()))
    grad_norm = torch.nn.utils.clip_grad_norm_(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        max_norm=1.0,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.config.use_cache = True
    return {
        "optimizer_updates": 1,
        "pool_rows": len(rows),
        "microbatch_size": batch_size,
        "microbatches": batch_count,
        "mean_unscaled_loss": sum(losses) / len(losses),
        "grad_norm": float(grad_norm.detach().cpu()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm),
        "elapsed_seconds": time.perf_counter() - started,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-inference-batch-size", type=int, default=8)
    parser.add_argument("--inference-memory-fraction", type=float, default=0.94)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument(
        "--assistant-prefill",
        choices=("", JSON_GRID_PREFILL),
        default="",
        help="Optionally prefill the assistant with [[ to force direct JSON-grid continuation.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser


def main() -> None:  # noqa: PLR0912
    args = _parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.max_length != 8192 or args.max_new_tokens != 2048:
        raise ValueError("the first gate is frozen to 8192 context and 2048 generated tokens")
    if args.lora_r != 8 or args.lora_alpha != 16 or args.learning_rate != 1e-5:
        raise ValueError("the first gate is frozen to r8 alpha16 lr1e-5")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    challenges = json.loads(args.challenges.read_text(encoding="utf-8"))
    if not isinstance(challenges, dict):
        raise TypeError("challenge file must be a JSON object")
    task_ids = _task_ids(args.task_ids, challenges)
    if len(task_ids) != 4:
        raise ValueError("the first gate is frozen to exactly four tasks")
    contract = _validate_challenges_only(challenges, task_ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_path = args.output_dir / "run.json"
    protocol_path = args.output_dir / "protocol.json"
    adapter_dir = args.output_dir / "ttt1_adapter"
    if any(args.output_dir.iterdir()) and not args.resume:
        raise RuntimeError(f"refusing non-empty output directory: {args.output_dir}")
    protocol = {
        "protocol": "qwen38-light-ttt-airv4-v1",
        "query_labels_used_for_training": False,
        "solution_file_argument_supported": False,
        "task_ids": task_ids,
        "views": list(DEFAULT_VIEWS),
        "challenge_sha256": _sha256(args.challenges),
        "runner_sha256": _sha256(Path(__file__)),
        "contract": contract,
        "settings": {
            "seed": args.seed,
            "max_length": args.max_length,
            "max_new_tokens": args.max_new_tokens,
            "max_inference_batch_size": args.max_inference_batch_size,
            "inference_memory_fraction": args.inference_memory_fraction,
            "train_batch_size": args.train_batch_size,
            "optimizer_updates": 1,
            "learning_rate": args.learning_rate,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": 0.0,
            "thinking": False,
            "temperature": 0.0,
            "assistant_prefill": args.assistant_prefill,
        },
    }
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise RuntimeError("resume protocol mismatch")
    else:
        _atomic_json(protocol_path, protocol)
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {
        "status": "running",
        "protocol_sha256": _sha256(protocol_path),
        "query_labels_used_for_training": False,
        "started_unix": time.time(),
        "arms": {},
    }
    if run.get("status") == "complete":
        print(f"already complete: {run_path}")
        return

    device = torch.device("cuda")
    model, tokenizer = _load_model(args.model_path, args.trust_remote_code)
    model.to(device)
    ttt_rows = build_leave_one_out_ttt_rows(challenges, task_ids)
    inference_rows = build_inference_rows(challenges, task_ids)
    encoded_ttt = _encode_ttt_rows(
        tokenizer,
        ttt_rows,
        args.max_length,
        args.assistant_prefill,
    )
    encoded_inference = _encode_inference_rows(
        tokenizer,
        inference_rows,
        args.max_length,
        args.max_new_tokens,
        args.assistant_prefill,
    )
    probe = _probe_inference_batch(
        model,
        tokenizer,
        encoded_inference,
        device,
        args.max_inference_batch_size,
        args.inference_memory_fraction,
    )
    batch_size = int(probe["selected_batch_size"])
    run["inference_batch_probe"] = probe
    run["ttt_row_count"] = len(encoded_ttt)
    run["inference_row_count"] = len(encoded_inference)
    _atomic_json(run_path, run)

    base = (run.get("arms") or {}).get("base_airv4") or {}
    if base.get("status") != "complete":
        base = _run_inference(
            model,
            tokenizer,
            encoded_inference,
            device,
            arm="base_airv4",
            batch_size=batch_size,
            max_new_tokens=args.max_new_tokens,
            assistant_prefill=args.assistant_prefill,
            run=run,
            run_path=run_path,
        )
        base["consensus"] = rank_whole_task_candidates(base["records"], challenges, task_ids)
        run["arms"]["base_airv4"] = base
        _atomic_json(run_path, run)

    from peft import LoraConfig, PeftModel, get_peft_model

    adapter_complete = adapter_dir / "ADAPTER_COMPLETE"
    if adapter_complete.is_file():
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
        training = run.get("training") or {}
    else:
        config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=_language_linear_targets(model),
        )
        model = get_peft_model(model, config)
        training = _train_one_pool_update(
            model,
            tokenizer,
            encoded_ttt,
            device,
            batch_size=args.train_batch_size,
            learning_rate=args.learning_rate,
        )
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_dir)
        adapter_complete.write_text(f"{time.time()}\n", encoding="utf-8")
        training["adapter_model_sha256"] = _sha256(adapter_dir / "adapter_model.safetensors")
        training["adapter_config_sha256"] = _sha256(adapter_dir / "adapter_config.json")
        run["training"] = training
        _atomic_json(run_path, run)

    ttt1 = (run.get("arms") or {}).get("ttt1_airv4") or {}
    if ttt1.get("status") != "complete":
        with _adapter_merged(model) as merged:
            ttt1 = _run_inference(
                model,
                tokenizer,
                encoded_inference,
                device,
                arm="ttt1_airv4",
                batch_size=batch_size,
                max_new_tokens=args.max_new_tokens,
                assistant_prefill=args.assistant_prefill,
                run=run,
                run_path=run_path,
            )
        ttt1["adapter_merged_for_inference"] = bool(merged)
        ttt1["consensus"] = rank_whole_task_candidates(ttt1["records"], challenges, task_ids)
        run["arms"]["ttt1_airv4"] = ttt1

    run["status"] = "complete"
    run["finished_unix"] = time.time()
    run["total_wall_seconds"] = run["finished_unix"] - float(run["started_unix"])
    _atomic_json(run_path, run)
    print(json.dumps({"status": "complete", "run": str(run_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
