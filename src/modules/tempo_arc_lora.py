"""Optional weighted SFT/LoRA update path for lightweight ARC TEMPO."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
import gc
import os
import random
from typing import Any


try:
    from .grid_utils import grid_to_nvarc_string, is_grid
except ImportError:  # pragma: no cover - script-style fallback
    from src.modules.grid_utils import grid_to_nvarc_string, is_grid


def _response_text(grid: list[list[int]] | None) -> str:
    text = grid_to_nvarc_string(grid) if is_grid(grid) else ""
    return f"{text}<|im_end|>" if text else "<|im_end|>"


def weighted_sft_lora_update(actor: Any, weighted_examples: Sequence[dict[str, Any]]) -> Any:
    """Run a small weighted SFT/LoRA update when the actor supports it."""

    examples = [ex for ex in weighted_examples if float(ex.get("weight", 0.0)) > 0 and ex.get("prompt")]
    if not examples:
        return actor

    updater = getattr(actor, "weighted_sft_lora_update", None)
    if updater is not None:
        return updater(examples)
    fit = getattr(actor, "fit", None)
    if fit is not None:
        fit(examples)
        return actor
    if not (isinstance(actor, dict) and "model" in actor and "tokenizer" in actor):
        return actor

    try:
        _torch_weighted_sft(actor, examples)
    except Exception as exc:  # pragma: no cover - depends on optional GPU stack
        actor["last_lora_error"] = f"{type(exc).__name__}: {exc}"
    return actor


def _torch_weighted_sft(actor: dict[str, Any], examples: Sequence[dict[str, Any]]) -> None:
    import torch

    model = actor["model"]
    tokenizer = actor["tokenizer"]
    if actor.get("apply_lora", True) and not hasattr(model, "peft_config"):
        with suppress(Exception):
            from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

            if bool(getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False)):
                model = prepare_model_for_kbit_training(model)

            model = get_peft_model(
                model,
                LoraConfig(
                    r=int(actor.get("lora_r", os.getenv("TEMPO_ARC_LORA_R", "16"))),
                    lora_alpha=int(actor.get("lora_alpha", os.getenv("TEMPO_ARC_LORA_ALPHA", "32"))),
                    lora_dropout=float(actor.get("lora_dropout", 0.0)),
                    bias="none",
                    task_type=TaskType.CAUSAL_LM,
                    target_modules=actor.get(
                        "target_modules",
                        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    ),
                ),
            )
            actor["model"] = model

    device = actor.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = getattr(tokenizer, "eos_token", None) or getattr(tokenizer, "unk_token", None)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    max_length = int(actor.get("max_length", os.getenv("TEMPO_ARC_MAX_LENGTH", "3072")))
    batch_size = int(actor.get("batch_size", os.getenv("TEMPO_ARC_SFT_BATCH_SIZE", "1")))
    steps = int(actor.get("sft_steps", os.getenv("TEMPO_ARC_SFT_STEPS", "8")))
    lr = float(actor.get("learning_rate", os.getenv("TEMPO_ARC_LEARNING_RATE", "2e-5")))
    actor["last_lora_stats"] = {
        "examples": len(examples),
        "tokenized_examples": 0,
        "steps": steps,
        "losses": [],
    }
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    tokenized = [_tokenize_sft_example(tokenizer, ex, max_length=max_length) for ex in examples]
    tokenized = [item for item in tokenized if item is not None]
    actor["last_lora_stats"]["tokenized_examples"] = len(tokenized)
    if not tokenized:
        return

    rng = random.Random(int(actor.get("seed", 2026)))
    loss_callback = actor.get("loss_callback")
    for step_idx in range(steps):
        batch_rows = [rng.choice(tokenized) for _ in range(batch_size)]
        batch = _collate_sft_batch(batch_rows, pad_id=pad_id, device=device)
        weights = batch.pop("weights")
        outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        logits = outputs.logits[:, :-1, :].contiguous()
        labels = batch["labels"][:, 1:].contiguous()
        mask = labels.ne(-100)
        safe_labels = labels.masked_fill(~mask, 0)
        token_loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.shape[-1]),
            safe_labels.view(-1),
            reduction="none",
        ).view(labels.shape)
        per_example = (token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        loss = (per_example * weights).sum() / weights.sum().clamp_min(1e-6)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss_value = float(loss.detach().cpu())
        actor["last_lora_stats"]["losses"].append(loss_value)
        if callable(loss_callback):
            loss_callback(
                {
                    "stage": actor.get("stage", "sft"),
                    "step": step_idx + 1,
                    "steps": steps,
                    "loss": loss_value,
                    "examples": len(examples),
                    "tokenized_examples": len(tokenized),
                }
            )

    losses = actor["last_lora_stats"]["losses"]
    if losses:
        actor["last_lora_stats"].update(
            {
                "first_loss": losses[0],
                "last_loss": losses[-1],
                "mean_loss": sum(losses) / len(losses),
            }
        )

    with suppress(Exception):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    with suppress(Exception):
        model.eval()
    with suppress(Exception):
        del optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _tokenize_sft_example(tokenizer: Any, example: dict[str, Any], max_length: int) -> dict[str, Any] | None:
    target = example.get("target_grid") or example.get("grid")
    answer = str(example.get("answer") or example.get("response") or _response_text(target))
    prompt_ids = tokenizer(str(example["prompt"]), add_special_tokens=True)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None and (not answer_ids or answer_ids[-1] != eos):
        answer_ids = [*answer_ids, int(eos)]
    input_ids = [*prompt_ids, *answer_ids]
    if len(input_ids) > max_length or not answer_ids:
        return None
    return {
        "input_ids": input_ids,
        "labels": [-100] * len(prompt_ids) + answer_ids,
        "weight": float(example.get("weight", 1.0)),
    }


def _collate_sft_batch(rows: Sequence[dict[str, Any]], pad_id: int, device: str) -> dict[str, Any]:
    import torch

    max_len = max(len(row["input_ids"]) for row in rows)
    input_ids = []
    labels = []
    attention = []
    weights = []
    for row in rows:
        pad = max_len - len(row["input_ids"])
        input_ids.append(row["input_ids"] + [pad_id] * pad)
        labels.append(row["labels"] + [-100] * pad)
        attention.append([1] * len(row["input_ids"]) + [0] * pad)
        weights.append(float(row["weight"]))
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention, dtype=torch.long, device=device),
        "weights": torch.tensor(weights, dtype=torch.float32, device=device),
    }
