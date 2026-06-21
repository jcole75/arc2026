#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


EOS_ID = 15
ASSISTANT_ID = 12
PAD_ID = 13
NEWLINE_ID = 10
ALLOWED_ARC_IDS = list(range(10)) + [NEWLINE_ID, EOS_ID]
GEOMETRY_AUGS = (
    "identity",
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "anti_transpose",
)


def grid_to_text(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(int(cell)) for cell in row) for row in grid)


def text_to_grid(text: str) -> list[list[int]]:
    rows = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append([int(ch) for ch in line])
    return rows


def grid_key(grid: list[list[int]] | None) -> tuple[tuple[int, ...], ...] | None:
    if grid is None:
        return None
    return tuple(tuple(int(v) for v in row) for row in grid)


def format_source(train_pairs: list[dict[str, Any]], query_input: list[list[int]]) -> str:
    chunks = []
    for pair in train_pairs:
        chunks.append(
            "<|im_start|>user\n"
            + grid_to_text(pair["input"])
            + "<|im_end|><|im_start|>assistant\n"
            + grid_to_text(pair["output"])
            + "<|im_end|>"
        )
    chunks.append(
        "<|im_start|>user\n"
        + grid_to_text(query_input)
        + "<|im_end|><|im_start|>assistant\n"
    )
    return "".join(chunks)


def format_target(output_grid: list[list[int]]) -> str:
    return grid_to_text(output_grid) + "<|im_end|>"


def messages_to_source_target(messages: list[dict[str, str]]) -> tuple[str, str] | None:
    if len(messages) < 2 or len(messages) % 2 != 0:
        return None
    if any(messages[i].get("role") != "user" for i in range(0, len(messages), 2)):
        return None
    if any(messages[i].get("role") != "assistant" for i in range(1, len(messages), 2)):
        return None
    chunks = []
    for i in range(0, len(messages) - 2, 2):
        chunks.append(
            "<|im_start|>user\n"
            + messages[i]["content"].strip()
            + "<|im_end|><|im_start|>assistant\n"
            + messages[i + 1]["content"].strip()
            + "<|im_end|>"
        )
    source = (
        "".join(chunks)
        + "<|im_start|>user\n"
        + messages[-2]["content"].strip()
        + "<|im_end|><|im_start|>assistant\n"
    )
    target = messages[-1]["content"].strip() + "<|im_end|>"
    return source, target


def _left_truncate_ids(token_ids: list[int], max_tokens: int | None) -> tuple[list[int], int, bool]:
    original_len = len(token_ids)
    if max_tokens is not None and max_tokens > 0 and original_len > max_tokens:
        return token_ids[-max_tokens:], original_len, True
    return token_ids, original_len, False


def encode_seq2seq(
    tokenizer,
    source: str,
    target: str,
    device: torch.device,
    max_source_tokens: int | None = None,
) -> dict[str, Any]:
    source_ids = tokenizer.encode(source, add_special_tokens=False)
    source_ids, original_source_len, was_truncated = _left_truncate_ids(source_ids, max_source_tokens)
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    decoder_input_ids = [ASSISTANT_ID] + target_ids[:-1]
    return {
        "input_ids": torch.tensor([source_ids], dtype=torch.long, device=device),
        "attention_mask": torch.ones((1, len(source_ids)), dtype=torch.long, device=device),
        "decoder_input_ids": torch.tensor([decoder_input_ids], dtype=torch.long, device=device),
        "labels": torch.tensor([target_ids], dtype=torch.long, device=device),
        "source_len": len(source_ids),
        "source_len_original": original_source_len,
        "source_truncated": was_truncated,
        "target_len": len(target_ids),
    }


def encode_messages(
    tokenizer,
    messages: list[dict[str, str]],
    device: torch.device,
    max_source_tokens: int | None,
) -> dict[str, Any] | None:
    parsed = messages_to_source_target(messages)
    if parsed is None:
        return None
    source, target = parsed
    return encode_seq2seq(tokenizer, source, target, device, max_source_tokens=max_source_tokens)


def apply_perm_grid(grid: list[list[int]], perm: np.ndarray) -> list[list[int]]:
    return [[int(perm[int(cell)]) for cell in row] for row in grid]


def inverse_perm_grid(grid: list[list[int]], perm: np.ndarray) -> list[list[int]]:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=perm.dtype)
    return [[int(inv[int(cell)]) for cell in row] for row in grid]


def _array_to_grid(array: np.ndarray) -> list[list[int]]:
    return [[int(cell) for cell in row] for row in np.asarray(array, dtype=np.int64).tolist()]


def apply_geom_grid(grid: list[list[int]], geom: str) -> list[list[int]]:
    array = np.asarray(grid, dtype=np.int64)
    if geom == "identity":
        out = array
    elif geom == "rot90":
        out = np.rot90(array, 1)
    elif geom == "rot180":
        out = np.rot90(array, 2)
    elif geom == "rot270":
        out = np.rot90(array, -1)
    elif geom == "flip_h":
        out = np.fliplr(array)
    elif geom == "flip_v":
        out = np.flipud(array)
    elif geom == "transpose":
        out = array.T
    elif geom == "anti_transpose":
        out = np.flipud(np.fliplr(array)).T
    else:
        raise ValueError(f"Unknown geometry augmentation: {geom}")
    return _array_to_grid(out)


def inverse_geom_grid(grid: list[list[int]], geom: str) -> list[list[int]]:
    if geom == "identity":
        return grid
    if geom == "rot90":
        return apply_geom_grid(grid, "rot270")
    if geom == "rot270":
        return apply_geom_grid(grid, "rot90")
    if geom in {"rot180", "flip_h", "flip_v", "transpose", "anti_transpose"}:
        return apply_geom_grid(grid, geom)
    raise ValueError(f"Unknown geometry augmentation: {geom}")


def normalize_augmentation(augmentation: Any) -> dict[str, Any]:
    if isinstance(augmentation, np.ndarray):
        return {"perm": augmentation, "geom": "identity"}
    if isinstance(augmentation, dict):
        perm = augmentation.get("perm")
        if not isinstance(perm, np.ndarray):
            perm = np.asarray(perm, dtype=np.int64)
        return {"perm": perm, "geom": str(augmentation.get("geom") or "identity")}
    raise TypeError(f"Unsupported augmentation spec: {type(augmentation)!r}")


def apply_aug_grid(grid: list[list[int]], augmentation: Any) -> list[list[int]]:
    aug = normalize_augmentation(augmentation)
    return apply_geom_grid(apply_perm_grid(grid, aug["perm"]), aug["geom"])


def inverse_aug_grid(grid: list[list[int]], augmentation: Any) -> list[list[int]]:
    aug = normalize_augmentation(augmentation)
    return inverse_perm_grid(inverse_geom_grid(grid, aug["geom"]), aug["perm"])


def permute_pair(pair: dict[str, Any], perm: np.ndarray) -> dict[str, Any]:
    return {
        "input": apply_perm_grid(pair["input"], perm),
        "output": apply_perm_grid(pair["output"], perm),
    }


def augment_pair(pair: dict[str, Any], augmentation: Any) -> dict[str, Any]:
    return {
        "input": apply_aug_grid(pair["input"], augmentation),
        "output": apply_aug_grid(pair["output"], augmentation),
    }


def make_permutations(count: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    perms = [np.arange(10, dtype=np.int64)]
    while len(perms) < count:
        candidate = rng.permutation(10).astype(np.int64)
        if not any(np.array_equal(candidate, existing) for existing in perms):
            perms.append(candidate)
    return perms


def make_augmentations(count: int, seed: int, include_geometric: bool = False) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    geoms = GEOMETRY_AUGS if include_geometric else ("identity",)
    augmentations = [{"perm": np.arange(10, dtype=np.int64), "geom": "identity"}]
    seen = {(tuple(range(10)), "identity")}
    while len(augmentations) < count:
        perm = rng.permutation(10).astype(np.int64)
        geom = geoms[len(augmentations) % len(geoms)]
        key = (tuple(int(x) for x in perm.tolist()), geom)
        if key in seen:
            continue
        seen.add(key)
        augmentations.append({"perm": perm, "geom": geom})
    return augmentations


def parse_generated_grid(token_ids: list[int]) -> list[list[int]] | None:
    rows: list[list[int]] = []
    row: list[int] = []
    for token_id in token_ids:
        token_id = int(token_id)
        if token_id == EOS_ID:
            break
        if 0 <= token_id <= 9:
            row.append(token_id)
        elif token_id == NEWLINE_ID:
            if row:
                rows.append(row)
                row = []
        else:
            continue
    if row:
        rows.append(row)
    if not rows:
        return None
    width = len(rows[0])
    if width == 0 or any(len(r) != width for r in rows):
        return None
    if len(rows) > 30 or width > 30:
        return None
    return rows


def build_ttt_samples(
    task: dict[str, Any],
    tokenizer,
    device: torch.device,
    color_augs: int,
    seed: int,
    max_source_tokens: int,
    geometric_augs: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    samples = []
    train = task["train"]
    augmentations = make_augmentations(color_augs, seed, include_geometric=geometric_augs)
    for augmentation in augmentations:
        augmented_train = [augment_pair(pair, augmentation) for pair in train]
        for heldout_idx, heldout in enumerate(augmented_train):
            context = [pair for i, pair in enumerate(augmented_train) if i != heldout_idx]
            source = format_source(context, heldout["input"])
            target = format_target(heldout["output"])
            samples.append(
                encode_seq2seq(
                    tokenizer,
                    source,
                    target,
                    device,
                    max_source_tokens=max_source_tokens,
                )
            )
    return samples, augmentations


def maybe_init_wandb(args: argparse.Namespace):
    enabled = os.environ.get("ARC_ENABLE_WANDB", "true").lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return None
    try:
        import wandb
    except Exception as exc:
        print(f"W&B unavailable: {exc}", flush=True)
        return None
    (args.output_dir / "wandb").mkdir(parents=True, exist_ok=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    wandb.init(
        project=os.environ.get("WANDB_PROJECT", "arc2026-qwenarc-t5"),
        name=os.environ.get("WANDB_NAME", args.run_name),
        mode=os.environ.get("WANDB_MODE", "online"),
        dir=str(args.output_dir / "wandb"),
        config=config,
    )
    return wandb


def _define_wandb_step_metric(wandb, log_prefix: str) -> None:
    try:
        wandb.define_metric(f"{log_prefix}/step")
        wandb.define_metric(f"{log_prefix}/*", step_metric=f"{log_prefix}/step")
    except Exception:
        pass


def _format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "?"
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def _progress_suffix(done: int, total: int, started: float) -> str:
    elapsed = time.perf_counter() - started
    rate = done / elapsed if elapsed > 0 and done > 0 else 0.0
    eta = (total - done) / rate if rate > 0 and total > done else 0.0
    pct = 100.0 * done / max(total, 1)
    return (
        f"{done}/{total} ({pct:.1f}%) "
        f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta)} "
        f"rate={rate:.3f}/s"
    )


def trainable_state_dict_cpu(model) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def collate_seq2seq_batch(samples: list[dict[str, Any]], pad_token_id: int = PAD_ID) -> dict[str, torch.Tensor]:
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    device = samples[0]["input_ids"].device
    batch_size = len(samples)
    max_source = max(int(sample["input_ids"].shape[1]) for sample in samples)
    max_target = max(int(sample["labels"].shape[1]) for sample in samples)

    input_ids = torch.full((batch_size, max_source), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch_size, max_source), dtype=torch.long, device=device)
    decoder_input_ids = torch.full((batch_size, max_target), pad_token_id, dtype=torch.long, device=device)
    labels = torch.full((batch_size, max_target), -100, dtype=torch.long, device=device)

    for row, sample in enumerate(samples):
        source_len = int(sample["input_ids"].shape[1])
        target_len = int(sample["labels"].shape[1])
        input_ids[row, :source_len] = sample["input_ids"][0]
        attention_mask[row, :source_len] = sample["attention_mask"][0]
        decoder_input_ids[row, :target_len] = sample["decoder_input_ids"][0]
        labels[row, :target_len] = sample["labels"][0]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "decoder_input_ids": decoder_input_ids,
        "labels": labels,
    }


def train_on_batches(
    model,
    batches: list[dict[str, Any]],
    steps: int,
    lr: float,
    grad_accum: int,
    log_every: int,
    wandb=None,
    log_prefix: str = "train",
    batch_size: int = 1,
) -> dict[str, Any]:
    if not batches or steps <= 0:
        return {"steps": 0, "loss_first": None, "loss_last": None, "loss_mean": None}
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.0,
    )
    losses = []
    accs = []
    model.train()
    batch_index = 0
    started = time.perf_counter()
    batch_size = max(1, int(batch_size))
    print(
        f"    {log_prefix} starting: steps={steps} batch_size={batch_size} "
        f"grad_accum={grad_accum} effective_batch={batch_size * grad_accum}",
        flush=True,
    )
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_correct = 0
        step_total = 0
        for _ in range(grad_accum):
            samples = [batches[(batch_index + offset) % len(batches)] for offset in range(batch_size)]
            batch_index += batch_size
            batch = samples[0] if batch_size == 1 else collate_seq2seq_batch(samples)
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                decoder_input_ids=batch["decoder_input_ids"],
                labels=batch["labels"],
            )
            loss = out.loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            (loss / grad_accum).backward()
            step_loss += float(loss.detach().cpu().item())
            with torch.no_grad():
                pred = out.logits.argmax(dim=-1)
                labels = batch["labels"]
                mask = labels.ne(-100)
                step_correct += int((pred[mask] == labels[mask]).sum().detach().cpu().item())
                step_total += int(mask.sum().detach().cpu().item())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        mean_loss = step_loss / grad_accum
        acc = step_correct / max(step_total, 1)
        losses.append(mean_loss)
        accs.append(acc)
        if log_every and (step + 1) % log_every == 0:
            print(
                f"    {log_prefix} step {_progress_suffix(step + 1, steps, started)} "
                f"loss={mean_loss:.4f} acc={acc:.4f}",
                flush=True,
            )
            if wandb is not None:
                _define_wandb_step_metric(wandb, log_prefix)
                wandb.log(
                    {
                        f"{log_prefix}/loss": mean_loss,
                        f"{log_prefix}/accuracy": acc,
                        f"{log_prefix}/step": step + 1,
                    }
                )
    return {
        "steps": steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch": batch_size * grad_accum,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_mean": sum(losses) / len(losses),
        "accuracy_last": accs[-1],
        "accuracy_mean": sum(accs) / len(accs),
    }


def collect_pretrain_batches(
    dataset_name: str,
    tokenizer,
    device: torch.device,
    max_source_tokens: int,
    needed_batches: int,
    pool_records: int,
    shuffle_buffer: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if needed_batches <= 0:
        return [], {"seen": 0, "skipped": 0, "kept": 0}
    ds = load_dataset(dataset_name, split="train", streaming=True)
    ds = ds.shuffle(buffer_size=shuffle_buffer, seed=seed)
    batches = []
    seen = 0
    skipped = 0
    started = time.perf_counter()
    print(
        f"Collecting pretrain batches: need={needed_batches} pool={pool_records} "
        f"shuffle_buffer={shuffle_buffer}",
        flush=True,
    )
    for row in ds:
        if seen >= pool_records or len(batches) >= needed_batches:
            break
        seen += 1
        encoded = encode_messages(tokenizer, row.get("messages") or [], device, max_source_tokens)
        if encoded is None:
            skipped += 1
            continue
        batches.append(encoded)
        if len(batches) == 1 or len(batches) % 250 == 0:
            print(
                f"    collect kept={len(batches)}/{needed_batches} seen={seen} "
                f"skipped={skipped} elapsed={_format_duration(time.perf_counter() - started)}",
                flush=True,
            )
    if len(batches) < needed_batches:
        raise RuntimeError(
            f"Only collected {len(batches)} pretrain batches; need {needed_batches}. "
            f"seen={seen} skipped={skipped}"
        )
    return batches, {"seen": seen, "skipped": skipped, "kept": len(batches)}


def pixel_accuracy(prediction: list[list[int]] | None, expected: list[list[int]]) -> float:
    if prediction is None:
        return 0.0
    rows = max(len(prediction), len(expected))
    cols = max(
        max((len(r) for r in prediction), default=0),
        max((len(r) for r in expected), default=0),
    )
    if rows == 0 or cols == 0:
        return 0.0
    correct = 0
    total = rows * cols
    for r in range(rows):
        for c in range(cols):
            pv = prediction[r][c] if r < len(prediction) and c < len(prediction[r]) else None
            ev = expected[r][c] if r < len(expected) and c < len(expected[r]) else None
            if pv == ev:
                correct += 1
    return correct / total


@torch.no_grad()
def generate_batch(
    model,
    tokenizer,
    sources: list[str],
    device: torch.device,
    max_new_tokens: int,
    max_source_tokens: int | None = None,
    progress_label: str | None = None,
    token_log_every: int = 64,
) -> tuple[list[list[int]], list[int]]:
    encoded_sources = [
        _left_truncate_ids(tokenizer.encode(source, add_special_tokens=False), max_source_tokens)
        for source in sources
    ]
    source_ids = [ids for ids, _, _ in encoded_sources]
    truncated = sum(int(was_truncated) for _, _, was_truncated in encoded_sources)
    original_max_len = max((original_len for _, original_len, _ in encoded_sources), default=0)
    max_len = max(len(ids) for ids in source_ids)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((len(source_ids), max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(source_ids), max_len), dtype=torch.long, device=device)
    for row, ids in enumerate(source_ids):
        input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[row, : len(ids)] = 1

    model.eval()
    allowed = torch.tensor(ALLOWED_ARC_IDS, device=device, dtype=torch.long)
    encoder_hidden_states = model.encode(input_ids, attention_mask)
    generated = torch.full(
        (len(source_ids), 1),
        ASSISTANT_ID,
        device=device,
        dtype=torch.long,
    )
    done = torch.zeros(len(source_ids), device=device, dtype=torch.bool)
    started = time.perf_counter()
    if progress_label:
        print(
            f"    {progress_label}: generate start prompts={len(source_ids)} "
            f"source_max={max_len} original_source_max={original_max_len} "
            f"truncated={truncated} max_new_tokens={max_new_tokens}",
            flush=True,
        )
    for token_index in range(max_new_tokens):
        logits = model.decode(generated, encoder_hidden_states, attention_mask)[:, -1, :]
        masked = torch.full_like(logits, torch.finfo(logits.dtype).min)
        masked[:, allowed] = logits[:, allowed]
        next_token = masked.argmax(dim=-1)
        next_token = torch.where(done, torch.full_like(next_token, EOS_ID), next_token)
        generated = torch.cat([generated, next_token[:, None]], dim=-1)
        done |= next_token.eq(EOS_ID)
        if progress_label and (
            token_index == 0
            or (token_index + 1) % token_log_every == 0
            or bool(done.all().item())
            or token_index + 1 == max_new_tokens
        ):
            elapsed = time.perf_counter() - started
            rate = (token_index + 1) / elapsed if elapsed > 0 else 0.0
            eta = (max_new_tokens - token_index - 1) / rate if rate > 0 else 0.0
            print(
                f"    {progress_label}: tokens={token_index + 1}/{max_new_tokens} "
                f"done={int(done.sum().item())}/{len(source_ids)} "
                f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta)}",
                flush=True,
            )
        if bool(done.all().item()):
            break
    outputs = []
    for row in generated[:, 1:].detach().cpu().tolist():
        if EOS_ID in row:
            row = row[: row.index(EOS_ID) + 1]
        outputs.append(row)
    return outputs, [len(ids) for ids in source_ids]


def eval_task_airv(
    model,
    tokenizer,
    task: dict[str, Any],
    expected: list[list[int]],
    device: torch.device,
    inference_items: int,
    seed: int,
    max_new_tokens: int,
    eval_batch_size: int,
    max_source_tokens: int | None = None,
    augmentations: list[Any] | None = None,
) -> dict[str, Any]:
    model.eval()
    if augmentations is None:
        base_augmentations = make_augmentations(inference_items, seed, include_geometric=False)
        aug_source = "sampled_color"
    else:
        if not augmentations:
            raise ValueError("AIRV augmentations list cannot be empty")
        base_augmentations = [normalize_augmentation(aug) for aug in augmentations]
        aug_source = "ttt"
    augs = [base_augmentations[index % len(base_augmentations)] for index in range(inference_items)]
    unique_aug_count = len(
        {
            (
                tuple(int(x) for x in normalize_augmentation(aug)["perm"].tolist()),
                normalize_augmentation(aug)["geom"],
            )
            for aug in base_augmentations
        }
    )
    vote_counter: Counter[tuple[tuple[int, ...], ...]] = Counter()
    first_seen = {}
    attempts = []
    source_lens = []
    generated_lengths = []
    invalid = 0
    started = time.perf_counter()
    total_batches = math.ceil(len(augs) / max(eval_batch_size, 1))
    print(
        f"    airv starting: items={len(augs)} eval_batch_size={eval_batch_size} "
        f"batches={total_batches} aug_source={aug_source} unique_augs={unique_aug_count}",
        flush=True,
    )
    for batch_num, batch_start in enumerate(range(0, len(augs), eval_batch_size), start=1):
        batch_augs = augs[batch_start : batch_start + eval_batch_size]
        sources = []
        for augmentation in batch_augs:
            train_pairs = [augment_pair(pair, augmentation) for pair in task["train"]]
            query = apply_aug_grid(task["test"][0]["input"], augmentation)
            sources.append(format_source(train_pairs, query))
        print(
            f"    airv batch {batch_num}/{total_batches} starting "
            f"prompts={len(sources)} overall={_progress_suffix(batch_start, len(augs), started)}",
            flush=True,
        )
        generated_batch, batch_source_lens = generate_batch(
            model,
            tokenizer,
            sources,
            device,
            max_new_tokens=max_new_tokens,
            max_source_tokens=max_source_tokens,
            progress_label=f"airv batch {batch_num}/{total_batches}",
        )
        source_lens.extend(batch_source_lens)
        for offset, (augmentation, generated_ids) in enumerate(zip(batch_augs, generated_batch)):
            idx = batch_start + offset
            generated_lengths.append(len(generated_ids))
            pred_perm = parse_generated_grid(generated_ids)
            pred = inverse_aug_grid(pred_perm, augmentation) if pred_perm is not None else None
            key = grid_key(pred)
            if key is None:
                invalid += 1
                continue
            vote_counter[key] += 1
            first_seen.setdefault(key, idx)
        print(
            f"    airv batch {batch_num}/{total_batches} done "
            f"overall={_progress_suffix(min(batch_start + len(batch_augs), len(augs)), len(augs), started)} "
            f"unique={len(vote_counter)} invalid={invalid}",
            flush=True,
        )
    ranked = sorted(vote_counter.items(), key=lambda item: (-item[1], first_seen[item[0]]))
    for key, votes in ranked:
        grid = [list(row) for row in key]
        attempts.append(
            {
                "votes": votes,
                "pixel_accuracy": pixel_accuracy(grid, expected),
                "correct": grid == expected,
                "prediction": grid,
            }
        )
    top1 = bool(attempts and attempts[0]["correct"])
    top2 = any(item["correct"] for item in attempts[:2])
    topmax = any(item["correct"] for item in attempts)
    best_pixel_1 = attempts[0]["pixel_accuracy"] if attempts else 0.0
    best_pixel_2 = max((item["pixel_accuracy"] for item in attempts[:2]), default=0.0)
    return {
        "top1": top1,
        "top2": top2,
        "topmax": topmax,
        "best_pixel_1": best_pixel_1,
        "best_pixel_2": best_pixel_2,
        "attempts": attempts[:10],
        "unique_predictions": len(attempts),
        "airv_augmentation_source": aug_source,
        "airv_unique_augmentations": unique_aug_count,
        "invalid_generations": invalid,
        "generated_lengths": generated_lengths,
        "source_len_max": max(source_lens) if source_lens else 0,
        "seconds": time.perf_counter() - started,
    }


def resolve_model_paths(snapshot_path: str, manifest_path: Path, manifest: dict[str, Any]):
    encoder_model = manifest.get("encoder_model_path")
    decoder_model = manifest.get("decoder_model_path") or manifest.get("base_model_path")
    if not encoder_model or not decoder_model:
        raise SystemExit("Need encoder_model_path and decoder_model_path in manifest")
    encoder_path = manifest_path.parent / encoder_model
    decoder_path = manifest_path.parent / decoder_model
    return str(encoder_path.resolve()), str(decoder_path.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain QwenARC-T5 and run hard-N eval.")
    parser.add_argument("--repo-id", default="mindware/qwenarc-t5-4e2d16t-qwen4b-sft139-step27200-upperhalf")
    parser.add_argument("--cache-dir", default="/media/jcole75/8T/hf_cache")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dataset", default="mindware/nvarc-augmented-rebuilt-v2-balanced")
    parser.add_argument("--pretrain-pool-records", type=int, default=50000)
    parser.add_argument("--pretrain-steps", type=int, default=1000)
    parser.add_argument("--pretrain-batch-size", type=int, default=1)
    parser.add_argument("--pretrain-grad-accum", type=int, default=2)
    parser.add_argument("--pretrain-lr", type=float, default=5e-4)
    parser.add_argument("--shuffle-buffer", type=int, default=4096)
    parser.add_argument("--challenges", type=Path, default=Path("data/arc-agi-1-5_eval_set_100_hard_challenges.json"))
    parser.add_argument("--solutions", type=Path, default=Path("data/arc-agi-1-5_eval_set_100_hard_solutions.json"))
    parser.add_argument("--task-ids", default="task_11,task_20,task_21")
    parser.add_argument("--color-augs", type=int, default=4)
    parser.add_argument("--ttt-steps", type=int, default=256)
    parser.add_argument("--ttt-batch-size", type=int, default=1)
    parser.add_argument("--ttt-grad-accum", type=int, default=1)
    parser.add_argument("--ttt-lr", type=float, default=5e-4)
    parser.add_argument("--inference-items", type=int, default=50)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--max-source-tokens", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=930)
    parser.add_argument("--seed", type=int, default=20260522)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.run_name = args.run_name or args.output_dir.name

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.environ.setdefault("HF_HOME", args.cache_dir)
    os.environ.setdefault("HF_HUB_CACHE", str(Path(args.cache_dir) / "hub"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    snapshot = snapshot_download(args.repo_id, token=True, cache_dir=args.cache_dir)
    snapshot_path = Path(snapshot)
    manifest_path = snapshot_path / "qwenarc_t5_config.json"
    manifest = json.loads(manifest_path.read_text())
    encoder_model, decoder_model = resolve_model_paths(snapshot, manifest_path, manifest)
    sys.path.insert(0, str(snapshot_path))
    from qwenarc_t5_model import QwenArcT5ForConditionalGeneration

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(decoder_model, trust_remote_code=True)
    wandb = maybe_init_wandb(args)

    print(f"Loading QwenARC-T5 encoder={encoder_model} decoder={decoder_model}", flush=True)
    load_start = time.perf_counter()
    model = QwenArcT5ForConditionalGeneration(
        encoder_model_path=encoder_model,
        decoder_model_path=decoder_model,
        cross_attention_layers=manifest.get("cross_attention_layers", "upper_half"),
        torch_dtype=dtype,
    ).to(device=device, dtype=dtype)
    model.freeze_backbones_for_warmup(train_lm_head=False)
    load_seconds = time.perf_counter() - load_start
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Model loaded in {load_seconds:.1f}s; total_params={total_params:,}; "
        f"trainable={trainable_params:,}",
        flush=True,
    )

    needed_batches = args.pretrain_steps * args.pretrain_grad_accum * max(args.pretrain_batch_size, 1)
    print(
        f"Collecting pretrain batches: needed={needed_batches} pool={args.pretrain_pool_records}",
        flush=True,
    )
    pretrain_batches, collect_stats = collect_pretrain_batches(
        args.dataset,
        tokenizer,
        device,
        args.max_source_tokens,
        needed_batches,
        args.pretrain_pool_records,
        args.shuffle_buffer,
        args.seed,
    )
    print(f"Pretrain collection stats: {collect_stats}", flush=True)

    pretrain_start = time.perf_counter()
    pretrain_stats = train_on_batches(
        model,
        pretrain_batches,
        steps=args.pretrain_steps,
        lr=args.pretrain_lr,
        grad_accum=args.pretrain_grad_accum,
        log_every=args.log_every,
        wandb=wandb,
        log_prefix="pretrain",
        batch_size=args.pretrain_batch_size,
    )
    pretrain_seconds = time.perf_counter() - pretrain_start
    pretrained_state = trainable_state_dict_cpu(model)
    checkpoint_path = args.output_dir / "pretrained_trainable_state.pt"
    torch.save(
        {
            "state_dict": pretrained_state,
            "args": vars(args),
            "pretrain_stats": pretrain_stats,
            "collect_stats": collect_stats,
        },
        checkpoint_path,
    )
    print(f"Saved pretrained trainable state: {checkpoint_path}", flush=True)

    challenges_path = args.challenges if args.challenges.is_absolute() else Path.cwd() / args.challenges
    solutions_path = args.solutions if args.solutions.is_absolute() else Path.cwd() / args.solutions
    challenges = json.loads(challenges_path.read_text())
    solutions = json.loads(solutions_path.read_text())
    keys = [item.strip() for item in args.task_ids.split(",") if item.strip()]
    results = []
    eval_start = time.perf_counter()
    for index, key in enumerate(keys, start=1):
        print(f"[{index}/{len(keys)}] {key}", flush=True)
        model.load_trainable_state_dict_cpu(pretrained_state)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        task = challenges[key]
        expected = solutions[key][0]
        ttt_samples, _ = build_ttt_samples(
            task,
            tokenizer,
            device,
            color_augs=args.color_augs,
            seed=args.seed + index,
            max_source_tokens=args.max_source_tokens,
        )
        print(f"    ttt_samples={len(ttt_samples)}", flush=True)
        ttt_start = time.perf_counter()
        ttt_stats = train_on_batches(
            model,
            ttt_samples,
            steps=args.ttt_steps,
            lr=args.ttt_lr,
            grad_accum=args.ttt_grad_accum,
            log_every=max(args.log_every, 8),
            wandb=wandb,
            log_prefix=f"ttt/{key}",
            batch_size=args.ttt_batch_size,
        )
        ttt_seconds = time.perf_counter() - ttt_start
        eval_stats = eval_task_airv(
            model,
            tokenizer,
            task,
            expected,
            device,
            inference_items=args.inference_items,
            seed=args.seed + 1000 + index,
            max_new_tokens=args.max_new_tokens,
            eval_batch_size=args.eval_batch_size,
            max_source_tokens=args.max_source_tokens,
        )
        record = {
            "key": key,
            "ttt_samples": len(ttt_samples),
            "ttt": ttt_stats,
            "ttt_seconds": ttt_seconds,
            "eval": eval_stats,
        }
        results.append(record)
        print(
            f"    top1={eval_stats['top1']} top2={eval_stats['top2']} "
            f"topmax={eval_stats['topmax']} pix2={eval_stats['best_pixel_2']:.3f} "
            f"invalid={eval_stats['invalid_generations']} gen_s={eval_stats['seconds']:.1f}",
            flush=True,
        )
        if wandb is not None:
            wandb.log(
                {
                    f"eval/{key}/top1": int(eval_stats["top1"]),
                    f"eval/{key}/top2": int(eval_stats["top2"]),
                    f"eval/{key}/topmax": int(eval_stats["topmax"]),
                    f"eval/{key}/best_pixel_2": eval_stats["best_pixel_2"],
                    f"eval/{key}/invalid_generations": eval_stats["invalid_generations"],
                }
            )
    eval_seconds = time.perf_counter() - eval_start
    top1 = sum(int(row["eval"]["top1"]) for row in results)
    top2 = sum(int(row["eval"]["top2"]) for row in results)
    topmax = sum(int(row["eval"]["topmax"]) for row in results)
    best_pixel_1 = sum(row["eval"]["best_pixel_1"] for row in results) / max(len(results), 1)
    best_pixel_2 = sum(row["eval"]["best_pixel_2"] for row in results) / max(len(results), 1)
    summary = {
        "status": "success",
        "repo_id": args.repo_id,
        "snapshot_path": str(snapshot_path),
        "encoder_model": encoder_model,
        "decoder_model": decoder_model,
        "encoding_note": "NVARC chat-style exact 16-token tokenizer, not T5Gemma digits-holdout numericchars.",
        "pretrain": {
            "steps": args.pretrain_steps,
            "batch_size": args.pretrain_batch_size,
            "grad_accum": args.pretrain_grad_accum,
            "effective_batch": args.pretrain_batch_size * args.pretrain_grad_accum,
            "pool_records": args.pretrain_pool_records,
            "seconds": pretrain_seconds,
            "stats": pretrain_stats,
            "collect_stats": collect_stats,
            "checkpoint_path": str(checkpoint_path),
        },
        "eval": {
            "keys": keys,
            "ttt_steps": args.ttt_steps,
            "ttt_batch_size": args.ttt_batch_size,
            "ttt_grad_accum": args.ttt_grad_accum,
            "ttt_effective_batch": args.ttt_batch_size * args.ttt_grad_accum,
            "inference_items": args.inference_items,
            "eval_batch_size": args.eval_batch_size,
            "seconds": eval_seconds,
            "top1": top1,
            "top2": top2,
            "topmax": topmax,
            "top1_rate": top1 / len(results) if results else math.nan,
            "top2_rate": top2 / len(results) if results else math.nan,
            "topmax_rate": topmax / len(results) if results else math.nan,
            "best_pixel_1_mean": best_pixel_1,
            "best_pixel_2_mean": best_pixel_2,
        },
        "load_seconds": load_seconds,
        "total_params": total_params,
        "trainable_params": trainable_params,
    }
    (args.output_dir / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in results),
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if wandb is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
