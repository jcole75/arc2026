#!/usr/bin/env python3
"""Prepare or run the bounded NVARC-4B Uno-style BF16 LoRA canary.

The default invocation is preparation-only.  A GPU run requires ``--run`` and
an explicit output directory on the approved 8T disk.  This script is a direct
PyTorch/Transformers loop and deliberately has no ``accelerate`` dependency.

The canary is label-safe with respect to ARC-2 evaluation queries: it reads
only ``train`` pairs from the public training and evaluation challenge files,
removes exact train-pair overlaps with evaluation tasks, and freezes a salted
128-task train / 16-task validation split before model training.  It does not
produce an ARC score or throughput claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast


try:
    from scripts.experimental.nvarc_uno_cpu_interface import (
        LORA_TARGETS,
        MASK_TOKEN_ID,
        NOISE_HIGH_EXCLUSIVE,
        NOISE_LOW,
        ProposalLayout,
        attach_projection_lora,
        build_proposal_layout,
        forward_layout,
        save_runtime_lora_adapter,
        validate_runtime_lora_adapter,
    )
except ModuleNotFoundError:  # direct ``python scripts/experimental/...`` execution
    from nvarc_uno_cpu_interface import (  # type: ignore[no-redef]
        LORA_TARGETS,
        MASK_TOKEN_ID,
        NOISE_HIGH_EXCLUSIVE,
        NOISE_LOW,
        ProposalLayout,
        attach_projection_lora,
        build_proposal_layout,
        forward_layout,
        save_runtime_lora_adapter,
        validate_runtime_lora_adapter,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUEUE_RUN_ROOT = Path("/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908")

DEFAULT_TRAIN_CHALLENGES = PROJECT_ROOT / "data/arc-agi-2_training_challenges.json"
DEFAULT_EVAL_CHALLENGES = PROJECT_ROOT / "data/arc-agi-2_evaluation_challenges.json"
DEFAULT_MODEL = Path(
    "/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle"
)
DEFAULT_OUTPUT = Path(
    "/media/jcole75/8T/arc2026-runs/nvarc_uno_bf16_canary_20260909"
)
DEFAULT_CACHE = Path("/media/jcole75/8T/arc2026-cache")
DEFAULT_LEASE = Path("/home/jcole75/arc2026/work/runtime/arc-local3090-research.lock")
DEFAULT_RUNTIME = Path(
    "/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python"
)
DEFAULT_AR_CANARY_PLAN = Path(
    "/media/jcole75/8T/arc2026-runs/nvarc_uno_ar_canary_20260909_retry2/PLAN.json"
)
SPLIT_SALT = "nvarc-uno-salted128tasktrain-16taskvalidation-20260909-v1"
SEED = 20260909
BLOCK_SIZE = 4
MAX_PREFIX_TOKENS = 128
TRAIN_TASK_COUNT = 128
VALIDATION_TASK_COUNT = 16
OPTIMIZER_STEPS = 16
MICRO_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 1e-4
LORA_RANK = 8
LORA_ALPHA = 16


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_provenance(model_path: Path) -> dict[str, Any]:
    """Bind model files to the already verified AR canary checkpoint receipt.

    The preceding AR compatibility canary hashed both checkpoint shards.  Use
    that exact receipt when it matches this local model; if it is unavailable
    or does not match the small metadata files, hash the full local file set
    before admitting a GPU run.
    """

    index_path = model_path / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"missing checkpoint index: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shard_names = sorted(set(str(value) for value in index.get("weight_map", {}).values()))
    if not shard_names:
        raise ValueError("checkpoint index has no weight shards")
    required_names = sorted(
        set(shard_names)
        | {"config.json", "tokenizer.json", "tokenizer_config.json", index_path.name}
    )
    if not all((model_path / name).is_file() for name in required_names):
        missing = [name for name in required_names if not (model_path / name).is_file()]
        raise FileNotFoundError(f"checkpoint files missing: {missing}")

    prior_hashes: dict[str, str] = {}
    prior_sha256: str | None = None
    prior_matches = False
    if DEFAULT_AR_CANARY_PLAN.is_file():
        try:
            prior = json.loads(DEFAULT_AR_CANARY_PLAN.read_text(encoding="utf-8"))
            if Path(str(prior.get("model", ""))).resolve() == model_path.resolve():
                prior_hashes = {
                    str(name): str(value)
                    for name, value in dict(prior.get("model_files_sha256", {})).items()
                }
                prior_sha256 = sha256_file(DEFAULT_AR_CANARY_PLAN)
                metadata_names = {"config.json", "tokenizer.json", "tokenizer_config.json", index_path.name}
                prior_matches = metadata_names.issubset(prior_hashes) and all(
                    sha256_file(model_path / name) == prior_hashes[name]
                    for name in metadata_names
                ) and set(shard_names).issubset(prior_hashes)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            prior_hashes = {}
            prior_sha256 = None

    if prior_matches:
        file_hashes = {name: prior_hashes[name] for name in required_names}
        return {
            "files_sha256": file_hashes,
            "hash_source": "matched_prior_ar_canary_plan",
            "prior_ar_canary_plan": str(DEFAULT_AR_CANARY_PLAN),
            "prior_ar_canary_plan_sha256": prior_sha256,
            "shards_rehashed": False,
        }

    file_hashes = {name: sha256_file(model_path / name) for name in required_names}
    return {
        "files_sha256": file_hashes,
        "hash_source": "fresh_local_hash_before_launch",
        "prior_ar_canary_plan": str(DEFAULT_AR_CANARY_PLAN),
        "prior_ar_canary_plan_sha256": prior_sha256,
        "shards_rehashed": True,
    }


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def pair_digest(pair: dict[str, Any]) -> str:
    if not isinstance(pair, dict) or "input" not in pair or "output" not in pair:
        raise ValueError("ARC train pair must contain input and output")
    return hashlib.sha256(
        canonical_json({"input": pair["input"], "output": pair["output"]}).encode()
    ).hexdigest()


def _task_ids(challenges: dict[str, Any]) -> set[str]:
    return {str(task_id) for task_id in challenges}


def _ordered_ids(task_ids: list[str], salt: str) -> list[str]:
    return sorted(
        task_ids,
        key=lambda task_id: hashlib.sha256(f"{salt}:{task_id}".encode()).hexdigest(),
    )


def build_frozen_split(  # noqa: PLR0912
    training: dict[str, Any],
    evaluation: dict[str, Any],
    *,
    salt: str = SPLIT_SALT,
    train_task_count: int = TRAIN_TASK_COUNT,
    validation_task_count: int = VALIDATION_TASK_COUNT,
) -> dict[str, Any]:
    """Build a deterministic task split using only public train pairs."""

    evaluation_ids = _task_ids(evaluation)
    evaluation_pair_hashes: set[str] = set()
    for task in evaluation.values():
        for pair in task.get("train", []):
            evaluation_pair_hashes.add(pair_digest(pair))

    filtered_pairs: dict[str, list[dict[str, Any]]] = {}
    overlap_counts: dict[str, int] = {}
    eligible_ids: list[str] = []
    excluded_eval_task_count = 0
    excluded_short_output_task_ids: list[str] = []
    for task_id, task in training.items():
        task_id = str(task_id)
        if task_id in evaluation_ids:
            excluded_eval_task_count += 1
            continue
        kept: list[dict[str, Any]] = []
        overlaps = 0
        for pair in task.get("train", []):
            if pair_digest(pair) in evaluation_pair_hashes:
                overlaps += 1
                continue
            kept.append(pair)
        if overlaps:
            overlap_counts[task_id] = overlaps
        # A block4 denoising target must come from the assistant grid.  Keep
        # the split free of tasks that can only contribute 1-3 output tokens;
        # padding those tasks with EOS would turn the canary into an EOS
        # training experiment.  A task with at least one sufficiently long
        # pair may still contain shorter pairs; those are skipped per example.
        if kept and any(len(grid_to_text(pair["output"])) >= BLOCK_SIZE for pair in kept):
            filtered_pairs[task_id] = kept
            eligible_ids.append(task_id)
        elif kept:
            excluded_short_output_task_ids.append(task_id)

    ordered = _ordered_ids(eligible_ids, salt)
    train_count = int(train_task_count)
    validation_count = int(validation_task_count)
    required = train_count + validation_count
    if len(ordered) < required:
        raise ValueError(f"only {len(ordered)} eligible tasks; need {required}")
    # Keep the first salted train slice stable.  Choose validation IDs from
    # the remaining salted order while skipping tasks that would duplicate a
    # complete train pair.  This preserves task and content disjointness
    # without mutating a selected task's pairs.
    train_ids = ordered[:train_count]
    train_pair_hashes = {
        pair_digest(pair)
        for task_id in train_ids
        for pair in filtered_pairs[task_id]
    }
    validation_ids: list[str] = []
    validation_candidates_skipped_for_pair_overlap: list[str] = []
    for task_id in ordered[train_count:]:
        task_hashes = {pair_digest(pair) for pair in filtered_pairs[task_id]}
        if task_hashes & train_pair_hashes:
            validation_candidates_skipped_for_pair_overlap.append(task_id)
            continue
        validation_ids.append(task_id)
        if len(validation_ids) == validation_count:
            break
    if len(validation_ids) != validation_count:
        raise ValueError(
            "not enough content-disjoint validation tasks after the frozen train slice: "
            f"need {validation_count}, got {len(validation_ids)}"
        )
    if set(train_ids) & set(validation_ids):
        raise AssertionError("frozen train/validation task split overlaps")
    return {
        "salt": salt,
        "train_task_ids": train_ids,
        "validation_task_ids": validation_ids,
        "filtered_pairs": filtered_pairs,
        "train_pair_hashes": sorted(train_pair_hashes),
        "validation_pair_overlap_skipped_task_ids": validation_candidates_skipped_for_pair_overlap,
        "eligible_task_count": len(ordered),
        "excluded_evaluation_task_count": excluded_eval_task_count,
        "excluded_exact_pair_count": sum(overlap_counts.values()),
        "excluded_exact_pair_task_counts": overlap_counts,
        "excluded_short_output_task_ids": excluded_short_output_task_ids,
        "evaluation_task_ids": sorted(evaluation_ids),
        "evaluation_train_pair_hash_count": len(evaluation_pair_hashes),
    }


def split_manifest(
    split: dict[str, Any],
    *,
    training_path: Path,
    evaluation_path: Path,
) -> dict[str, Any]:
    """Create an audit manifest without copying any grids or query outputs."""

    filtered = split["filtered_pairs"]
    train_hashes = {
        pair_digest(pair)
        for task_id in split["train_task_ids"]
        for pair in filtered[task_id]
    }
    validation_hashes = {
        pair_digest(pair)
        for task_id in split["validation_task_ids"]
        for pair in filtered[task_id]
    }
    return {
        "schema": "nvarc-uno-salted128tasktrain-16taskvalidation-v1",
        "split_salt": split["salt"],
        "source": {
            "training_challenges": str(training_path.resolve()),
            "training_sha256": sha256_file(training_path),
            "evaluation_challenges": str(evaluation_path.resolve()),
            "evaluation_sha256": sha256_file(evaluation_path),
        },
        "train_task_ids": split["train_task_ids"],
        "validation_task_ids": split["validation_task_ids"],
        "task_disjoint": not bool(
            set(split["train_task_ids"]) & set(split["validation_task_ids"])
        ),
        "content_disjoint": not bool(train_hashes & validation_hashes),
        "validation_pair_overlap_skipped_task_ids": split[
            "validation_pair_overlap_skipped_task_ids"
        ],
        "eligible_task_count": split["eligible_task_count"],
        "excluded_evaluation_task_count": split["excluded_evaluation_task_count"],
        "excluded_exact_pair_count": split["excluded_exact_pair_count"],
        "excluded_exact_pair_task_counts": split["excluded_exact_pair_task_counts"],
        "excluded_short_output_task_ids": split["excluded_short_output_task_ids"],
        "evaluation_train_pair_hash_count": split["evaluation_train_pair_hash_count"],
        "train_pair_counts": {
            task_id: len(filtered[task_id]) for task_id in split["train_task_ids"]
        },
        "validation_pair_counts": {
            task_id: len(filtered[task_id]) for task_id in split["validation_task_ids"]
        },
        "data_contract": {
            "source_sections": ["train"],
            "query_outputs_used": False,
            "evaluation_query_outputs_read": False,
            "evaluation_training_pairs_used_only_for_exclusion": True,
            "exact_train_pair_overlap_removed": True,
        },
    }


def grid_to_text(grid: Any) -> str:
    if not isinstance(grid, list) or not grid or not all(isinstance(row, list) for row in grid):
        raise ValueError("ARC grid must be a non-empty list of rows")
    width = len(grid[0])
    if width < 1:
        raise ValueError("ARC grid rows must be non-empty")
    rows: list[str] = []
    for row in grid:
        if len(row) != width or any(not isinstance(value, int) or not 0 <= value <= 9 for value in row):
            raise ValueError("ARC grid must be rectangular with colors 0..9")
        rows.append("".join(str(value) for value in row))
    return "\n".join(rows)


def pair_to_chat_text(pair: dict[str, Any]) -> str:
    return (
        "<|im_start|>user\n"
        + grid_to_text(pair["input"])
        + "<|im_end|>\n<|im_start|>assistant\n"
        + grid_to_text(pair["output"])
        + "<|im_end|>\n"
    )


def load_tokenizer(model_path: Path) -> PreTrainedTokenizerFast:
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(model_path / "tokenizer.json"),
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
        model_max_length=262_144,
    )
    if len(tokenizer) != 16:
        raise RuntimeError(f"expected NVARC tokenizer size 16, got {len(tokenizer)}")
    return tokenizer


def derive_example_seed(task_id: str, pair_index: int, seed: int = SEED) -> int:
    digest = hashlib.sha256(f"{seed}:{task_id}:{pair_index}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _find_subsequence(sequence: list[int], needle: list[int], *, start: int = 0) -> int:
    if not needle:
        raise ValueError("tokenized marker is empty")
    limit = len(sequence) - len(needle) + 1
    for index in range(int(start), limit):
        if sequence[index : index + len(needle)] == needle:
            return index
    return -1


def select_assistant_proposal_window(
    pair: dict[str, Any],
    tokenizer: PreTrainedTokenizerFast,
    *,
    task_id: str,
    pair_index: int,
    seed: int = SEED,
    max_prefix_tokens: int = MAX_PREFIX_TOKENS,
    block_size: int = BLOCK_SIZE,
) -> dict[str, Any]:
    """Select one block whose targets are strictly inside assistant output.

    The input window is the final ``max_prefix_tokens`` ending at the selected
    block.  This may crop the beginning of a long user prompt, but it never
    turns user/grid-input tokens into denoising targets.  The original offsets
    are retained in the example metadata for auditability.
    """

    raw_ids = tokenizer.encode(pair_to_chat_text(pair), add_special_tokens=False)
    if not raw_ids:
        raise ValueError("tokenized ARC pair is empty")
    if any(int(token_id) < 0 or int(token_id) >= 16 for token_id in raw_ids):
        raise ValueError(f"tokenizer emitted an ID outside compact vocab: {raw_ids}")
    if int(max_prefix_tokens) <= int(block_size):
        raise ValueError("max_prefix_tokens must exceed block_size")

    assistant_marker = tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=False
    )
    end_marker = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    assistant_marker_start = _find_subsequence(raw_ids, assistant_marker)
    if assistant_marker_start < 0:
        raise ValueError("assistant message marker not found in tokenized pair")
    output_start = assistant_marker_start + len(assistant_marker)
    output_end = _find_subsequence(raw_ids, end_marker, start=output_start)
    if output_end < 0:
        raise ValueError("assistant output end marker not found")
    output_token_count = output_end - output_start
    if output_token_count < int(block_size):
        raise ValueError("assistant output is too short for a denoising block")

    possible_starts = list(
        range(output_start, output_end - int(block_size) + 1)
    )
    chooser = random.Random(derive_example_seed(str(task_id), int(pair_index), seed))
    target_start = possible_starts[chooser.randrange(len(possible_starts))]
    target_end = target_start + int(block_size)
    context_original = target_start - 1
    window_start = max(0, target_end - int(max_prefix_tokens))
    clean_ids = torch.tensor(raw_ids[window_start:target_end], dtype=torch.long)
    context_length = context_original - window_start
    if context_length < 0 or clean_ids.numel() != target_end - window_start:
        raise AssertionError("proposal window/context offsets are inconsistent")
    if clean_ids.numel() <= int(block_size):
        raise ValueError("cropped token prefix is too short for a denoising block")
    return {
        "clean_ids": clean_ids,
        "context_length": context_length,
        "truncated": window_start > 0,
        "window_start_original": window_start,
        "window_end_original_exclusive": target_end,
        "assistant_output_start_original": output_start,
        "assistant_output_end_original_exclusive": output_end,
        "target_start_original": target_start,
        "target_end_original_exclusive": target_end,
        "target_role": "assistant_output_grid",
        "target_token_count": int(block_size),
    }


def make_proposal_example(
    *,
    task_id: str,
    pair_index: int,
    pair: dict[str, Any],
    tokenizer: PreTrainedTokenizerFast,
    seed: int = SEED,
    max_prefix_tokens: int = MAX_PREFIX_TOKENS,
    block_size: int = BLOCK_SIZE,
) -> dict[str, Any]:
    selection = select_assistant_proposal_window(
        pair,
        tokenizer,
        task_id=task_id,
        pair_index=pair_index,
        seed=seed,
        max_prefix_tokens=max_prefix_tokens,
        block_size=block_size,
    )
    clean_ids = selection.pop("clean_ids")
    context_length = int(selection.pop("context_length"))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(derive_example_seed(task_id, pair_index, seed))
    noise = torch.randint(
        NOISE_LOW,
        NOISE_HIGH_EXCLUSIVE,
        (int(block_size) - 1,),
        generator=generator,
        dtype=torch.long,
    )
    draft_ids = torch.cat((clean_ids[context_length : context_length + 1], noise))
    if draft_ids.numel() != int(block_size):
        raise AssertionError("proposal draft length differs from block size")
    return {
        "task_id": str(task_id),
        "pair_index": int(pair_index),
        "clean_ids": clean_ids,
        "draft_ids": draft_ids,
        "context_length": context_length,
        "noise_ids": noise,
        **selection,
    }


def build_examples(
    split: dict[str, Any],
    tokenizer: PreTrainedTokenizerFast,
    *,
    task_ids: list[str],
    seed: int = SEED,
    max_prefix_tokens: int = MAX_PREFIX_TOKENS,
    block_size: int = BLOCK_SIZE,
    first_pair_only: bool = False,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for task_id in task_ids:
        pairs = split["filtered_pairs"][task_id]
        for pair_index, pair in enumerate(pairs):
            try:
                example = make_proposal_example(
                    task_id=task_id,
                    pair_index=pair_index,
                    pair=pair,
                    tokenizer=tokenizer,
                    seed=seed,
                    max_prefix_tokens=max_prefix_tokens,
                    block_size=block_size,
                )
                examples.append(example)
                if first_pair_only:
                    break
            except ValueError as exc:
                if "too short" not in str(exc) and "cannot provide" not in str(exc):
                    raise
    if not examples:
        raise ValueError("no valid tokenized examples remain after prefix/block filtering")
    return examples


def _layout_for_example(example: dict[str, Any], device: torch.device) -> ProposalLayout:
    return build_proposal_layout(
        example["clean_ids"].to(device=device).unsqueeze(0),
        example["draft_ids"].to(device=device).unsqueeze(0),
        context_length=int(example["context_length"]),
    )


def _kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    teacher_probs = F.softmax(teacher_logits.detach().float(), dim=-1)
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")


def _forward_metrics(
    model: AutoModelForCausalLM,
    wrappers: list[torch.nn.Module],
    example: dict[str, Any],
    device: torch.device,
    *,
    with_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ProposalLayout]:
    layout = _layout_for_example(example, device)
    if with_grad:
        logits = forward_layout(model, layout, lora=wrappers)
    else:
        with torch.no_grad():
            logits = forward_layout(model, layout, lora=wrappers)
    clean_logits = logits[:, layout.clean_slice]
    draft_logits = logits[:, layout.draft_slice]
    teacher = clean_logits[:, int(example["context_length"]) : int(example["context_length"]) + layout.draft_length]
    # The first proposal row is the causal seed and is explicitly base-only
    # in the runtime.  Exclude it from the optimization/primary metrics so a
    # guaranteed base-model match cannot dilute the useful noisy-row signal.
    noisy_logits = draft_logits[:, 1:]
    noisy_teacher = teacher[:, 1:]
    loss = _kl_loss(noisy_logits, noisy_teacher)
    agreement = (
        noisy_logits.argmax(dim=-1) == noisy_teacher.detach().argmax(dim=-1)
    ).float().mean()
    return loss, agreement, teacher.detach(), layout


def evaluate_fixed_blocks(
    model: AutoModelForCausalLM,
    wrappers: list[torch.nn.Module],
    examples: list[dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, float], list[torch.Tensor]]:
    model.eval()
    losses: list[float] = []
    agreements: list[float] = []
    teachers: list[torch.Tensor] = []
    with torch.inference_mode():
        for example in examples:
            loss, agreement, teacher, _ = _forward_metrics(
                model, wrappers, example, device, with_grad=False
            )
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("validation KL became non-finite")
            losses.append(float(loss.float().cpu()))
            agreements.append(float(agreement.float().cpu()))
            teachers.append(teacher.float().cpu())
    return {
        "mean_kl": sum(losses) / len(losses),
        "next_token_agreement": sum(agreements) / len(agreements),
        "example_count": float(len(examples)),
    }, teachers


def assert_teacher_invariance(before: list[torch.Tensor], after: list[torch.Tensor]) -> float:
    if len(before) != len(after):
        raise AssertionError("pre/post validation example count changed")
    maximum = 0.0
    for left, right in zip(before, after, strict=True):
        if left.shape != right.shape:
            raise AssertionError("pre/post teacher shapes changed")
        maximum = max(maximum, float((left - right).abs().max()))
    if maximum > 1e-3:
        raise AssertionError(f"clean teacher logits changed after LoRA training: {maximum}")
    return maximum


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read existing canary receipt {path}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"canary receipt must be an object: {path}")
    return value


def _admit_output_directory(args: argparse.Namespace, prepared: dict[str, Any]) -> None:
    """Allow only an empty output or the exact current preparation receipts."""

    _require_8t_output(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    allowed = {"canary_plan.json", "split_manifest.json", "STATUS.json"}
    existing = {entry.name for entry in args.output_dir.iterdir()}
    unexpected = sorted(existing.difference(allowed))
    if unexpected:
        raise FileExistsError(
            "refusing to reuse canary output containing results or unknown files: "
            + ", ".join(unexpected)
        )
    status_path = args.output_dir / "STATUS.json"
    # A prior preparation from before STATUS receipts were added is safe to
    # refresh because it contains no run/result files.  Once STATUS exists,
    # require exact frozen receipts so a completed or different run cannot be
    # overwritten accidentally.
    legacy_preparation = not status_path.exists()
    if not legacy_preparation:
        for name, expected in (
            ("canary_plan.json", prepared["plan"]),
            ("split_manifest.json", prepared["manifest"]),
        ):
            path = args.output_dir / name
            if not path.exists():
                raise FileExistsError(f"prepared canary receipt is missing: {path}")
            if _read_json(path) != expected:
                raise FileExistsError(f"existing {name} does not match this frozen canary plan")
    if status_path.exists():
        status = _read_json(status_path)
        if status.get("status") not in {"prepared_not_launched"}:
            raise FileExistsError(
                f"refusing to reuse canary output with status={status.get('status')!r}"
            )


def _update_status(output_dir: Path, **updates: Any) -> dict[str, Any]:
    path = output_dir / "STATUS.json"
    current = _read_json(path) if path.exists() else {}
    current.update(updates)
    current["updated_unix"] = time.time()
    _write_json(path, current)
    return current


def _require_8t_output(path: Path) -> None:
    approved = Path("/media/jcole75/8T").resolve()
    resolved = path.resolve()
    if approved not in resolved.parents and resolved != approved:
        raise ValueError(f"canary output must remain on approved 8T storage: {resolved}")


def prepare_plan(args: argparse.Namespace) -> dict[str, Any]:
    training = json.loads(args.training_challenges.read_text(encoding="utf-8"))
    evaluation = json.loads(args.evaluation_challenges.read_text(encoding="utf-8"))
    split = build_frozen_split(
        training,
        evaluation,
        salt=args.split_salt,
        train_task_count=args.train_task_count,
        validation_task_count=args.validation_task_count,
    )
    manifest = split_manifest(
        split,
        training_path=args.training_challenges,
        evaluation_path=args.evaluation_challenges,
    )
    config_path = args.model / "config.json"
    tokenizer_path = args.model / "tokenizer.json"
    if not config_path.is_file() or not tokenizer_path.is_file():
        raise FileNotFoundError(f"NVARC model metadata is incomplete: {args.model}")
    checkpoint = checkpoint_provenance(args.model)
    plan = {
        "schema": "nvarc-uno-bf16-canary-plan-v1",
        "status": "prepared_not_launched",
        "model": {
            "path": str(args.model.resolve()),
            "config_sha256": sha256_file(config_path),
            "tokenizer_sha256": sha256_file(tokenizer_path),
            "files_sha256": checkpoint["files_sha256"],
            "hash_provenance": {
                key: value for key, value in checkpoint.items() if key != "files_sha256"
            },
            "vocab_size_expected": 16,
            "base_dtype": "bfloat16",
            "attn_implementation": "sdpa",
        },
        "data": manifest,
        "objective": {
            "type": "detached_clean_teacher_kl_on_proposal_rows",
            "primary_rows": "noise_only_excluding_causal_seed",
            "target_vocabulary": "all_16_ids",
            "block_size": args.block_size,
            "max_prefix_tokens": args.max_prefix_tokens,
            "noise_mode": "random_uniform",
            "noise_ids_half_open": [NOISE_LOW, NOISE_HIGH_EXCLUSIVE],
            "mask_token_id": MASK_TOKEN_ID,
            "noise_excludes_zero": True,
            "query_outputs_used": False,
        },
        "optimization": {
            "optimizer_steps": args.optimizer_steps,
            "micro_batch_size": args.micro_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lora_targets": list(LORA_TARGETS),
            "lora_parameter_dtype": "float32",
            "lora_init": "normal_A_zero_B",
            "base_parameter_dtype": "bfloat16",
        },
        "runtime": {
            "python": str(args.runtime_python),
            "accelerate_required": False,
            "cache_root": str(args.cache_root),
            "output_root": str(args.output_dir.resolve()),
            "gpu_lease": str(args.lease_file.resolve()),
            "gpu_idle_guard": True,
            "runtime_load_test": "separate_root_step_after_export",
        },
        "storage": {
            "generated_outputs_on_8t": True,
            "model_download": False,
            "save_adapter_on_8t_only": True,
        },
    }
    return {"plan": plan, "split": split, "manifest": manifest}


def run_training(args: argparse.Namespace, prepared: dict[str, Any]) -> dict[str, Any]:
    _require_8t_output(args.output_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("--run requires CUDA; preparation remains CPU-only")
    _update_status(
        args.output_dir,
        status="running",
        stage="model_load",
        pid=os.getpid(),
        started_unix=time.time(),
        completed_steps=0,
        optimizer_steps=args.optimizer_steps,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(args.cache_root))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(args.cache_root / "transformers"))
    os.environ.setdefault("TORCH_HOME", str(args.cache_root / "torch"))
    tokenizer = load_tokenizer(args.model)
    split = prepared["split"]
    train_examples = build_examples(
        split,
        tokenizer,
        task_ids=split["train_task_ids"],
        seed=args.seed,
        max_prefix_tokens=args.max_prefix_tokens,
        block_size=args.block_size,
    )
    validation_examples = build_examples(
        split,
        tokenizer,
        task_ids=split["validation_task_ids"],
        seed=args.seed,
        max_prefix_tokens=args.max_prefix_tokens,
        block_size=args.block_size,
        first_pair_only=True,
    )
    if len({item["task_id"] for item in validation_examples}) != args.validation_task_count:
        raise RuntimeError("validation examples no longer cover all frozen validation tasks")

    model = AutoModelForCausalLM.from_pretrained(
        str(args.model),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.to("cuda")
    _update_status(args.output_dir, stage="pre_validation")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    wrappers = attach_projection_lora(
        model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        targets=LORA_TARGETS,
        parameter_dtype=torch.float32,
        zero_b=True,
    )
    lora_parameters = [parameter for module in wrappers for parameter in (module.lora_A, module.lora_B)]
    optimizer = torch.optim.AdamW(lora_parameters, lr=args.learning_rate, weight_decay=0.0)
    device = torch.device("cuda")
    pre_metrics, pre_teachers = evaluate_fixed_blocks(model, wrappers, validation_examples, device)
    _update_status(
        args.output_dir,
        stage="training",
        validation_pre=pre_metrics,
        validation_task_count=len({item["task_id"] for item in validation_examples}),
        train_example_count=len(train_examples),
    )
    losses: list[float] = []
    gradient_norms: list[float] = []
    consumed_examples: list[dict[str, int | str]] = []
    started = time.perf_counter()
    model.train()
    for step in range(args.optimizer_steps):
        optimizer.zero_grad(set_to_none=True)
        micro_losses: list[float] = []
        for micro in range(args.gradient_accumulation_steps):
            example = train_examples[(step * args.gradient_accumulation_steps + micro) % len(train_examples)]
            consumed_examples.append(
                {
                    "task_id": str(example["task_id"]),
                    "pair_index": int(example["pair_index"]),
                }
            )
            loss, _agreement, _teacher, _layout = _forward_metrics(
                model, wrappers, example, device, with_grad=True
            )
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"non-finite training KL at step {step + 1}")
            (loss / args.gradient_accumulation_steps).backward()
            micro_losses.append(float(loss.detach().float().cpu()))
        gradient_norm = torch.nn.utils.clip_grad_norm_(lora_parameters, max_norm=1.0)
        if not bool(torch.isfinite(gradient_norm).item()):
            raise FloatingPointError(f"non-finite LoRA gradient norm at step {step + 1}")
        optimizer.step()
        if not all(bool(torch.isfinite(parameter).all().item()) for parameter in lora_parameters):
            raise FloatingPointError(f"non-finite LoRA parameter after step {step + 1}")
        loss_value = sum(micro_losses) / len(micro_losses)
        losses.append(loss_value)
        gradient_norms.append(float(gradient_norm.detach().float().cpu()))
        print(
            f"[uno-canary] step={step + 1}/{args.optimizer_steps} "
            f"loss={loss_value:.6f} grad_norm={gradient_norms[-1]:.6f}",
            flush=True,
        )
        _update_status(
            args.output_dir,
            stage="training",
            completed_steps=step + 1,
            last_loss=loss_value,
            last_gradient_norm=gradient_norms[-1],
            consumed_microbatches=len(consumed_examples),
            consumed_unique_train_tasks=len({item["task_id"] for item in consumed_examples}),
        )

    _update_status(args.output_dir, stage="post_validation")
    post_metrics, post_teachers = evaluate_fixed_blocks(model, wrappers, validation_examples, device)
    teacher_max_abs = assert_teacher_invariance(pre_teachers, post_teachers)
    _update_status(
        args.output_dir,
        stage="adapter_export",
        completed_steps=args.optimizer_steps,
        validation_post=post_metrics,
        teacher_clean_max_abs_pre_post=teacher_max_abs,
    )
    adapter_dir = args.output_dir / "adapter"
    adapter_info = save_runtime_lora_adapter(
        model,
        adapter_dir,
        base_model_name_or_path=str(args.model.resolve()),
        rank=args.lora_rank,
        alpha=args.lora_alpha,
    )
    adapter_validation = validate_runtime_lora_adapter(
        adapter_dir,
        expected_layer_count=int(model.config.num_hidden_layers),
        expected_targets=LORA_TARGETS,
    )
    result = {
        "schema": "nvarc-uno-bf16-canary-result-v1",
        "status": "complete_training_runtime_load_pending",
        "plan": prepared["plan"],
        "data": {
            "train_example_count": len(train_examples),
            "train_task_count_frozen": len(split["train_task_ids"]),
            "optimizer_microbatch_count": len(consumed_examples),
            "optimizer_microbatch_unique_task_count": len(
                {item["task_id"] for item in consumed_examples}
            ),
            "optimizer_microbatch_trace": consumed_examples,
            "validation_example_count": len(validation_examples),
            "validation_task_count": len({item["task_id"] for item in validation_examples}),
            "query_outputs_used": False,
        },
        "pre_validation": pre_metrics,
        "post_validation": post_metrics,
        "teacher_clean_max_abs_pre_post": teacher_max_abs,
        "losses": losses,
        "gradient_norms": gradient_norms,
        "elapsed_seconds": time.perf_counter() - started,
        "adapter": adapter_info,
        "adapter_static_validation": adapter_validation,
        "runtime_engine_load": "not_run_by_this_script",
        "arc_score_or_throughput_claim": False,
    }
    _write_json(args.output_dir / "canary_result.json", result)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-challenges", type=Path, default=DEFAULT_TRAIN_CHALLENGES)
    parser.add_argument("--evaluation-challenges", type=Path, default=DEFAULT_EVAL_CHALLENGES)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--runtime-python", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--lease-file", type=Path, default=DEFAULT_LEASE)
    parser.add_argument("--split-salt", default=SPLIT_SALT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    parser.add_argument("--max-prefix-tokens", type=int, default=MAX_PREFIX_TOKENS)
    parser.add_argument("--train-task-count", type=int, default=TRAIN_TASK_COUNT)
    parser.add_argument("--validation-task-count", type=int, default=VALIDATION_TASK_COUNT)
    parser.add_argument("--optimizer-steps", type=int, default=OPTIMIZER_STEPS)
    parser.add_argument("--micro-batch-size", type=int, default=MICRO_BATCH_SIZE)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--lora-rank", type=int, default=LORA_RANK)
    parser.add_argument("--lora-alpha", type=int, default=LORA_ALPHA)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run", action="store_true", help="required to perform GPU training")
    return parser.parse_args(argv)


def _queue_module() -> Any:
    if str(QUEUE_RUN_ROOT) not in sys.path:
        sys.path.insert(0, str(QUEUE_RUN_ROOT))
    from ar_control import run_benchmark_queue

    return run_benchmark_queue


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    q = _queue_module()
    if args.block_size != BLOCK_SIZE:
        raise ValueError("this bounded canary is fixed to block_size=4")
    if args.micro_batch_size != 1 or args.gradient_accumulation_steps != 4:
        raise ValueError("this bounded canary is fixed to batch1 accumulation4")
    # Verify the destination mount before reading the model or creating any
    # receipts.  The checkpoint and every generated artifact belong on 8T.
    q._require_8t_mounted()
    prepared = prepare_plan(args)
    _admit_output_directory(args, prepared)
    _write_json(args.output_dir / "split_manifest.json", prepared["manifest"])
    _write_json(args.output_dir / "canary_plan.json", prepared["plan"])
    _write_json(
        args.output_dir / "STATUS.json",
        {
            "schema": "nvarc-uno-bf16-canary-status-v1",
            "status": "prepared_not_launched",
            "pid": os.getpid(),
            "prepared_unix": time.time(),
            "optimizer_steps": args.optimizer_steps,
        },
    )
    print(json.dumps(prepared["plan"], indent=2, sort_keys=True), flush=True)
    if not args.run:
        print("[uno-canary] prepared only; no GPU/model load started (pass --run to execute)", flush=True)
        return
    if args.prepare_only:
        raise ValueError("--prepare-only and --run are mutually exclusive")
    if Path(sys.executable).resolve() != args.runtime_python.resolve():
        raise RuntimeError(
            "--run must use the pinned runtime interpreter: "
            f"expected {args.runtime_python.resolve()}, got {Path(sys.executable).resolve()}"
        )
    if args.lease_file.resolve() != q.DEFAULT_GPU_LOCK_PATH.resolve():
        raise ValueError(
            "--lease-file must be the shared ext4 GPU lease: "
            f"{q.DEFAULT_GPU_LOCK_PATH}"
        )
    q._require_8t_mounted()
    # Coordinate with every local 3090/GPU job through the shared ext4 lease.
    # The model/output remain on 8T; only the lock is intentionally on ext4.
    with q.owned_lock(args.lease_file, require_8t=False):
        q.wait_for_empty_gpu(wait_seconds=30)
        _write_json(
            args.output_dir / "STARTED.json",
            {
                "schema": "nvarc-uno-bf16-canary-started-v1",
                "status": "started",
                "pid": os.getpid(),
                "started_unix": time.time(),
                "runtime_python": str(Path(sys.executable).resolve()),
                "gpu_lease": str(args.lease_file.resolve()),
            },
        )
        try:
            result = run_training(args, prepared)
        except Exception as exc:
            failure = {
                "schema": "nvarc-uno-bf16-canary-failure-v1",
                "status": "failed",
                "pid": os.getpid(),
                "finished_unix": time.time(),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            _write_json(args.output_dir / "FAILED.json", failure)
            _update_status(args.output_dir, **failure)
            raise
        _update_status(
            args.output_dir,
            status=result["status"],
            stage="complete_training_runtime_load_pending",
            finished_unix=time.time(),
        )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
