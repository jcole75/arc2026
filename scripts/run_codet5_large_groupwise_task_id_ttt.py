#!/usr/bin/env python3
"""Label-safe input-board-only groupwise LoRA/task-ID TTT for CodeT5-large."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

import numpy as np
from peft import LoraConfig, TaskType, get_peft_model
import torch

from model_artifact_manifest import verify_manifest
from nvarc_qwen_task_aug_embedding_ttt import (
    inverse_grid,
    make_views,
    transform_grid,
)
from run_codet5_large_holdout_ttt import (
    atomic_json,
    challenges_only,
    load_codet5_untied,
    sha256,
)
from seq2seq_groupwise_task_id import (
    GroupwiseTaskResidual,
    add_first_attended_residual,
)


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.grid_utils import (  # noqa: E402
    grid_to_string,
    is_grid,
    makeprompt,
    output_prefix,
    output_to_grid,
)


SCHEMA = "arc2026.codet5-groupwise-input-only-task-id.v1"
LORA_TARGETS = ("q", "k", "v", "o", "wi_0", "wi_1", "wo")


def source_files() -> dict[str, Path]:
    return {
        "scripts/run_codet5_large_groupwise_task_id_ttt.py": Path(__file__).resolve(),
        "scripts/audit_codet5_groupwise_prediction_only.py": ROOT
        / "scripts/audit_codet5_groupwise_prediction_only.py",
        "scripts/model_artifact_manifest.py": ROOT / "scripts/model_artifact_manifest.py",
        "scripts/seq2seq_groupwise_task_id.py": ROOT / "scripts/seq2seq_groupwise_task_id.py",
        "scripts/run_codet5_large_holdout_ttt.py": ROOT
        / "scripts/run_codet5_large_holdout_ttt.py",
        "scripts/nvarc_qwen_task_aug_embedding_ttt.py": ROOT
        / "scripts/nvarc_qwen_task_aug_embedding_ttt.py",
        "src/modules/grid_utils.py": ROOT / "src/modules/grid_utils.py",
        "src/modules/augmentation_framework.py": ROOT
        / "src/modules/augmentation_framework.py",
    }


def snapshot_sources(run_dir: Path, sources: dict[str, Path]) -> dict[str, Any]:
    snapshot_root = run_dir / "source_snapshot"
    if snapshot_root.exists():
        raise ValueError("source_snapshot already exists; use a fresh run directory")
    receipt: dict[str, Any] = {}
    for relative, source in sources.items():
        if not source.is_file():
            raise ValueError(f"required source file is missing: {source}")
        destination = snapshot_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        source_hash = sha256(source)
        snapshot_hash = sha256(destination)
        if source_hash != snapshot_hash:
            raise ValueError(f"source snapshot hash mismatch: {relative}")
        receipt[relative] = {
            "source": str(source),
            "snapshot": str(destination.relative_to(run_dir)),
            "bytes": destination.stat().st_size,
            "sha256": snapshot_hash,
        }
    return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--task-ids", required=True, help="Comma-separated fixed order")
    parser.add_argument("--task-group-size", type=int, default=10)
    parser.add_argument("--views", type=int, default=128)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--mode", choices=("shared", "factorized", "flat"), default="shared")
    parser.add_argument("--disable-id", action="store_true")
    parser.add_argument("--id-learning-rate", type=float, default=0.03)
    parser.add_argument("--id-steps", type=int, default=8)
    parser.add_argument("--lora-learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--decode-batch-size", type=int, default=64)
    parser.add_argument("--max-input-length", type=int, default=2100)
    parser.add_argument("--max-target-length", type=int, default=550)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=8)
    return parser


def reset_rng(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def derive_group_seed(seed: int, task_ids: list[str]) -> int:
    value = f"{seed}|{'|'.join(task_ids)}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def consecutive_groups(values: list[str], size: int) -> list[list[str]]:
    if size < 1:
        raise ValueError("group size must be positive")
    return [values[start : start + size] for start in range(0, len(values), size)]


def input_only_prompt(grid: list[list[int]]) -> str:
    """Use the checkpoint's legacy format with no support demonstration text."""

    return makeprompt(
        {"train": [], "test": [{"input": grid}]}, style="legacy"
    ).rstrip() + " "


def target_text(grid: list[list[int]]) -> str:
    return " " + output_prefix(grid) + grid_to_string(grid) + "."


def tokenize_batch(
    tokenizer: Any,
    prompts: list[str],
    targets: list[str] | None,
    *,
    max_input_length: int,
    max_target_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoded = tokenizer(prompts, padding=True, return_tensors="pt", truncation=False)
    encoded.pop("token_type_ids", None)
    if int(encoded["input_ids"].shape[1]) > max_input_length:
        raise ValueError("input exceeds the preregistered maximum length")
    batch = {key: value.to(device) for key, value in encoded.items()}
    if targets is not None:
        labels = tokenizer(
            text_target=targets, padding=True, return_tensors="pt", truncation=False
        )["input_ids"]
        if int(labels.shape[1]) > max_target_length:
            raise ValueError("target exceeds the preregistered maximum length")
        labels[labels == int(tokenizer.pad_token_id)] = -100
        batch["labels"] = labels.to(device)
    return batch


def model_inputs(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    residuals: GroupwiseTaskResidual | None,
    composite_ids: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Use the same ``inputs_embeds`` path for no-ID and ID arms."""

    embeddings = model.get_input_embeddings()(batch["input_ids"])
    if residuals is not None:
        embeddings = add_first_attended_residual(
            embeddings, batch["attention_mask"], residuals(composite_ids)
        )
    result = {
        "inputs_embeds": embeddings,
        "attention_mask": batch["attention_mask"],
    }
    if "labels" in batch:
        result["labels"] = batch["labels"]
    return result


def rank_grids(grids: list[list[list[int]]]) -> tuple[list[list[int]], list[list[int]]]:
    counts: Counter[tuple[tuple[int, ...], ...]] = Counter(
        tuple(tuple(int(cell) for cell in row) for row in grid) for grid in grids
    )
    ranked = [[list(row) for row in key] for key, _ in counts.most_common()]
    first = ranked[0] if ranked else [[0]]
    return first, ranked[1] if len(ranked) > 1 else first


def copy_state(parameters: list[tuple[str, torch.nn.Parameter]], state: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, parameter in parameters:
            parameter.copy_(state[name].to(parameter.device))


def main() -> int:  # noqa: PLR0912, PLR0915
    args = build_parser().parse_args()
    removed_solution_environment = {
        name: os.environ.pop(name)
        for name in ("SOLUTIONS", "ARC_SOLUTIONS", "ARC_SOLUTION_PATH")
        if name in os.environ
    }
    if min(
        args.task_group_size,
        args.views,
        args.steps,
        args.lora_r,
        args.decode_batch_size,
        args.max_input_length,
        args.max_target_length,
    ) < 1:
        raise ValueError("count arguments must be positive")
    if args.id_steps < 0 or args.id_steps > args.steps:
        raise ValueError("ID steps must be between zero and total steps")
    reset_rng(args.seed)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "COMPLETE").unlink(missing_ok=True)
    (run_dir / "FAILED").unlink(missing_ok=True)
    source_receipt = snapshot_sources(run_dir, source_files())
    challenge_path = args.challenges.resolve()
    model_path = args.model.resolve()
    manifest_path = args.model_manifest.resolve()
    model_manifest = json.loads(manifest_path.read_text())
    verified_model_manifest = verify_manifest(
        model_manifest,
        model_path,
        required_files=(
            "config.json",
            "pytorch_model.bin",
            "tokenizer.json",
            "tokenizer_config.json",
        ),
    )
    challenges_raw = json.loads(challenge_path.read_text())
    task_ids = [value for value in args.task_ids.split(",") if value]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("task IDs must be unique")
    missing = sorted(set(task_ids) - set(challenges_raw))
    if missing:
        raise KeyError(f"unknown task IDs: {missing}")
    tasks = {task_id: challenges_only(challenges_raw[task_id], task_id) for task_id in task_ids}
    support_counts = {task_id: len(task["train"]) for task_id, task in tasks.items()}
    if len(set(support_counts.values())) != 1:
        raise ValueError("matched groupwise run requires equal support counts")
    groups = consecutive_groups(task_ids, args.task_group_size)
    views = make_views(args.views, args.seed)
    config = {
        "schema": SCHEMA,
        "model": str(model_path),
        "model_manifest": str(manifest_path),
        "model_manifest_sha256": sha256(manifest_path),
        "verified_model_files": verified_model_manifest["files"],
        "source_receipt": source_receipt,
        "challenges": str(challenge_path),
        "challenge_sha256": sha256(challenge_path),
        "task_ids": task_ids,
        "groups": groups,
        "task_group_size": args.task_group_size,
        "support_counts": support_counts,
        "views": views,
        "steps_per_group": args.steps,
        "mode": "none" if args.disable_id else args.mode,
        "id_learning_rate": None if args.disable_id else args.id_learning_rate,
        "id_steps": 0 if args.disable_id else args.id_steps,
        "lora_learning_rate": args.lora_learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_targets": LORA_TARGETS,
        "decode_batch_size": args.decode_batch_size,
        "prompt_contract": "legacy CodeT5 serialization; current input board only",
        "conditioning_contract": "fresh zero task/view residual on first attended encoder token",
        "label_safety": {
            "solutions_argument_supported": False,
            "solution_environment_names_removed": sorted(removed_solution_environment),
            "test_outputs_rejected": True,
            "predictions_scored_externally_after_completion": True,
        },
        "seed": args.seed,
    }
    atomic_json(run_dir / "config.json", config)
    started = time.perf_counter()
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer, base = load_codet5_untied(model_path, device)
        base.config.use_cache = False
        model = get_peft_model(
            base,
            LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                target_modules=LORA_TARGETS,
            ),
        )
        lora_parameters = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        initial_lora = {
            name: parameter.detach().cpu().clone() for name, parameter in lora_parameters
        }
        submission: dict[str, list[dict[str, Any]]] = {}
        reports: list[dict[str, Any]] = []
        for group_index, group in enumerate(groups):
            reset_rng(derive_group_seed(args.seed, group))
            copy_state(lora_parameters, initial_lora)
            residuals = None
            if not args.disable_id:
                residuals = GroupwiseTaskResidual(
                    tasks=len(group),
                    views=args.views,
                    hidden_size=int(base.config.d_model),
                    mode=args.mode,
                ).to(device=device)
            optimizer_groups: list[dict[str, Any]] = [
                {
                    "params": [parameter for _, parameter in lora_parameters],
                    "lr": args.lora_learning_rate,
                    "weight_decay": 0.0,
                }
            ]
            if residuals is not None:
                optimizer_groups.insert(
                    0,
                    {
                        "params": [p for p in residuals.parameters() if p.requires_grad],
                        "lr": args.id_learning_rate,
                        "weight_decay": 0.0,
                    },
                )
            optimizer = torch.optim.AdamW(optimizer_groups)
            losses: list[float] = []
            usage: dict[str, dict[str, dict[str, int]]] = defaultdict(
                lambda: defaultdict(lambda: defaultdict(int))
            )
            torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
            ttt_started = time.perf_counter()
            model.train()
            for update in range(args.steps):
                view = views[update % len(views)]
                prompts, targets, composite = [], [], []
                for task_index, task_id in enumerate(group):
                    for pair_index, pair in enumerate(tasks[task_id]["train"]):
                        prompts.append(input_only_prompt(transform_grid(pair["input"], view)))
                        targets.append(target_text(transform_grid(pair["output"], view)))
                        composite.append(task_index * args.views + int(view["id"]))
                        usage[task_id][str(view["id"])][str(pair_index)] += 1
                batch = tokenize_batch(
                    tokenizer,
                    prompts,
                    targets,
                    max_input_length=args.max_input_length,
                    max_target_length=args.max_target_length,
                    device=device,
                )
                optimizer.zero_grad(set_to_none=True)
                loss = model(
                    **model_inputs(
                        model,
                        batch,
                        residuals,
                        torch.tensor(composite, dtype=torch.long, device=device),
                    )
                ).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"nonfinite loss at group {group_index} update {update + 1}")
                loss.backward()
                id_active = residuals is not None and update < args.id_steps
                if residuals is not None and not id_active:
                    for parameter in residuals.parameters():
                        parameter.grad = None
                torch.nn.utils.clip_grad_norm_(
                    [parameter for _, parameter in lora_parameters]
                    + ([p for p in residuals.parameters() if p.requires_grad] if id_active else []),
                    1.0,
                )
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if update == 0 or (update + 1) % args.log_every == 0 or update + 1 == args.steps:
                    print(
                        f"[TTT] group={group_index} update={update + 1}/{args.steps} "
                        f"batch={len(prompts)} loss={losses[-1]:.6f}",
                        flush=True,
                    )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ttt_seconds = time.perf_counter() - ttt_started
            ttt_peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
            model.eval()
            base.config.use_cache = True
            jobs: list[tuple[int, str, int, dict[str, Any], list[list[int]]]] = []
            candidates: dict[str, list[list[list[list[int]]]]] = {}
            token_digests: dict[str, hashlib._Hash] = {}  # type: ignore[attr-defined]
            for task_index, task_id in enumerate(group):
                candidates[task_id] = [[] for _ in tasks[task_id]["test"]]
                token_digests[task_id] = hashlib.sha256()
                for view in views:
                    for query_index, query in enumerate(tasks[task_id]["test"]):
                        grid = transform_grid(query["input"], view)
                        jobs.append((task_index, task_id, query_index, view, grid))
            torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
            decode_started = time.perf_counter()
            with torch.no_grad():
                for start in range(0, len(jobs), args.decode_batch_size):
                    chunk = jobs[start : start + args.decode_batch_size]
                    batch = tokenize_batch(
                        tokenizer,
                        [input_only_prompt(job[4]) for job in chunk],
                        None,
                        max_input_length=args.max_input_length,
                        max_target_length=args.max_target_length,
                        device=device,
                    )
                    composite_ids = torch.tensor(
                        [job[0] * args.views + int(job[3]["id"]) for job in chunk],
                        dtype=torch.long,
                        device=device,
                    )
                    generated = model.generate(
                        **model_inputs(model, batch, residuals, composite_ids),
                        max_new_tokens=args.max_target_length,
                        num_beams=1,
                        do_sample=False,
                    )
                    for row, (_task_index, task_id, query_index, view, _grid) in enumerate(chunk):
                        raw_tokens = generated[row].detach().cpu().tolist()
                        token_digests[task_id].update(
                            json.dumps(
                                [int(view["id"]), query_index, raw_tokens],
                                separators=(",", ":"),
                            ).encode()
                        )
                        parsed = output_to_grid(tokenizer.decode(generated[row], skip_special_tokens=True))
                        if is_grid(parsed):
                            candidates[task_id][query_index].append(inverse_grid(parsed, view))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            decode_seconds = time.perf_counter() - decode_started
            decode_peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
            for task_id in group:
                submission[task_id] = []
                for query_candidates in candidates[task_id]:
                    first, second = rank_grids(query_candidates)
                    submission[task_id].append({"attempt_1": first, "attempt_2": second})
            atomic_json(run_dir / "submission.json", submission)
            reports.append(
                {
                    "group_index": group_index,
                    "task_ids": group,
                    "optimizer_steps": args.steps,
                    "physical_batch_size": len(group) * next(iter(support_counts.values())),
                    "training_examples": args.steps
                    * len(group)
                    * next(iter(support_counts.values())),
                    "training_examples_per_task": args.steps
                    * next(iter(support_counts.values())),
                    "losses": losses,
                    "task_view_pair_example_counts": {
                        task_id: {
                            view: dict(by_pair) for view, by_pair in by_view.items()
                        }
                        for task_id, by_view in usage.items()
                    },
                    "ttt_seconds": ttt_seconds,
                    "decode_seconds": decode_seconds,
                    "ttt_peak_allocated_bytes": ttt_peak,
                    "decode_peak_allocated_bytes": decode_peak,
                    "requested_decode_attempts": len(jobs),
                    "valid_decode_attempts": sum(
                        len(values) for task in candidates.values() for values in task
                    ),
                    "tasks": [
                        {
                            "task_id": task_id,
                            "query_count": len(tasks[task_id]["test"]),
                            "requested_views": len(tasks[task_id]["test"]) * args.views,
                            "valid_views": sum(len(values) for values in candidates[task_id]),
                            "decode_tokens_sha256": token_digests[task_id].hexdigest(),
                        }
                        for task_id in group
                    ],
                }
            )
            base.config.use_cache = False
        result = {
            "schema": SCHEMA,
            "status": "complete",
            "task_ids": task_ids,
            "challenge_sha256": sha256(challenge_path),
            "config_sha256": sha256(run_dir / "config.json"),
            "model_manifest_sha256": sha256(manifest_path),
            "submission_sha256": sha256(run_dir / "submission.json"),
            "score": None,
            "score_receipt": None,
            "label_safety": config["label_safety"],
            "task_count": len(task_ids),
            "query_count": sum(len(task["test"]) for task in tasks.values()),
            "decode_view_count": args.views,
            "group_reports": reports,
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_json(run_dir / "result.json", result)
        (run_dir / "COMPLETE").write_text("complete\n")
        return 0
    except Exception as error:
        atomic_json(run_dir / "failure.json", {"type": type(error).__name__, "message": str(error)})
        (run_dir / "FAILED").write_text("failed\n")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
