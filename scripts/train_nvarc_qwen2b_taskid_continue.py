#!/usr/bin/env python3
"""Continue NVARC Qwen training on input-only examples with optional family/view IDs.

Each alternating user/assistant pair becomes an independent supervised example.
The visible prompt contains only that pair's input board.  In factorized mode a
sparse family embedding plus a sparse task-augmentation-instance residual is
projected into the model width and added to the first attended prompt positions.
Both ID tables start at exact zero, preserving step-zero model behavior.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

import pyarrow.parquet as pq
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


MASK64 = (1 << 64) - 1
PUZZLE_NAME_RE = re.compile(r"^(?P<family>.+)-(?P<view>\d+)$")
CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-step-(?P<step>\d{8})$")
SINGLE_VARIANT_SOURCES = {
    "arc2_training",
    "concept",
    "mini",
    "nvarc_full",
    "nvarc_training",
    "rearc_train",
}
MULTIPLIED_VARIANT_SOURCES = {"arc_one_point_five", "re_arc_eval"}
UNVARIED_SOURCES = {"code_offspring", "symbolic_offspring"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-glob", required=True)
    parser.add_argument("--data-index", type=Path)
    parser.add_argument("--dataset-cache", type=Path)
    parser.add_argument(
        "--max-data-files",
        type=int,
        default=0,
        help="Use only the first N sorted shards; zero uses every matching shard.",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("none", "factorized"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument(
        "--pairs-per-instance",
        type=int,
        default=1,
        help=(
            "Number of examples drawn together from one task/augmentation row. "
            "Use four to make different support pairs share the same augmentation ID."
        ),
    )
    parser.add_argument(
        "--fixed-row-indices",
        help=(
            "Optional comma-separated dataset row indices cycled deterministically. "
            "Reserved for length-stressed capacity probes; ordinary training samples by seed."
        ),
    )
    parser.add_argument("--model-learning-rate", type=float, required=True)
    parser.add_argument("--task-learning-rate", type=float, default=1e-4)
    parser.add_argument("--view-learning-rate", type=float, default=1e-4)
    parser.add_argument("--virtual-tokens", type=int, default=1)
    parser.add_argument(
        "--id-dim",
        type=int,
        default=64,
        help="Low-rank width for sparse family and task-augmentation instance IDs.",
    )
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument(
        "--no-save-final-model",
        action="store_true",
        help="For short capacity probes, write metrics but skip large final artifacts.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_manifest(root: Path) -> list[dict[str, Any]]:
    return [
        {
            "path": str(path.relative_to(root)),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "SHA256_MANIFEST.json"
    ]


def verify_tree_manifest(root: Path) -> None:
    manifest_path = root / "SHA256_MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"checkpoint manifest is missing: {manifest_path}")
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in records:
        path = root / record["path"]
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint file is missing: {path}")
        if path.stat().st_size != int(record["bytes"]):
            raise ValueError(f"checkpoint size mismatch: {path}")
        if sha256(path) != record["sha256"]:
            raise ValueError(f"checkpoint hash mismatch: {path}")


def parse_puzzle_name(name: str) -> tuple[str, int]:
    source = name.split("-", 1)[0]
    if source in UNVARIED_SOURCES:
        return name, 0
    match = PUZZLE_NAME_RE.fullmatch(name)
    if match is None:
        raise ValueError(f"puzzle_name lacks numeric augmentation suffix: {name!r}")
    if source not in SINGLE_VARIANT_SOURCES | MULTIPLIED_VARIANT_SOURCES:
        raise ValueError(f"puzzle_name has unknown rebuilt-v2 source: {name!r}")
    return match.group("family"), int(match.group("view"))


def splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def sample_coordinates(seed: int, ordinal: int, row_count: int) -> tuple[int, int]:
    """Stateless deterministic row and pair selectors for exact resume."""
    if row_count < 1 or ordinal < 0:
        raise ValueError("row_count must be positive and ordinal nonnegative")
    mixed = splitmix64((seed & MASK64) ^ ordinal)
    return mixed % row_count, splitmix64(mixed) >> 32


def sample_batch_coordinates(
    seed: int,
    step: int,
    batch_size: int,
    row_count: int,
    pairs_per_instance: int,
) -> tuple[list[int], list[int]]:
    """Build an exact-resume batch with grouped pairs sharing each selected row ID."""
    if min(batch_size, row_count, pairs_per_instance) < 1:
        raise ValueError("batch size, row count, and pairs per instance must be positive")
    if batch_size % pairs_per_instance:
        raise ValueError("batch size must be divisible by pairs per instance")
    groups = batch_size // pairs_per_instance
    row_indices: list[int] = []
    pair_selectors: list[int] = []
    for group_offset in range(groups):
        group_ordinal = step * groups + group_offset
        row_index, pair_selector = sample_coordinates(seed, group_ordinal, row_count)
        row_indices.extend([row_index] * pairs_per_instance)
        pair_selectors.extend(pair_selector + offset for offset in range(pairs_per_instance))
    return row_indices, pair_selectors


def fixed_batch_coordinates(
    step: int,
    batch_size: int,
    pairs_per_instance: int,
    fixed_rows: list[int],
) -> tuple[list[int], list[int]]:
    if not fixed_rows or min(fixed_rows) < 0:
        raise ValueError("fixed row indices must be a nonempty nonnegative list")
    if batch_size % pairs_per_instance:
        raise ValueError("batch size must be divisible by pairs per instance")
    groups = batch_size // pairs_per_instance
    row_indices: list[int] = []
    pair_selectors: list[int] = []
    for group_offset in range(groups):
        row_index = fixed_rows[(step * groups + group_offset) % len(fixed_rows)]
        row_indices.extend([row_index] * pairs_per_instance)
        pair_selectors.extend(range(pairs_per_instance))
    return row_indices, pair_selectors


def prompt_text(board: str) -> str:
    return f"<|im_start|>user\n{board}<|im_end|><|im_start|>assistant\n"


def reply_text(board: str) -> str:
    return f"{board}<|im_end|>"


def alternating_pairs(messages: list[dict[str, str]]) -> list[tuple[str, str]]:
    if len(messages) < 2 or len(messages) % 2:
        raise ValueError("messages must contain complete user/assistant pairs")
    result = []
    for start in range(0, len(messages), 2):
        user, assistant = messages[start : start + 2]
        if user.get("role") != "user" or assistant.get("role") != "assistant":
            raise ValueError("messages are not alternating user/assistant pairs")
        result.append((str(user["content"]), str(assistant["content"])))
    return result


def scan_data(files: list[Path]) -> dict[str, Any]:
    families: set[str] = set()
    views: set[int] = set()
    row_count = 0
    rows_by_source: dict[str, int] = {}
    file_records = []
    for path in files:
        parquet = pq.ParquetFile(path)
        rows = int(parquet.metadata.num_rows)
        row_count += rows
        file_records.append(
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "rows": rows,
                "sha256": sha256(path),
            }
        )
        for batch in parquet.iter_batches(batch_size=65536, columns=["puzzle_name"]):
            for name in batch.column(0).to_pylist():
                family, view = parse_puzzle_name(name)
                families.add(family)
                views.add(view)
                source = family.split("-", 1)[0]
                rows_by_source[source] = rows_by_source.get(source, 0) + 1
    family_names = sorted(families)
    family_digest = hashlib.sha256("\n".join(family_names).encode("utf-8")).hexdigest()
    return {
        "row_count": row_count,
        "families": family_names,
        "family_sha256": family_digest,
        "view_ids": sorted(views),
        "rows_by_source": rows_by_source,
        "files": file_records,
    }


class FactorizedFamilyViewEmbedding(nn.Module):
    def __init__(
        self,
        families: int,
        augmentations: int,
        id_dim: int,
        virtual_tokens: int,
        hidden_size: int,
    ) -> None:
        super().__init__()
        self.virtual_tokens = virtual_tokens
        self.family = nn.Embedding(families, id_dim, sparse=True)
        self.augmentation = nn.Embedding(augmentations, id_dim, sparse=True)
        self.projection = nn.Linear(id_dim, virtual_tokens * hidden_size, bias=False)
        nn.init.zeros_(self.family.weight)
        nn.init.zeros_(self.augmentation.weight)
        nn.init.normal_(self.projection.weight, mean=0.0, std=id_dim**-0.5)

    def forward(self, family_ids: torch.Tensor, augmentation_ids: torch.Tensor) -> torch.Tensor:
        combined = self.family(family_ids) + self.augmentation(augmentation_ids)
        projected = self.projection(combined)
        return projected.reshape(projected.shape[0], self.virtual_tokens, -1)


def add_conditioning(
    token_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
    conditioning: torch.Tensor | None,
) -> torch.Tensor:
    if conditioning is None:
        return token_embeddings
    result = token_embeddings.clone()
    for row in range(result.shape[0]):
        visible = torch.nonzero(attention_mask[row], as_tuple=False).flatten()
        if visible.numel() < conditioning.shape[1]:
            raise ValueError("conditioning is longer than the visible prompt")
        positions = visible[: conditioning.shape[1]]
        result[row, positions, :] = result[row, positions, :] + conditioning[row].to(result.dtype)
    return result


def encode_batch(
    tokenizer: Any,
    rows: list[dict[str, Any]],
    family_to_id: dict[str, int],
    augmentation_ids: list[int],
    pair_selectors: list[int],
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoded = []
    for row, selector, augmentation_id in zip(
        rows, pair_selectors, augmentation_ids, strict=True
    ):
        family, _ = parse_puzzle_name(str(row["puzzle_name"]))
        pairs = alternating_pairs(row["messages"])
        source, target = pairs[selector % len(pairs)]
        prompt = prompt_text(source)
        input_ids = tokenizer(
            prompt + reply_text(target),
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )["input_ids"][0]
        prompt_ids = tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )["input_ids"][0]
        if input_ids.numel() <= prompt_ids.numel():
            raise ValueError("target was completely truncated; increase --max-length")
        labels = input_ids.clone()
        labels[: min(int(prompt_ids.numel()), int(labels.numel()))] = -100
        encoded.append((input_ids, labels, family_to_id[family], augmentation_id))
    max_tokens = max(int(item[0].numel()) for item in encoded)
    pad_id = int(tokenizer.pad_token_id)
    inputs, labels, masks = [], [], []
    for input_ids, target_ids, _, _ in encoded:
        padding = max_tokens - int(input_ids.numel())
        inputs.append(torch.nn.functional.pad(input_ids, (0, padding), value=pad_id))
        labels.append(torch.nn.functional.pad(target_ids, (0, padding), value=-100))
        masks.append(torch.nn.functional.pad(torch.ones_like(input_ids), (0, padding), value=0))
    return {
        "input_ids": torch.stack(inputs).to(device),
        "labels": torch.stack(labels).to(device),
        "attention_mask": torch.stack(masks).to(device),
        "family_ids": torch.tensor([item[2] for item in encoded], dtype=torch.long, device=device),
        "augmentation_ids": torch.tensor(
            [item[3] for item in encoded], dtype=torch.long, device=device
        ),
    }


def lr_multiplier(step: int, *, warmup_steps: int, total_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def cumulative_training_stats(
    prior: dict[str, Any], losses: list[float], tokens: int, elapsed: float
) -> dict[str, Any]:
    prior_count = int(prior.get("loss_count_total", 0))
    prior_sum = float(prior.get("loss_sum_total", 0.0))
    prior_tail = [float(value) for value in prior.get("last_20_losses", [])]
    count = prior_count + len(losses)
    total = prior_sum + sum(losses)
    tail = (prior_tail + losses)[-20:]
    initial = prior.get("initial_loss_total")
    if initial is None and losses:
        initial = losses[0]
    return {
        "loss_count_total": count,
        "loss_sum_total": total,
        "initial_loss_total": float(initial) if initial is not None else None,
        "mean_loss_total": total / count if count else None,
        "last_20_losses": tail,
        "last_20_mean_loss_total": sum(tail) / len(tail) if tail else None,
        "tokens_seen_total": int(prior.get("tokens_seen_total", 0)) + tokens,
        "elapsed_seconds_total": float(prior.get("elapsed_seconds_total", 0.0)) + elapsed,
    }


def clip_sparse_gradient(parameter: nn.Parameter, max_norm: float) -> None:
    gradient = parameter.grad
    if gradient is None:
        return
    gradient = gradient.coalesce()
    norm = gradient.values().norm()
    if torch.isfinite(norm) and norm > max_norm:
        gradient.values().mul_(max_norm / (norm + 1e-12))
    parameter.grad = gradient


def save_checkpoint(
    run_dir: Path,
    step: int,
    model: Any,
    tokenizer: Any,
    conditioner: FactorizedFamilyViewEmbedding | None,
    dense_optimizer: torch.optim.Optimizer,
    task_optimizer: torch.optim.Optimizer | None,
    dense_scheduler: Any,
    task_scheduler: Any | None,
    state: dict[str, Any],
) -> Path:
    temporary = run_dir / f"checkpoint-step-{step:08d}.tmp"
    target = run_dir / f"checkpoint-step-{step:08d}"
    if temporary.exists():
        shutil.rmtree(temporary)
    if target.exists():
        raise FileExistsError(target)
    temporary.mkdir(parents=True)
    model.save_pretrained(temporary / "model", safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(temporary / "model")
    if conditioner is not None:
        torch.save(conditioner.state_dict(), temporary / "conditioning.pt")
    torch.save(dense_optimizer.state_dict(), temporary / "dense_optimizer.pt")
    if task_optimizer is not None:
        torch.save(task_optimizer.state_dict(), temporary / "task_optimizer.pt")
    torch.save(
        {
            "dense_scheduler": dense_scheduler.state_dict(),
            "task_scheduler": task_scheduler.state_dict() if task_scheduler is not None else None,
        },
        temporary / "schedulers.pt",
    )
    atomic_json(temporary / "trainer_state.json", {**state, "step": step})
    atomic_json(temporary / "SHA256_MANIFEST.json", tree_manifest(temporary))
    temporary.replace(target)
    atomic_json(run_dir / "latest_checkpoint.json", {"path": str(target), "step": step})
    return target


def verified_checkpoint_step(checkpoint: Path, run_dir: Path) -> int:
    checkpoint = checkpoint.resolve()
    if checkpoint.parent != run_dir.resolve():
        raise ValueError(f"checkpoint is outside its run directory: {checkpoint}")
    match = CHECKPOINT_DIR_RE.fullmatch(checkpoint.name)
    if match is None:
        raise ValueError(f"invalid checkpoint directory name: {checkpoint.name}")
    state_path = checkpoint / "trainer_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"incomplete checkpoint: {checkpoint}")
    verify_tree_manifest(checkpoint)
    directory_step = int(match.group("step"))
    state_step = int(json.loads(state_path.read_text(encoding="utf-8"))["step"])
    if directory_step != state_step:
        raise ValueError(
            f"checkpoint directory/state step mismatch: {directory_step} != {state_step}"
        )
    return state_step


def resolve_resume(run_dir: Path, enabled: bool) -> tuple[Path | None, int]:
    marker = run_dir / "latest_checkpoint.json"
    if not enabled:
        return None, 0
    checkpoint = None
    marker_step = -1
    if marker.exists():
        record = json.loads(marker.read_text(encoding="utf-8"))
        checkpoint = Path(record["path"])
        marker_step = verified_checkpoint_step(checkpoint, run_dir)
        if int(record["step"]) != marker_step:
            raise ValueError("latest-checkpoint marker step does not match checkpoint state")

    # A power loss can occur after the atomic directory rename in
    # save_checkpoint() but before the small latest-checkpoint marker is
    # replaced. Recover that committed, hash-verified directory rather than
    # replaying its already-completed interval and colliding with it.
    newer = []
    for candidate in run_dir.glob("checkpoint-step-????????"):
        match = CHECKPOINT_DIR_RE.fullmatch(candidate.name)
        if candidate.is_dir() and match is not None:
            step = int(match.group("step"))
            if step > marker_step:
                newer.append((step, candidate))
    if newer:
        candidate_step, candidate = max(newer)
        verified_step = verified_checkpoint_step(candidate, run_dir)
        if verified_step != candidate_step:
            raise ValueError("recovered checkpoint step mismatch")
        checkpoint = candidate.resolve()
        marker_step = verified_step
        atomic_json(
            marker,
            {
                "path": str(checkpoint),
                "step": marker_step,
                "recovered_after_checkpoint_commit": True,
            },
        )
    return (checkpoint, marker_step) if checkpoint is not None else (None, 0)


def main() -> int:  # noqa: PLR0912, PLR0915
    args = parse_args()
    if min(
        args.steps,
        args.batch_size,
        args.pairs_per_instance,
        args.virtual_tokens,
        args.id_dim,
        args.max_length,
        args.log_every,
    ) < 1:
        raise ValueError("steps, batch size, virtual tokens, max length, and log interval must be positive")
    if args.checkpoint_every < 0 or args.warmup_steps < 0:
        raise ValueError("checkpoint and warmup intervals must be nonnegative")
    if args.batch_size % args.pairs_per_instance:
        raise ValueError("--batch-size must be divisible by --pairs-per-instance")
    fixed_rows = (
        [int(value) for value in args.fixed_row_indices.split(",") if value]
        if args.fixed_row_indices
        else []
    )
    torch.manual_seed(args.seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "COMPLETE").exists():
        print(f"Already complete: {run_dir}", flush=True)
        return 0
    if (run_dir / "progress.json").exists() and not args.resume:
        raise ValueError(f"partial run requires --resume or a new run directory: {run_dir}")
    (run_dir / "FAILED").unlink(missing_ok=True)

    try:
        files = sorted(Path().glob(args.data_glob)) if not Path(args.data_glob).is_absolute() else []
        if not files:
            import glob

            files = [Path(value) for value in sorted(glob.glob(args.data_glob))]
        if not files:
            raise FileNotFoundError(f"no Parquet files match {args.data_glob}")
        if args.max_data_files < 0:
            raise ValueError("--max-data-files must be nonnegative")
        if args.max_data_files:
            files = files[: args.max_data_files]
        scan_path = (args.data_index or (run_dir / "data_index.json")).resolve()
        if scan_path.exists():
            scan = json.loads(scan_path.read_text(encoding="utf-8"))
            expected_paths = [str(path.resolve()) for path in files]
            indexed_paths = [record["path"] for record in scan["files"]]
            if indexed_paths != expected_paths:
                raise ValueError("cached data index does not match selected input shards")
            for path, record in zip(files, scan["files"], strict=True):
                if "sha256" not in record:
                    raise ValueError("cached data index lacks per-shard SHA256 receipts")
                if path.stat().st_size != int(record["bytes"]):
                    raise ValueError(f"cached data shard size changed: {path}")
                if sha256(path) != record["sha256"]:
                    raise ValueError(f"cached data shard hash changed: {path}")
        else:
            scan = scan_data(files)
            atomic_json(scan_path, scan)
        family_to_id = {name: index for index, name in enumerate(scan["families"])}

        from datasets import load_dataset

        dataset_cache = (args.dataset_cache or (run_dir / "dataset_cache")).resolve()
        dataset_cache.mkdir(parents=True, exist_ok=True)
        dataset = load_dataset(
            "parquet",
            data_files=[str(path) for path in files],
            split="train",
            cache_dir=str(dataset_cache),
            keep_in_memory=False,
        )
        if len(dataset) != int(scan["row_count"]):
            raise ValueError("dataset row count changed after indexing")
        if fixed_rows and max(fixed_rows) >= len(dataset):
            raise ValueError("fixed capacity-probe row index exceeds the selected dataset")
        resume_path, start_step = resolve_resume(run_dir, args.resume)
        resume_state = (
            json.loads((resume_path / "trainer_state.json").read_text(encoding="utf-8"))
            if resume_path is not None
            else {}
        )
        if resume_path is not None and int(resume_state.get("loss_count_total", -1)) != start_step:
            raise ValueError("checkpoint lacks exact cumulative loss accounting")
        model_source = resume_path / "model" if resume_path is not None else args.model.resolve()
        tokenizer = AutoTokenizer.from_pretrained(str(model_source), local_files_only=True)
        tokenizer.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(
            str(model_source),
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
            attn_implementation="sdpa",
        )
        model.config.use_cache = False
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        device = next(model.parameters()).device
        conditioner = None
        if args.mode == "factorized":
            conditioner = FactorizedFamilyViewEmbedding(
                len(family_to_id),
                len(dataset),
                args.id_dim,
                args.virtual_tokens,
                int(model.config.hidden_size),
            ).to(device)
            if resume_path is not None:
                conditioner.load_state_dict(
                    torch.load(resume_path / "conditioning.pt", map_location=device, weights_only=True)
                )

        dense_groups: list[dict[str, Any]] = [
            {
                "params": [parameter for parameter in model.parameters() if parameter.requires_grad],
                "lr": args.model_learning_rate,
                "weight_decay": args.weight_decay,
            }
        ]
        task_optimizer = None
        if conditioner is not None:
            dense_groups.append(
                {
                    "params": list(conditioner.projection.parameters()),
                    "lr": args.view_learning_rate,
                    "weight_decay": 0.0,
                }
            )
            task_optimizer = torch.optim.SparseAdam(
                [
                    {
                        "params": list(conditioner.family.parameters()),
                        "lr": args.task_learning_rate,
                    },
                    {
                        "params": list(conditioner.augmentation.parameters()),
                        "lr": args.view_learning_rate,
                    },
                ]
            )
        dense_optimizer = torch.optim.AdamW(dense_groups, fused=torch.cuda.is_available())
        schedule = lambda step: lr_multiplier(  # noqa: E731
            step, warmup_steps=args.warmup_steps, total_steps=args.steps
        )
        dense_scheduler = torch.optim.lr_scheduler.LambdaLR(dense_optimizer, schedule)
        task_scheduler = (
            torch.optim.lr_scheduler.LambdaLR(task_optimizer, schedule)
            if task_optimizer is not None
            else None
        )
        if resume_path is not None:
            dense_optimizer.load_state_dict(
                torch.load(resume_path / "dense_optimizer.pt", map_location=device, weights_only=False)
            )
            if task_optimizer is not None:
                task_optimizer.load_state_dict(
                    torch.load(resume_path / "task_optimizer.pt", map_location=device, weights_only=False)
                )
            scheduler_state = torch.load(
                resume_path / "schedulers.pt", map_location="cpu", weights_only=False
            )
            dense_scheduler.load_state_dict(scheduler_state["dense_scheduler"])
            if task_scheduler is not None:
                task_scheduler.load_state_dict(scheduler_state["task_scheduler"])

        config = {
            "model": str(args.model.resolve()),
            "model_source": str(model_source),
            "mode": args.mode,
            "steps": args.steps,
            "start_step": start_step,
            "batch_size": args.batch_size,
            "pairs_per_instance": args.pairs_per_instance,
            "fixed_row_indices": fixed_rows,
            "model_learning_rate": args.model_learning_rate,
            "task_learning_rate": args.task_learning_rate if conditioner is not None else None,
            "view_learning_rate": args.view_learning_rate if conditioner is not None else None,
            "virtual_tokens": args.virtual_tokens if conditioner is not None else 0,
            "id_dim": args.id_dim if conditioner is not None else 0,
            "max_length": args.max_length,
            "warmup_steps": args.warmup_steps,
            "weight_decay": args.weight_decay,
            "gradient_checkpointing": args.gradient_checkpointing,
            "checkpoint_every": args.checkpoint_every,
            "save_final_model": not args.no_save_final_model,
            "seed": args.seed,
            "data_glob": args.data_glob,
            "data_index": str(scan_path),
            "max_data_files": args.max_data_files,
            "data_rows": len(dataset),
            "dataset_cache": str(dataset_cache),
            "data_files": scan["files"],
            "rows_by_source": scan.get("rows_by_source", {}),
            "family_count": len(family_to_id),
            "family_sha256": scan["family_sha256"],
            "augmentation_suffixes": scan["view_ids"],
            "augmentation_instance_count": len(dataset) if conditioner is not None else 0,
            "prompt_contract": "one input board only; assistant target only in loss",
            "conditioning_contract": (
                "zero-initialized sparse family ID plus unique task-augmentation-instance ID, "
                "mapped through a shared low-rank projection"
            ),
            "private_test_contract": (
                "pretraining family/instance IDs are never reused; evaluation carries only the "
                "shared projection and creates fresh task-local family/augmentation IDs"
            ),
            "stream_contract": (
                "splitmix64(seed xor global_group_ordinal), exact resume; consecutive "
                "pairs_per_instance examples share one task/augmentation row ID"
            ),
        }
        existing_config_path = run_dir / "config.json"
        if resume_path is not None:
            if not existing_config_path.is_file():
                raise FileNotFoundError("resume requested but config.json is missing")
            existing_config = json.loads(existing_config_path.read_text(encoding="utf-8"))
            immutable = (
                "model",
                "mode",
                "steps",
                "batch_size",
                "pairs_per_instance",
                "fixed_row_indices",
                "model_learning_rate",
                "task_learning_rate",
                "view_learning_rate",
                "virtual_tokens",
                "id_dim",
                "max_length",
                "warmup_steps",
                "weight_decay",
                "seed",
                "family_sha256",
            )
            drift = {
                key: {"existing": existing_config.get(key), "requested": config.get(key)}
                for key in immutable
                if existing_config.get(key) != config.get(key)
            }
            if drift:
                raise ValueError(f"resume configuration drift: {drift}")
        atomic_json(run_dir / "config.json", config)
        model.train()
        if conditioner is not None:
            conditioner.train()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        losses: list[float] = []
        tokens_seen = 0
        max_sequence_length_seen = int(resume_state.get("max_sequence_length_seen", 0))
        for step in range(start_step, args.steps):
            if fixed_rows:
                row_indices, pair_selectors = fixed_batch_coordinates(
                    step, args.batch_size, args.pairs_per_instance, fixed_rows
                )
            else:
                row_indices, pair_selectors = sample_batch_coordinates(
                    args.seed,
                    step,
                    args.batch_size,
                    len(dataset),
                    args.pairs_per_instance,
                )
            rows = [dataset[index] for index in row_indices]
            batch = encode_batch(
                tokenizer,
                rows,
                family_to_id,
                row_indices,
                pair_selectors,
                args.max_length,
                device,
            )
            max_sequence_length_seen = max(
                max_sequence_length_seen, int(batch["input_ids"].shape[1])
            )
            token_embeddings = model.get_input_embeddings()(batch["input_ids"])
            ids = (
                conditioner(batch["family_ids"], batch["augmentation_ids"])
                if conditioner is not None
                else None
            )
            inputs_embeds = add_conditioning(token_embeddings, batch["attention_mask"], ids)
            dense_optimizer.zero_grad(set_to_none=True)
            if task_optimizer is not None:
                task_optimizer.zero_grad(set_to_none=True)
            output = model(
                inputs_embeds=inputs_embeds,
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = output.loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at step {step + 1}")
            loss.backward()
            dense_clip_params = [parameter for parameter in model.parameters() if parameter.grad is not None]
            if conditioner is not None:
                dense_clip_params.extend(
                    parameter
                    for parameter in conditioner.projection.parameters()
                    if parameter.grad is not None
                )
                clip_sparse_gradient(conditioner.family.weight, 1.0)
                clip_sparse_gradient(conditioner.augmentation.weight, 1.0)
            torch.nn.utils.clip_grad_norm_(dense_clip_params, 1.0)
            dense_optimizer.step()
            if task_optimizer is not None:
                task_optimizer.step()
            dense_scheduler.step()
            if task_scheduler is not None:
                task_scheduler.step()
            loss_value = float(loss.detach().cpu())
            losses.append(loss_value)
            tokens_seen += int(batch["attention_mask"].sum().item())
            completed = step + 1
            if completed == 1 or completed % args.log_every == 0 or completed == args.steps:
                elapsed = time.perf_counter() - started
                recent = sum(losses[-args.log_every :]) / min(len(losses), args.log_every)
                cumulative = cumulative_training_stats(resume_state, losses, tokens_seen, elapsed)
                peak = (
                    int(torch.cuda.max_memory_allocated(device)) if torch.cuda.is_available() else 0
                )
                peak_reserved = (
                    int(torch.cuda.max_memory_reserved(device)) if torch.cuda.is_available() else 0
                )
                progress = {
                    **config,
                    "completed_steps": completed,
                    "latest_loss": loss_value,
                    "initial_loss_since_resume": losses[0],
                    "recent_mean_loss": recent,
                    "mean_loss_since_resume": sum(losses) / len(losses),
                    "tokens_seen_since_resume": tokens_seen,
                    "tokens_seen_total": cumulative["tokens_seen_total"],
                    "elapsed_seconds_since_resume": elapsed,
                    "elapsed_seconds_total": cumulative["elapsed_seconds_total"],
                    "examples_per_second": ((completed - start_step) * args.batch_size) / elapsed,
                    "tokens_per_second": tokens_seen / elapsed,
                    "max_sequence_length_seen": max_sequence_length_seen,
                    "peak_allocated_bytes": peak,
                    "peak_reserved_bytes": peak_reserved,
                    "dense_learning_rates": [group["lr"] for group in dense_optimizer.param_groups],
                    "task_learning_rate_current": (
                        task_optimizer.param_groups[0]["lr"] if task_optimizer is not None else None
                    ),
                }
                atomic_json(run_dir / "progress.json", progress)
                print(
                    f"[TRAIN] step={completed}/{args.steps} loss={loss_value:.6f} "
                    f"mean={recent:.6f} examples_s={progress['examples_per_second']:.2f} "
                    f"peak_GiB={peak / 2**30:.2f}",
                    flush=True,
                )
            if args.checkpoint_every and completed % args.checkpoint_every == 0:
                checkpoint_elapsed = time.perf_counter() - started
                save_checkpoint(
                    run_dir,
                    completed,
                    model,
                    tokenizer,
                    conditioner,
                    dense_optimizer,
                    task_optimizer,
                    dense_scheduler,
                    task_scheduler,
                    {
                        **config,
                        **cumulative_training_stats(
                            resume_state, losses, tokens_seen, checkpoint_elapsed
                        ),
                        "max_sequence_length_seen": max_sequence_length_seen,
                    },
                )

        final_dir = run_dir / "final_model"
        if not args.no_save_final_model:
            if final_dir.exists():
                shutil.rmtree(final_dir)
            model.save_pretrained(final_dir, safe_serialization=True, max_shard_size="5GB")
            tokenizer.save_pretrained(final_dir)
            if conditioner is not None:
                torch.save(conditioner.state_dict(), run_dir / "pretraining_conditioning.pt")
                torch.save(
                    {"projection.weight": conditioner.projection.weight.detach().cpu()},
                    run_dir / "conditioning_projection.pt",
                )
            final_model_manifest = tree_manifest(final_dir)
            atomic_json(final_dir / "SHA256_MANIFEST.json", final_model_manifest)
            conditioning_sha256 = (
                sha256(run_dir / "pretraining_conditioning.pt")
                if conditioner is not None
                else None
            )
            projection_sha256 = (
                sha256(run_dir / "conditioning_projection.pt")
                if conditioner is not None
                else None
            )
        else:
            final_model_manifest = []
            conditioning_sha256 = None
            projection_sha256 = None
        elapsed = time.perf_counter() - started
        cumulative = cumulative_training_stats(resume_state, losses, tokens_seen, elapsed)
        loss_trace_path = run_dir / "loss_trace.json"
        atomic_json(
            loss_trace_path,
            {
                "start_step": start_step,
                "completed_steps": args.steps,
                "losses_since_resume": losses,
                "cumulative": cumulative,
            },
        )
        result = {
            **config,
            "status": "complete",
            "completed_steps": args.steps,
            "elapsed_seconds_since_resume": elapsed,
            "elapsed_seconds_total": cumulative["elapsed_seconds_total"],
            "tokens_seen_since_resume": tokens_seen,
            "tokens_seen_total": cumulative["tokens_seen_total"],
            "max_sequence_length_seen": max_sequence_length_seen,
            "examples_seen_total": args.steps * args.batch_size,
            "loss_count_total": cumulative["loss_count_total"],
            "final_loss": cumulative["last_20_losses"][-1] if cumulative["last_20_losses"] else None,
            "initial_loss_since_resume": losses[0] if losses else None,
            "initial_loss_total": cumulative["initial_loss_total"],
            "mean_loss_since_resume": sum(losses) / len(losses) if losses else None,
            "mean_loss_total": cumulative["mean_loss_total"],
            "last_20_mean_loss": cumulative["last_20_mean_loss_total"],
            "loss_trace_sha256": sha256(loss_trace_path),
            "peak_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device)) if torch.cuda.is_available() else 0
            ),
            "peak_reserved_bytes": (
                int(torch.cuda.max_memory_reserved(device)) if torch.cuda.is_available() else 0
            ),
            "final_model": str(final_dir) if not args.no_save_final_model else None,
            "final_model_manifest": final_model_manifest,
            "pretraining_conditioning_sha256": conditioning_sha256,
            "pretraining_conditioning_saved_for_audit_only": conditioner is not None,
            "conditioning_projection": (
                str(run_dir / "conditioning_projection.pt")
                if conditioner is not None and not args.no_save_final_model
                else None
            ),
            "conditioning_projection_sha256": projection_sha256,
            "conditioning_reuse_contract": (
                "reuse conditioning_projection.pt only; initialize fresh family and "
                "task-view rows; never load pretraining_conditioning.pt for private tasks"
                if conditioner is not None
                else None
            ),
            "evaluation_must_initialize_fresh_conditioning": conditioner is not None,
        }
        atomic_json(run_dir / "result.json", result)
        (run_dir / "COMPLETE").touch()
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return 0
    except Exception as error:
        (run_dir / "FAILED").write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
