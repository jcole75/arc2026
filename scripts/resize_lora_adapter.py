#!/usr/bin/env python3
"""Resize a PEFT LoRA adapter rank while preserving its initial function."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="Source adapter directory")
    p.add_argument("--output", required=True, type=Path, help="Destination adapter directory")
    p.add_argument("--target-rank", required=True, type=int, help="New LoRA rank")
    p.add_argument("--target-alpha", type=float, default=None, help="New LoRA alpha")
    p.add_argument("--seed", type=int, default=42, help="Seed for newly added A rows")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace output directory if it already exists",
    )
    return p.parse_args()


def _copy_sidecar_files(src: Path, dst: Path) -> None:
    for path in src.iterdir():
        if path.name == "adapter_model.safetensors":
            continue
        target = dst / path.name
        if path.is_dir():
            shutil.copytree(path, target)
        else:
            shutil.copy2(path, target)


def _resize_lora_a(
    tensor: torch.Tensor,
    target_rank: int,
    generator: torch.Generator,
) -> torch.Tensor:
    old_rank = tensor.shape[0]
    if target_rank == old_rank:
        return tensor.clone()
    if target_rank < old_rank:
        return tensor[:target_rank, :].clone()

    out = tensor.new_empty((target_rank, tensor.shape[1]))
    out[:old_rank, :] = tensor
    extra = torch.empty(
        (target_rank - old_rank, tensor.shape[1]),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    # Match the usual LoRA A initialization. B remains zero for new slots, so
    # the adapter function is unchanged at conversion time but gradients flow.
    torch.nn.init.kaiming_uniform_(extra, a=math.sqrt(5), generator=generator)
    out[old_rank:, :] = extra
    return out


def _resize_lora_b(tensor: torch.Tensor, target_rank: int) -> torch.Tensor:
    old_rank = tensor.shape[1]
    if target_rank == old_rank:
        return tensor.clone()
    if target_rank < old_rank:
        return tensor[:, :target_rank].clone()

    out = tensor.new_zeros((tensor.shape[0], target_rank))
    out[:, :old_rank] = tensor
    return out


def _resize_state_dict(
    state_dict: dict[str, torch.Tensor],
    target_rank: int,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    resized: dict[str, torch.Tensor] = {}
    counts = {"lora_A": 0, "lora_B": 0, "other": 0}

    for key, tensor in state_dict.items():
        cpu_tensor = tensor.detach().cpu()
        if key.endswith(".lora_A.weight"):
            resized[key] = _resize_lora_a(cpu_tensor, target_rank, generator)
            counts["lora_A"] += 1
        elif key.endswith(".lora_B.weight"):
            resized[key] = _resize_lora_b(cpu_tensor, target_rank)
            counts["lora_B"] += 1
        else:
            resized[key] = cpu_tensor.clone()
            counts["other"] += 1

    return resized, counts


def _delta_diff_summary(
    old: dict[str, torch.Tensor],
    new: dict[str, torch.Tensor],
    old_alpha: float,
    old_rank: int,
    new_alpha: float,
    new_rank: int,
) -> dict[str, float | int]:
    max_abs = 0.0
    checked = 0
    for a_key, old_a in old.items():
        if not a_key.endswith(".lora_A.weight"):
            continue
        b_key = a_key.replace(".lora_A.weight", ".lora_B.weight")
        if b_key not in old:
            continue
        old_delta = old[b_key].float().matmul(old_a.float()) * (old_alpha / old_rank)
        new_delta = new[b_key].float().matmul(new[a_key].float()) * (new_alpha / new_rank)
        diff = (old_delta - new_delta).abs().max().item()
        max_abs = max(max_abs, diff)
        checked += 1
    return {"checked_pairs": checked, "max_abs_delta_diff": max_abs}


def main() -> None:
    args = _parse_args()
    src = args.input
    dst = args.output
    if args.target_rank <= 0:
        raise ValueError("--target-rank must be positive")
    if not (src / "adapter_config.json").is_file():
        raise FileNotFoundError(src / "adapter_config.json")
    if not (src / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(src / "adapter_model.safetensors")
    if dst.exists():
        if not args.overwrite:
            raise FileExistsError(f"{dst} already exists; use --overwrite")
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    config = json.loads((src / "adapter_config.json").read_text())
    old_rank = int(config["r"])
    old_alpha = float(config["lora_alpha"])
    new_alpha = float(args.target_alpha if args.target_alpha is not None else old_alpha)

    old_state = load_file(str(src / "adapter_model.safetensors"))
    new_state, counts = _resize_state_dict(old_state, args.target_rank, args.seed)
    summary = _delta_diff_summary(
        old_state,
        new_state,
        old_alpha,
        old_rank,
        new_alpha,
        args.target_rank,
    )

    _copy_sidecar_files(src, dst)
    config["r"] = int(args.target_rank)
    config["lora_alpha"] = new_alpha
    config["rank_pattern"] = {}
    config["alpha_pattern"] = {}
    (dst / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(new_state, str(dst / "adapter_model.safetensors"))

    metadata = {
        "source": str(src),
        "old_rank": old_rank,
        "old_alpha": old_alpha,
        "target_rank": args.target_rank,
        "target_alpha": new_alpha,
        "seed": args.seed,
        "tensor_counts": counts,
        "delta_equivalence": summary,
        "new_slot_init": "lora_A kaiming_uniform, lora_B zero",
    }
    (dst / "resize_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
