#!/usr/bin/env python3
"""Rank frozen ARC candidates by label-free conjoint board reconstruction.

Only public task demonstrations, known test inputs, and proposed output grids
enter this process.  The independent scorer is intentionally a different
program so hidden query outputs cannot influence candidate ordering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from hydra import compose, initialize_config_dir
import numpy as np
import torch

from dataset.build_hf_arc_mixture import arc_grid_to_np, encode_grid_pair
from dataset.common import PuzzleDatasetMetadata
from pretrain import create_model, load_synced_config


MASK_TOKEN_ID = 12


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deterministic_mask(
    encoded_input: np.ndarray,
    *,
    task_id: str,
    test_index: int,
    rate: float,
    seed: int,
    namespace: str = "input",
) -> np.ndarray:
    if not 0.0 < rate <= 1.0:
        raise ValueError("mask rates must be in (0, 1]")
    valid_indices = np.flatnonzero((encoded_input >= 2) & (encoded_input < MASK_TOKEN_ID))
    if not valid_indices.size:
        raise ValueError("query input has no valid color cells")
    count = max(1, min(valid_indices.size, round(rate * valid_indices.size)))
    material = f"{seed}:{namespace}:{task_id}:{test_index}:{rate:.8f}".encode()
    local_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
    rng = np.random.default_rng(local_seed)
    selected = rng.choice(valid_indices, size=count, replace=False)
    mask = np.zeros_like(encoded_input, dtype=np.bool_)
    mask[selected] = True
    return mask


def encode_task_batch(
    task: dict[str, Any],
    query_input: list[list[int]],
    candidate_grids: Sequence[list[list[int]]],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    query_encoded, _ = encode_grid_pair(
        arc_grid_to_np(query_input),
        arc_grid_to_np(query_input),
    )
    support_inputs = np.zeros((8, 900), dtype=np.uint8)
    support_labels = np.zeros((8, 900), dtype=np.uint8)
    support_mask = np.zeros(8, dtype=np.bool_)
    train_rows = task.get("train")
    if not isinstance(train_rows, list) or not train_rows:
        raise ValueError("task has no training demonstrations")
    if len(train_rows) > 8:
        raise ValueError("task exceeds the frozen eight-support contract")
    for index, row in enumerate(train_rows):
        encoded_input, encoded_output = encode_grid_pair(
            arc_grid_to_np(row["input"]),
            arc_grid_to_np(row["output"]),
        )
        support_inputs[index] = encoded_input
        support_labels[index] = encoded_output
        support_mask[index] = True

    candidate_encoded = np.stack(
        [
            encode_grid_pair(arc_grid_to_np(grid), arc_grid_to_np(grid))[0]
            for grid in candidate_grids
        ]
    ).astype(np.int32, copy=False)
    count = len(candidate_grids)
    batch = {
        "inputs": torch.from_numpy(np.repeat(query_encoded[None, :], count, axis=0).astype(np.int32)),
        "support_inputs": torch.from_numpy(np.repeat(support_inputs[None, :, :], count, axis=0).astype(np.int32)),
        "support_labels": torch.from_numpy(np.repeat(support_labels[None, :, :], count, axis=0).astype(np.int32)),
        "support_mask": torch.from_numpy(np.repeat(support_mask[None, :], count, axis=0)),
        "puzzle_identifiers": torch.zeros(count, dtype=torch.int32),
    }
    return batch, torch.from_numpy(candidate_encoded)


def _unwrap_reconstruction_model(model: torch.nn.Module) -> torch.nn.Module:
    current = getattr(model, "_orig_mod", model)
    current = getattr(current, "model", current)
    if not hasattr(current, "reconstruct_conjoint_from_candidate"):
        raise TypeError("checkpoint model has no conjoint candidate reconstruction method")
    return current


def build_model(checkpoint: Path, *, config_name: str) -> torch.nn.Module:
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        hydra_config = compose(
            config_name=config_name,
            overrides=[
                f"load_checkpoint={checkpoint}",
                "global_batch_size=1",
                "disable_compile=true",
                "resume_checkpoint_state=false",
            ],
        )
    config = load_synced_config(hydra_config, rank=0, world_size=1)
    metadata = PuzzleDatasetMetadata(
        pad_id=0,
        ignore_label_id=0,
        blank_identifier_id=0,
        vocab_size=13,
        seq_len=900,
        mask_token_id=MASK_TOKEN_ID,
        num_puzzle_identifiers=1,
        total_groups=1,
        mean_puzzle_examples=1.0,
        total_puzzles=1,
        sets=["all"],
    )
    head, _optimizers, _lrs, payload = create_model(
        config,
        metadata,
        rank=0,
        world_size=1,
    )
    if not isinstance(payload, dict) or int(payload.get("step", -1)) <= 0:
        raise ValueError("candidate verifier requires a trained checkpoint payload")
    head.eval()
    return _unwrap_reconstruction_model(head)


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.to(device, non_blocking=True) for name, value in batch.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-bank", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--config-name",
        default="cfg_pretrain_support_idfree_w512_c4_candidate_conditioned_input_denoising_pilot",
    )
    parser.add_argument("--mask-rates", default="0.25,0.50,0.75,1.00")
    parser.add_argument("--seed", type=int, default=20260830)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("candidate verifier evaluation requires CUDA")
    bank = json.loads(args.candidate_bank.read_text(encoding="utf-8"))
    challenges = json.loads(args.challenges.read_text(encoding="utf-8"))
    if bank.get("selection_used_solution_labels") is not False:
        raise ValueError("candidate bank is not explicitly label-free")
    if bank.get("solutions_present") is not False:
        raise ValueError("candidate bank is contaminated with solutions")
    if bank.get("challenge_sha256") != sha256(args.challenges):
        raise ValueError("challenge hash differs from frozen candidate bank")
    task_ids = [str(value) for value in bank["task_ids"]]
    if set(bank["tasks"]) != set(task_ids):
        raise ValueError("candidate bank task coverage drift")
    rates = tuple(float(value) for value in args.mask_rates.split(","))
    if not rates or len(set(rates)) != len(rates):
        raise ValueError("mask rates must be nonempty and unique")

    checkpoint_sha = sha256(args.checkpoint)
    model = build_model(args.checkpoint.resolve(), config_name=args.config_name)
    device = torch.device("cuda")
    model.to(device)

    submission: dict[str, list[dict[str, Any]]] = {}
    detail_tasks: dict[str, list[dict[str, Any]]] = {}
    for task_id in task_ids:
        task = challenges[task_id]
        bank_rows = bank["tasks"][task_id]
        if len(bank_rows) != len(task["test"]):
            raise ValueError(f"query count drift for {task_id}")
        submission_rows = []
        detail_rows = []
        for test_index, row in enumerate(bank_rows):
            candidates = row["candidates"]
            grids = [candidate["grid"] for candidate in candidates]
            batch_cpu, candidate_cpu = encode_task_batch(
                task,
                task["test"][test_index]["input"],
                grids,
            )
            batch = move_batch(batch_cpu, device)
            candidate_outputs = candidate_cpu.to(device)
            encoded_input = batch_cpu["inputs"][0].numpy()
            per_candidate = [
                {
                    "candidate_sha256": candidate["candidate_sha256"],
                    "grid": candidate["grid"],
                    "origins": candidate["origins"],
                    "mask_metrics": [],
                }
                for candidate in candidates
            ]
            with torch.inference_mode():
                for rate in rates:
                    mask_np = deterministic_mask(
                        encoded_input,
                        task_id=task_id,
                        test_index=test_index,
                        rate=rate,
                        seed=args.seed,
                    )
                    input_mask = torch.from_numpy(
                        np.repeat(mask_np[None, :], len(candidates), axis=0)
                    ).to(device)
                    output_mask_np = np.stack(
                        [
                            deterministic_mask(
                                candidate_cpu[index].numpy(),
                                task_id=task_id,
                                test_index=test_index,
                                rate=rate,
                                seed=args.seed,
                                namespace="output",
                            )
                            for index in range(len(candidates))
                        ]
                    )
                    output_mask = torch.from_numpy(output_mask_np).to(device)
                    result = model.reconstruct_conjoint_from_candidate(
                        batch,
                        candidate_outputs,
                        input_mask,
                        output_mask,
                    )
                    joint_losses = result["joint_reconstruction_loss"].detach().cpu().tolist()
                    input_losses = result["input_reconstruction_loss"].detach().cpu().tolist()
                    output_losses = result["output_reconstruction_loss"].detach().cpu().tolist()
                    input_accuracies = result["input_masked_accuracy"].detach().cpu().tolist()
                    output_accuracies = result["output_masked_accuracy"].detach().cpu().tolist()
                    joint_exact = result["joint_masked_exact"].detach().cpu().tolist()
                    input_count = result["input_masked_count"].detach().cpu().tolist()
                    output_count = result["output_masked_count"].detach().cpu().tolist()
                    for index in range(len(candidates)):
                        per_candidate[index]["mask_metrics"].append(
                            {
                                "rate": rate,
                                "joint_loss": float(joint_losses[index]),
                                "input_loss": float(input_losses[index]),
                                "output_loss": float(output_losses[index]),
                                "input_masked_accuracy": float(input_accuracies[index]),
                                "output_masked_accuracy": float(output_accuracies[index]),
                                "joint_masked_exact": bool(joint_exact[index]),
                                "input_masked_count": int(input_count[index]),
                                "output_masked_count": int(output_count[index]),
                            }
                        )
            for candidate in per_candidate:
                candidate["mean_reconstruction_loss"] = float(
                    np.mean([row["joint_loss"] for row in candidate["mask_metrics"]])
                )
                candidate["mean_input_masked_accuracy"] = float(
                    np.mean([row["input_masked_accuracy"] for row in candidate["mask_metrics"]])
                )
                candidate["mean_output_masked_accuracy"] = float(
                    np.mean([row["output_masked_accuracy"] for row in candidate["mask_metrics"]])
                )
            ranked = sorted(
                per_candidate,
                key=lambda candidate: (
                    candidate["mean_reconstruction_loss"],
                    candidate["candidate_sha256"],
                ),
            )
            first = ranked[0]
            second = ranked[1] if len(ranked) > 1 else ranked[0]
            submission_rows.append(
                {"attempt_1": first["grid"], "attempt_2": second["grid"]}
            )
            detail_rows.append(
                {
                    "test_index": test_index,
                    "candidate_count": len(ranked),
                    "ranking": ranked,
                    "selected_candidate_sha256": [
                        first["candidate_sha256"],
                        second["candidate_sha256"],
                    ],
                }
            )
        submission[task_id] = submission_rows
        detail_tasks[task_id] = detail_rows

    args.output_dir.mkdir(parents=True, exist_ok=False)
    submission_path = args.output_dir / "ranked_submission.json"
    details_path = args.output_dir / "ranking_details.json"
    receipt_path = args.output_dir / "RANKING_RECEIPT.json"
    submission_path.write_text(json.dumps(submission, indent=2, sort_keys=True) + "\n")
    details_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "protocol": "candidate-conjoint-input-output-reconstruction-ranking-v2",
                "selection_used_solution_labels": False,
                "checkpoint_sha256": checkpoint_sha,
                "candidate_bank_sha256": sha256(args.candidate_bank),
                "challenge_sha256": sha256(args.challenges),
                "mask_rates": rates,
                "mask_seed": args.seed,
                "task_ids": task_ids,
                "tasks": detail_tasks,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    receipt = {
        "format_version": 1,
        "status": "ranking_frozen_without_query_labels",
        "selection_used_solution_labels": False,
        "checkpoint_sha256": checkpoint_sha,
        "candidate_bank_sha256": sha256(args.candidate_bank),
        "ranked_submission_sha256": sha256(submission_path),
        "ranking_details_sha256": sha256(details_path),
        "task_count": len(task_ids),
        "query_count": sum(len(rows) for rows in submission.values()),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
