#!/usr/bin/env python3
"""Verify exact step-zero equivalence for the DeepEdit 2x2 model family."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from hydra import compose, initialize_config_dir
import torch

from pretrain import create_dataloader, create_model, load_synced_config


CONFIGS = {
    "shared_dense": "cfg_local_arc1_easy_support_w1024_c4_halt_detached_eval",
    "phase_pairs_dense": (
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_halt_detached_eval"
    ),
    "shared_edit_observed": (
        "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval"
    ),
    "phase_pairs_edit_observed": (
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_edit_observed_only_halt_detached_eval"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=8675309)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_digest(tensors: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        tensor = value.detach().contiguous().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def compose_config(
    *,
    config_dir: Path,
    config_name: str,
    checkpoint: Path,
    data_path: Path,
    batch_size: int,
):
    with initialize_config_dir(
        config_dir=str(config_dir.resolve()),
        version_base=None,
    ):
        hydra_config = compose(
            config_name=config_name,
            overrides=[
                f"data_paths=[{data_path.resolve()}]",
                f"data_paths_test=[{data_path.resolve()}]",
                f"global_batch_size={batch_size}",
                f"load_checkpoint={checkpoint.resolve()}",
                "++disable_compile=true",
                "run_name=null",
                "checkpoint_path=null",
            ],
        )
    return load_synced_config(hydra_config, rank=0, world_size=1)


def cuda_batch(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value.cuda(non_blocking=False)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def snapshot_carry(carry: Any) -> dict[str, torch.Tensor]:
    tensors = {
        "decode_latent": carry.recurrent_state.decode_latent,
        "scratchpad_latent": carry.recurrent_state.scratchpad_latent,
        "outer_timestep": carry.recurrent_state.outer_timestep,
        "mask_fraction": carry.recurrent_state.mask_fraction,
        "step_count": carry.step_count,
        "is_halted": carry.is_halted,
    }
    if carry.task_prefix is not None:
        tensors["task_prefix"] = carry.task_prefix
    return {name: value.detach().cpu() for name, value in tensors.items()}


def assert_exact(
    candidate: Mapping[str, torch.Tensor],
    reference: Mapping[str, torch.Tensor],
    *,
    label: str,
) -> None:
    if set(candidate) != set(reference):
        raise AssertionError(
            f"{label} tensor keys differ: "
            f"candidate={sorted(candidate)} reference={sorted(reference)}"
        )
    for name, expected in reference.items():
        actual = candidate[name]
        if not torch.equal(actual, expected):
            difference = (
                actual.to(torch.float32) - expected.to(torch.float32)
            ).abs()
            raise AssertionError(
                f"{label}.{name} is not bitwise equal; "
                f"max_abs={float(difference.max())}"
            )


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("equivalence verification requires CUDA")
    checkpoint = args.checkpoint.resolve()
    data_path = args.data_path.resolve()
    output = args.output.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not (data_path / "train" / "dataset.json").is_file():
        raise FileNotFoundError(data_path / "train" / "dataset.json")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")

    os.environ["DISABLE_COMPILE"] = "1"
    baseline_config = compose_config(
        config_dir=args.config_dir,
        config_name=CONFIGS["shared_dense"],
        checkpoint=checkpoint,
        data_path=data_path,
        batch_size=args.batch_size,
    )
    loader, metadata = create_dataloader(
        baseline_config,
        split="test",
        rank=0,
        world_size=1,
        epochs_per_iter=1,
        global_batch_size=args.batch_size,
        test_set_mode=True,
    )
    item = next(iter(loader))
    batch = item[1] if isinstance(item, (tuple, list)) else item
    batch = cuda_batch(batch)
    del loader

    reference_outputs: dict[str, torch.Tensor] | None = None
    reference_carry: dict[str, torch.Tensor] | None = None
    arms: dict[str, Any] = {}
    for arm, config_name in CONFIGS.items():
        config = compose_config(
            config_dir=args.config_dir,
            config_name=config_name,
            checkpoint=checkpoint,
            data_path=data_path,
            batch_size=args.batch_size,
        )
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model, optimizers, _lrs, payload = create_model(
            config,
            metadata,
            rank=0,
            world_size=1,
        )
        if int(payload["step"]) != 20000:
            raise AssertionError("unexpected source checkpoint step")
        model.eval()
        state = model.state_dict()
        if "phase_pairs" in arm:
            for key, value in state.items():
                marker = "recurrent_block.layers.2."
                if marker in key:
                    source_key = key.replace(marker, "recurrent_block.layers.0.")
                    if not torch.equal(value, state[source_key]):
                        raise AssertionError(f"phase clone mismatch: {key}")
                marker = "recurrent_block.layers.3."
                if marker in key:
                    source_key = key.replace(marker, "recurrent_block.layers.1.")
                    if not torch.equal(value, state[source_key]):
                        raise AssertionError(f"phase clone mismatch: {key}")
        edit_gate_keys = [
            key for key in state if "support_edit_logit_prior.gate_" in key
        ]
        if "edit_observed" in arm:
            if not edit_gate_keys:
                raise AssertionError(f"{arm} has no edit gate")
            if any(torch.count_nonzero(state[key]).item() for key in edit_gate_keys):
                raise AssertionError(f"{arm} edit gate is not zero")

        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        with torch.no_grad():
            with torch.device("cuda"):
                initial_carry = model.initial_carry(batch)
            new_carry, _loss, _metrics, outputs, _done = model(
                carry=initial_carry,
                batch=batch,
                return_keys=(
                    "logits",
                    "q_halt_logits",
                    "q_continue_logits",
                ),
            )
        if outputs is None:
            raise AssertionError(f"{arm} returned no outputs")
        output_tensors = {
            key: outputs[key].detach().cpu()
            for key in (
                "logits",
                "q_halt_logits",
                "q_continue_logits",
            )
        }
        carry_tensors = snapshot_carry(new_carry)
        if reference_outputs is None:
            reference_outputs = output_tensors
            reference_carry = carry_tensors
        else:
            assert reference_carry is not None
            assert_exact(output_tensors, reference_outputs, label=f"{arm}.outputs")
            assert_exact(carry_tensors, reference_carry, label=f"{arm}.carry")
        arms[arm] = {
            "config_name": config_name,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "state_tensors": len(state),
            "edit_gate_tensors": edit_gate_keys,
            "output_sha256": tensor_digest(output_tensors),
            "carry_sha256": tensor_digest(carry_tensors),
        }
        del model, optimizers, state
        torch.cuda.empty_cache()

    result = {
        "schema_version": 1,
        "status": "bitwise_equal",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "data_path": str(data_path),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "layer_applications_per_core_forward": 30,
        "arms": arms,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
