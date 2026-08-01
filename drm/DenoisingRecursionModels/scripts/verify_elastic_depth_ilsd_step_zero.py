#!/usr/bin/env python3
"""CUDA bitwise C4 proof for the dense elastic-depth/ILSD 2x2 family."""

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
    "elastic_fixed": (
        "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval"
    ),
    "elastic_variable": (
        "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_elastic_depth_halt_detached_eval"
    ),
    "elastic_ilsd": (
        "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_ilsd_halt_detached_eval"
    ),
    "elastic_variable_ilsd": (
        "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_elastic_depth_ilsd_halt_detached_eval"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=8675309)
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs",
    )
    return parser.parse_args()


def compose_config(args: argparse.Namespace, name: str):
    with initialize_config_dir(
        config_dir=str(args.config_dir.resolve()), version_base=None
    ):
        raw = compose(
            config_name=name,
            overrides=[
                f"data_paths=[{args.data_path.resolve()}]",
                f"data_paths_test=[{args.data_path.resolve()}]",
                f"global_batch_size={args.batch_size}",
                f"load_checkpoint={args.checkpoint.resolve()}",
                "++disable_compile=true",
                "run_name=null",
                "checkpoint_path=null",
            ],
        )
    return load_synced_config(raw, rank=0, world_size=1)


def cuda_batch(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value.cuda(non_blocking=False)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def elastic_controls(
    batch: Mapping[str, Any], *, enabled: bool
) -> dict[str, Any]:
    result = dict(batch)
    if not enabled:
        return result
    exemplar = next(
        value for value in batch.values() if isinstance(value, torch.Tensor)
    )
    batch_size = int(exemplar.shape[0])
    # In [2,3,4,5,6], optimizer step three is the scheduled C4 step.  The
    # singleton [4] schedule also accepts step three.  Model-side validation
    # must reject any incoherent step/depth pair.
    result["elastic_recurrence_depth"] = torch.full(
        (batch_size,), 4, dtype=torch.long, device=exemplar.device
    )
    result["elastic_recurrence_train_step"] = torch.full(
        (batch_size,), 3, dtype=torch.long, device=exemplar.device
    )
    return result


def snapshot(carry: Any, outputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    tensors = {
        key: outputs[key].detach().cpu()
        for key in ("logits", "q_halt_logits", "q_continue_logits")
    }
    tensors.update(
        {
            "decode_latent": carry.recurrent_state.decode_latent.detach().cpu(),
            "scratchpad_latent": (
                carry.recurrent_state.scratchpad_latent.detach().cpu()
            ),
            "outer_timestep": (
                carry.recurrent_state.outer_timestep.detach().cpu()
            ),
            "mask_fraction": carry.recurrent_state.mask_fraction.detach().cpu(),
            "step_count": carry.step_count.detach().cpu(),
            "is_halted": carry.is_halted.detach().cpu(),
        }
    )
    return tensors


def digest(tensors: Mapping[str, torch.Tensor]) -> str:
    hasher = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        contiguous = tensor.contiguous()
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(contiguous.dtype).encode("ascii"))
        hasher.update(str(tuple(contiguous.shape)).encode("ascii"))
        # PyTorch cannot reinterpret a zero-dimensional scalar as bytes
        # directly when the element sizes differ. Flattening preserves the
        # exact storage order while making scalar and non-scalar states share
        # the same deterministic hashing path.
        hasher.update(contiguous.reshape(-1).view(torch.uint8).numpy().tobytes())
    return hasher.hexdigest()


def assert_exact(
    actual: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
    *,
    label: str,
) -> None:
    if actual.keys() != expected.keys():
        raise AssertionError(f"{label}: tensor keys differ")
    for name, expected_tensor in expected.items():
        actual_tensor = actual[name]
        if not torch.equal(actual_tensor, expected_tensor):
            difference = (
                actual_tensor.to(torch.float32)
                - expected_tensor.to(torch.float32)
            ).abs()
            raise AssertionError(
                f"{label}.{name} is not bitwise equal; "
                f"max_abs={float(difference.max())}"
            )


def forward_once(
    model: Any,
    batch: Mapping[str, Any],
    *,
    training: bool,
    seed: int,
) -> dict[str, torch.Tensor]:
    model.train(training)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        with torch.device("cuda"):
            carry = model.initial_carry(batch)
        carry, _loss, _metrics, outputs, _done = model(
            carry=carry,
            batch=batch,
            return_keys=("logits", "q_halt_logits", "q_continue_logits"),
        )
    if outputs is None:
        raise AssertionError("model returned no outputs")
    return snapshot(carry, outputs)


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("elastic C4 proof requires CUDA")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    dataset = args.data_path / "train" / "dataset.json"
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    os.environ["DISABLE_COMPILE"] = "1"

    baseline = compose_config(args, CONFIGS["elastic_fixed"])
    loader, metadata = create_dataloader(
        baseline,
        split="test",
        rank=0,
        world_size=1,
        epochs_per_iter=1,
        global_batch_size=args.batch_size,
        test_set_mode=True,
    )
    item = next(iter(loader))
    batch = cuda_batch(item[1] if isinstance(item, (tuple, list)) else item)
    del loader

    reference_state: dict[str, torch.Tensor] | None = None
    eval_reference: dict[str, torch.Tensor] | None = None
    train_reference: dict[str, torch.Tensor] | None = None
    report: dict[str, Any] = {
        "schema_version": 1,
        "proof": "real batch, eval fixed C4 and train forced C4 bitwise equality",
        "forced_depth": 4,
        "forced_optimizer_step": 3,
        "arms": {},
    }
    for arm, config_name in CONFIGS.items():
        config = compose_config(args, config_name)
        depths = tuple(
            int(value)
            for value in getattr(config.arch, "elastic_recurrence_depths", ())
        )
        expected_depths = {
            "elastic_fixed": (),
            "elastic_variable": (2, 3, 4, 5, 6),
            "elastic_ilsd": (4,),
            "elastic_variable_ilsd": (2, 3, 4, 5, 6),
        }[arm]
        if depths != expected_depths:
            raise AssertionError(f"{arm}: unexpected elastic depths {depths}")
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model, _optimizers, _lrs, payload = create_model(
            config, metadata, rank=0, world_size=1
        )
        if int(payload["step"]) != 20000:
            raise AssertionError("unexpected source checkpoint step")
        model_state = {
            name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
        }
        if reference_state is None:
            reference_state = model_state
        else:
            assert_exact(model_state, reference_state, label=f"{arm}.state")

        evaluation = forward_once(
            model, batch, training=False, seed=args.seed
        )
        training_batch = elastic_controls(batch, enabled=bool(depths))
        training = forward_once(
            model, training_batch, training=True, seed=args.seed
        )
        if eval_reference is None:
            eval_reference = evaluation
            train_reference = training
        else:
            assert eval_reference is not None and train_reference is not None
            assert_exact(evaluation, eval_reference, label=f"{arm}.eval")
            assert_exact(training, train_reference, label=f"{arm}.train_forced_c4")
        report["arms"][arm] = {
            "config_name": config_name,
            "elastic_depths": list(depths),
            "eval_sha256": digest(evaluation),
            "train_forced_c4_sha256": digest(training),
            "state_sha256": digest(model_state),
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
        }
        del model
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
