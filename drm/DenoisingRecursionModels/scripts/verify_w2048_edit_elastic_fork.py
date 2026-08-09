#!/usr/bin/env python3
"""Prove a width-2048 edit/elastic fork is function and optimizer compatible."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

from hydra import compose, initialize_config_dir
import torch

# Direct script execution puts only scripts/ on sys.path.  Pin the staged
# repository root before importing the training API used by the fork proof.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pretrain import (
    _load_optimizer_state,
    create_dataloader,
    create_model,
    load_synced_config,
)


CONTROL_CONFIG = "cfg_pretrain_support_idfree_w2048_c4_long_lr3e5_halt_detached"
CANDIDATE_CONFIG = (
    "cfg_pretrain_support_idfree_w2048_c4_long_lr3e5_"
    "halt_detached_edit_elastic_anchored"
)
ANCHORED_SCHEDULE = (4, 2, 4, 3, 4, 5, 4, 6, 4, 4)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, action="append", required=True)
    parser.add_argument("--source-step", type=int, default=900_000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=900_000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=ROOT_DIR / "configs",
    )
    return parser.parse_args()


def _compose(args: argparse.Namespace, config_name: str):
    paths = ",".join(str(path.resolve()) for path in args.data_path)
    with initialize_config_dir(
        config_dir=str(args.config_dir.resolve()),
        version_base=None,
    ):
        raw = compose(
            config_name=config_name,
            overrides=[
                f"data_paths=[{paths}]",
                "data_sampling_weights=[0.80,0.15,0.05]",
                f"data_seed_offset={args.source_step}",
                f"global_batch_size={args.batch_size}",
                f"load_checkpoint={args.checkpoint.resolve()}",
                "++disable_compile=true",
                "run_name=null",
                "checkpoint_path=null",
            ],
        )
    return load_synced_config(raw, rank=0, world_size=1)


def _cuda_batch(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value.cuda(non_blocking=False)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def _snapshot(model: Any, batch: Mapping[str, Any], seed: int) -> dict[str, torch.Tensor]:
    model.eval()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        with torch.device("cuda"):
            carry = model.initial_carry(batch)
        carry, _loss, _metrics, outputs, _done = model(
            carry=carry,
            batch=batch,
            return_keys=("logits", "q_halt_logits", "q_continue_logits"),
        )
    if outputs is None:
        raise AssertionError("model returned no outputs")
    return {
        "logits": outputs["logits"].detach().cpu(),
        "q_halt_logits": outputs["q_halt_logits"].detach().cpu(),
        "q_continue_logits": outputs["q_continue_logits"].detach().cpu(),
        "decode_latent": carry.recurrent_state.decode_latent.detach().cpu(),
        "scratchpad_latent": carry.recurrent_state.scratchpad_latent.detach().cpu(),
    }


def _digest(tensors: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        value = tensor.contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _assert_equal(
    actual: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
    label: str,
) -> None:
    if actual.keys() != expected.keys():
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        raise AssertionError(f"{label}: key mismatch missing={missing} extra={extra}")
    for name in actual:
        if not torch.equal(actual[name], expected[name]):
            delta = (actual[name].float() - expected[name].float()).abs().max()
            raise AssertionError(
                f"{label}.{name}: not bitwise equal, max_abs={float(delta)}"
            )


def _model_without_edit_prior(model: Any) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if "support_edit_logit_prior." not in name
    }


def main() -> int:
    args = _args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ["DISABLE_COMPILE"] = "1"

    control_config = _compose(args, CONTROL_CONFIG)
    loader, metadata = create_dataloader(
        control_config,
        split="train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.batch_size,
    )
    item = next(iter(loader))
    batch = _cuda_batch(item[1] if isinstance(item, (tuple, list)) else item)
    del loader

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    control, _control_optimizers, _lrs, control_payload = create_model(
        control_config,
        metadata,
        rank=0,
        world_size=1,
    )
    if int(control_payload["step"]) != args.source_step:
        raise AssertionError("control source step mismatch")
    control_state = _model_without_edit_prior(control)
    control_output = _snapshot(control, batch, args.seed)
    del control, _control_optimizers, control_payload
    torch.cuda.empty_cache()

    candidate_config = _compose(args, CANDIDATE_CONFIG)
    schedule = tuple(int(x) for x in candidate_config.arch.elastic_recurrence_schedule)
    if schedule != ANCHORED_SCHEDULE or sum(schedule) != 40:
        raise AssertionError(f"invalid anchored schedule: {schedule}")
    if tuple(candidate_config.arch.elastic_recurrence_depths) != (2, 3, 4, 5, 6):
        raise AssertionError("invalid candidate elastic depth set")
    if not bool(candidate_config.arch.dense_edit_logit_prior):
        raise AssertionError("candidate edit prior is disabled")
    if candidate_config.arch.dense_edit_logit_prior_mode != "observed_only_neutral":
        raise AssertionError("candidate edit prior mode mismatch")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    candidate, candidate_optimizers, _lrs, candidate_payload = create_model(
        candidate_config,
        metadata,
        rank=0,
        world_size=1,
    )
    if int(candidate_payload["step"]) != args.source_step:
        raise AssertionError("candidate source step mismatch")
    candidate_state = _model_without_edit_prior(candidate)
    _assert_equal(candidate_state, control_state, "pretrained_state")
    candidate_output = _snapshot(candidate, batch, args.seed)
    _assert_equal(candidate_output, control_output, "clean_fixed_c4")

    if len(candidate_optimizers) != 1:
        raise AssertionError("expected one dense optimizer")
    source_optimizer = candidate_payload["optimizer_state_dicts"][0]
    saved_count = sum(
        len(group["params"]) for group in source_optimizer["param_groups"]
    )
    _load_optimizer_state(
        candidate_optimizers[0],
        source_optimizer,
        allow_appended_params=True,
    )
    restored = candidate_optimizers[0].state_dict()
    current_count = sum(len(group["params"]) for group in restored["param_groups"])
    if current_count - saved_count != 2:
        raise AssertionError(
            f"expected two appended edit-gate params, got {current_count - saved_count}"
        )
    if len(restored["state"]) != len(source_optimizer["state"]):
        raise AssertionError("new parameters unexpectedly received optimizer buffers")

    report = {
        "schema_version": 1,
        "proof": (
            "real mixed-pretraining batch; candidate fixed-C4 output and all "
            "pretrained tensors are bitwise equal to control"
        ),
        "source_checkpoint": str(args.checkpoint.resolve()),
        "source_step": args.source_step,
        "control_config": CONTROL_CONFIG,
        "candidate_config": CANDIDATE_CONFIG,
        "elastic_schedule": list(schedule),
        "elastic_schedule_mean": sum(schedule) / len(schedule),
        "clean_fixed_c4_sha256": _digest(candidate_output),
        "pretrained_state_sha256": _digest(candidate_state),
        "source_optimizer_parameter_count": saved_count,
        "candidate_optimizer_parameter_count": current_count,
        "appended_optimizer_parameters": current_count - saved_count,
        "restored_optimizer_state_entries": len(restored["state"]),
        "candidate_parameter_count": sum(p.numel() for p in candidate.parameters()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
