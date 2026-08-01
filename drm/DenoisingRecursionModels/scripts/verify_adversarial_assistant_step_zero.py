#!/usr/bin/env python3
"""CUDA bitwise step-zero proof for every AAR arm.

The test is deliberately evaluation-mode: training-only attacks must be off,
while every zero-gated assistant/innovation path is still exercised.
"""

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
    "shared_edit": "cfg_local_arc1_easy_support_w1024_c4_aar_shared_edit_halt_detached_eval",
    "assistant_only": "cfg_local_arc1_easy_support_w1024_c4_aar_assistant_only_edit_halt_detached_eval",
    "attack_only": "cfg_local_arc1_easy_support_w1024_c4_aar_attack_only_edit_halt_detached_eval",
    "aar": "cfg_local_arc1_easy_support_w1024_c4_aar_edit_halt_detached_eval",
    "innovation_assistant": "cfg_local_arc1_easy_support_w1024_c4_innovation_assistant_edit_halt_detached_eval",
    "reconstruction_only": "cfg_local_arc1_easy_support_w1024_c4_reconstruction_only_edit_halt_detached_eval",
}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=8675309)
    parser.add_argument("--config-dir", type=Path, default=Path(__file__).resolve().parents[1] / "configs")
    return parser.parse_args()


def _compose(args: argparse.Namespace, name: str):
    with initialize_config_dir(config_dir=str(args.config_dir.resolve()), version_base=None):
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


def _cuda(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value.cuda() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def _tensors(carry: Any, outputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result = {key: outputs[key].detach().cpu() for key in ("logits", "q_halt_logits", "q_continue_logits")}
    result.update({
        "decode_latent": carry.recurrent_state.decode_latent.detach().cpu(),
        "scratchpad_latent": carry.recurrent_state.scratchpad_latent.detach().cpu(),
        "step_count": carry.step_count.detach().cpu(),
        "is_halted": carry.is_halted.detach().cpu(),
    })
    return result


def _train_batch(
    batch: Mapping[str, Any], config: Any, arm: str
) -> dict[str, Any]:
    """Supply the required deterministic attack controls at warmup step zero."""
    result = dict(batch)
    if arm in {"attack_only", "aar"}:
        batch_size = next(
            value.shape[0] for value in batch.values() if isinstance(value, torch.Tensor)
        )
        device = next(
            value.device for value in batch.values() if isinstance(value, torch.Tensor)
        )
        result["adversarial_assistant_attack_uniforms"] = torch.zeros(
            (batch_size, int(config.arch.L_cycles)), device=device
        )
        result["adversarial_assistant_train_step"] = torch.zeros(
            (batch_size,), dtype=torch.long, device=device
        )
    return result


def _digest(tensors: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        digest.update(name.encode())
        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main() -> int:
    args = _args()
    if not torch.cuda.is_available():
        raise RuntimeError("AAR step-zero proof requires CUDA")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    os.environ["DISABLE_COMPILE"] = "1"
    base = _compose(args, CONFIGS["shared_edit"])
    loader, metadata = create_dataloader(base, split="test", rank=0, world_size=1, epochs_per_iter=1, global_batch_size=args.batch_size, test_set_mode=True)
    item = next(iter(loader)); batch = _cuda(item[1] if isinstance(item, (tuple, list)) else item)
    del loader
    reference: dict[str, torch.Tensor] | None = None
    train_reference: dict[str, torch.Tensor] | None = None
    report: dict[str, Any] = {"schema_version": 1, "arms": {}}
    for arm, config_name in CONFIGS.items():
        config = _compose(args, config_name)
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        model, _optimizers, _lrs, payload = create_model(config, metadata, rank=0, world_size=1)
        if int(payload["step"]) != 20000:
            raise AssertionError("unexpected AAR source checkpoint step")
        model.eval()
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        with torch.no_grad():
            with torch.device("cuda"):
                carry = model.initial_carry(batch)
            carry, _loss, _metrics, outputs, _done = model(carry=carry, batch=batch, return_keys=("logits", "q_halt_logits", "q_continue_logits"))
        if outputs is None:
            raise AssertionError(f"{arm} returned no outputs")
        tensors = _tensors(carry, outputs)
        if reference is None:
            reference = tensors
        else:
            for key, expected in reference.items():
                if not torch.equal(tensors[key], expected):
                    raise AssertionError(f"{arm} step-zero mismatch for {key}")
        # At train step zero the attack warmup multiplier is exactly zero. This
        # verifies that the required deterministic train-only controls do not
        # make a nominally zero-gated branch diverge before learning starts.
        model.train()
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        train_batch = _train_batch(batch, config, arm)
        with torch.enable_grad():
            with torch.device("cuda"):
                train_carry = model.initial_carry(train_batch)
            train_carry, _loss, _metrics, train_outputs, _done = model(
                carry=train_carry,
                batch=train_batch,
                return_keys=("logits", "q_halt_logits", "q_continue_logits"),
            )
        if train_outputs is None:
            raise AssertionError(f"{arm} returned no train-path outputs")
        train_tensors = _tensors(train_carry, train_outputs)
        if train_reference is None:
            train_reference = train_tensors
        else:
            for key, expected in train_reference.items():
                if not torch.equal(train_tensors[key], expected):
                    raise AssertionError(f"{arm} train step-zero mismatch for {key}")
        report["arms"][arm] = {
            "config_name": config_name,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "output_and_carry_sha256": _digest(tensors),
            "train_warmup_output_and_carry_sha256": _digest(train_tensors),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
