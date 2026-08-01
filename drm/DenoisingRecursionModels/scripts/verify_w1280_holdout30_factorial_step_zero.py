#!/usr/bin/env python3
"""Real-batch step-zero proof for the width-1280 holdout30 factorial."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch

from pretrain import create_dataloader, create_model, load_synced_config


CONFIGS = {
    "control": "cfg_full_ttt_airv_support_w1280_c4_elastic_edit_arc2_holdout30_eval",
    "weight001": "cfg_full_ttt_airv_support_w1280_c4_elastic_edit_weight001_arc2_holdout30_eval",
    "attack": "cfg_full_ttt_airv_support_w1280_c4_elastic_edit_attack_arc2_holdout30_eval",
    "attack_weight001": "cfg_full_ttt_airv_support_w1280_c4_elastic_edit_attack_weight001_arc2_holdout30_eval",
}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=575000)
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs",
    )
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


def _cuda_batch(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value.cuda(non_blocking=False) if isinstance(value, torch.Tensor) else value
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


def _assert_equal(actual: Mapping[str, torch.Tensor], expected: Mapping[str, torch.Tensor], label: str) -> None:
    if actual.keys() != expected.keys():
        raise AssertionError(f"{label}: keys differ")
    for name in actual:
        if not torch.equal(actual[name], expected[name]):
            delta = (actual[name].float() - expected[name].float()).abs().max()
            raise AssertionError(f"{label}.{name}: not bitwise equal, max_abs={float(delta)}")


def main() -> int:
    args = _args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ["DISABLE_COMPILE"] = "1"

    base_config = _compose(args, CONFIGS["control"])
    loader, metadata = create_dataloader(
        base_config,
        split="test",
        rank=0,
        world_size=1,
        epochs_per_iter=1,
        global_batch_size=args.batch_size,
        test_set_mode=True,
    )
    item = next(iter(loader))
    batch = _cuda_batch(item[1] if isinstance(item, (tuple, list)) else item)
    del loader

    reference_output = None
    reference_pretrained = None
    report: dict[str, Any] = {
        "schema_version": 1,
        "proof": "real ARC2 holdout30 batch; clean step-zero eval bitwise equality",
        "source_checkpoint": str(args.checkpoint.resolve()),
        "source_step": 575000,
        "arms": {},
    }
    for arm, config_name in CONFIGS.items():
        config = _compose(args, config_name)
        arch = config.arch
        if tuple(int(x) for x in arch.elastic_recurrence_depths) != (2, 3, 4, 5, 6):
            raise AssertionError(f"{arm}: invalid elastic schedule")
        if int(arch.hidden_size) != 1280 or not bool(arch.dense_edit_logit_prior):
            raise AssertionError(f"{arm}: invalid width/edit contract")
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model, _optimizers, _lrs, payload = create_model(config, metadata, rank=0, world_size=1)
        if int(payload["step"]) != 575000:
            raise AssertionError(f"unexpected source step {payload['step']}")
        state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
        pretrained = {
            name: value for name, value in state.items()
            if "adversarial_assistant." not in name
        }
        if reference_pretrained is None:
            reference_pretrained = pretrained
        else:
            _assert_equal(pretrained, reference_pretrained, f"{arm}.pretrained_state")
        output = _snapshot(model, batch, args.seed)
        if reference_output is None:
            reference_output = output
        else:
            _assert_equal(output, reference_output, f"{arm}.clean_eval")
        report["arms"][arm] = {
            "config_name": config_name,
            "clean_eval_sha256": _digest(output),
            "pretrained_state_sha256": _digest(pretrained),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "attack_mode": str(
                OmegaConf.select(
                    arch, "adversarial_assistant_mode", default="none"
                )
            ),
            "weight_noise_relative_std": float(
                OmegaConf.select(
                    arch,
                    "training_recurrent_weight_noise_relative_std",
                    default=0.0,
                )
            ),
        }
        del model
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
