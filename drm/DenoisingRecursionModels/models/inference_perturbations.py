"""Inference-only perturbations for recurrent-model trajectory ensembles."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


def _is_recurrent_matrix(name: str, parameter: nn.Parameter) -> bool:
    """Select transformer matrices while excluding embeddings, norms, and heads."""
    return (
        "recurrent_block.layers." in name
        and name.endswith(".weight")
        and parameter.ndim >= 2
        and parameter.is_floating_point()
    )


@torch.no_grad()
def apply_fixed_recurrent_parameter_noise(
    model: nn.Module,
    *,
    relative_std: float,
    seed: int,
) -> dict[str, Any]:
    """Apply one fixed, parameter-relative Gaussian draw for a whole rollout.

    The draw is deliberately made once after checkpoint loading.  It therefore
    remains fixed across every recurrent update in the evaluation, matching the
    episode-consistent parameter-space exploration control rather than injecting
    independent activation noise at each recursion.
    """
    if not math.isfinite(relative_std) or relative_std < 0:
        raise ValueError("relative_std must be finite and nonnegative")
    if seed < 0:
        raise ValueError("seed must be nonnegative")

    selected = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if _is_recurrent_matrix(name, parameter)
    ]
    if relative_std > 0 and not selected:
        raise ValueError("no recurrent transformer matrices matched parameter-noise scope")

    parameter_square_sum = 0.0
    perturbation_square_sum = 0.0
    parameter_count = 0
    tensor_summaries: list[dict[str, Any]] = []
    generators: dict[torch.device, torch.Generator] = {}

    for name, parameter in selected:
        parameter_float = parameter.detach().to(torch.float32)
        tensor_rms = float(parameter_float.square().mean().sqrt().item())
        parameter_square_sum += float(parameter_float.square().sum().item())
        parameter_count += parameter.numel()

        delta_rms = 0.0
        if relative_std > 0 and tensor_rms > 0:
            generator = generators.get(parameter.device)
            if generator is None:
                generator = torch.Generator(device=parameter.device)
                generator.manual_seed(seed)
                generators[parameter.device] = generator
            delta = torch.randn(
                parameter.shape,
                device=parameter.device,
                dtype=torch.float32,
                generator=generator,
            )
            delta.mul_(relative_std * tensor_rms)
            before = parameter.detach().to(torch.float32).clone()
            parameter.add_(delta.to(dtype=parameter.dtype))
            realized_delta = parameter.detach().to(torch.float32) - before
            delta_rms = float(realized_delta.square().mean().sqrt().item())
            perturbation_square_sum += float(
                realized_delta.square().sum().item()
            )

        tensor_summaries.append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "parameter_rms": tensor_rms,
                "perturbation_rms": delta_rms,
            }
        )

    realized_relative_rms = (
        math.sqrt(perturbation_square_sum / parameter_square_sum)
        if parameter_square_sum > 0
        else 0.0
    )
    return {
        "scope": "recurrent_transformer_matrix_weights",
        "requested_relative_std": float(relative_std),
        "seed": int(seed),
        "tensor_count": len(selected),
        "parameter_count": parameter_count,
        "realized_relative_rms": realized_relative_rms,
        "tensors": tensor_summaries,
    }
