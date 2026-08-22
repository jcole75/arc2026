"""Optimizer recipes used by DRM training and controlled TTT sweeps."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import nn


try:
    from adam_atan2 import AdamATan2 as _NativeAdamATan2
except Exception:
    _NativeAdamATan2 = None


class PortableAdamATan2(torch.optim.Optimizer):
    """Pure-PyTorch implementation of the published Adam-atan2 update.

    The PyPI package requires a separately compiled CUDA extension. This
    implementation follows its fused kernel exactly, while using ordinary
    PyTorch tensor operations so the optimizer remains usable on unsupported
    local platforms.
    """

    backend = "portable_torch"

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        *,
        lr: float = 1.0e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 1.0e-2,
    ) -> None:
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1:
            raise ValueError(f"Invalid beta parameters: {betas}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")
        super().__init__(
            params,
            dict(lr=lr, betas=betas, weight_decay=weight_decay),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = float(group["lr"])
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("Adam-atan2 does not support sparse gradients")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )

                state["step"] += 1
                step = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.lerp_(gradient, 1.0 - beta1)
                exp_avg_sq.lerp_(gradient.square(), 1.0 - beta2)

                bias_correction1 = 1.0 - beta1**step
                bias_correction2_sqrt = math.sqrt(1.0 - beta2**step)
                denominator = exp_avg_sq.sqrt().div_(bias_correction2_sqrt)
                update = torch.atan2(exp_avg, denominator)
                parameter.mul_(1.0 - lr * float(group["weight_decay"]))
                parameter.add_(update, alpha=-(lr / bias_correction1))
        return loss


def make_adam_atan2(
    params: Iterable[nn.Parameter],
    *,
    lr: float,
    betas: tuple[float, float],
    weight_decay: float,
) -> torch.optim.Optimizer:
    if _NativeAdamATan2 is not None:
        optimizer = _NativeAdamATan2(
            params,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
        )
        optimizer.backend = "native_cuda"  # type: ignore[attr-defined]
        return optimizer
    return PortableAdamATan2(
        params,
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
    )


_MUON_EXCLUDED_NAME_PARTS = (
    "embed",
    "embedding",
    "lm_head",
    "q_head",
    "adversarial_assistant",
    "observed_innovation_assistant",
    "input_denoiser",
)


def split_muon_parameters(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Separate hidden matrix/conv weights from auxiliary Adam parameters."""
    muon_params: list[nn.Parameter] = []
    auxiliary_params: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        use_muon = (
            parameter.ndim in {2, 4}
            and not any(part in name.lower() for part in _MUON_EXCLUDED_NAME_PARTS)
        )
        (muon_params if use_muon else auxiliary_params).append(parameter)
    if not muon_params:
        raise ValueError("Muon requested but DRM has no eligible hidden weights")
    return muon_params, auxiliary_params


def make_muon_with_aux_adam(
    model: nn.Module,
    *,
    adam_lr: float,
    muon_lr: float,
    betas: tuple[float, float],
    weight_decay: float,
    momentum: float,
) -> torch.optim.Optimizer:
    try:
        from muon import (
            SingleDeviceMuonWithAuxAdam,
            adam_update,
            muon_update,
        )
    except Exception as exc:
        raise ImportError(
            "Muon requires repository-local dependency muon-optimizer==0.1.0"
        ) from exc

    muon_params, auxiliary_params = split_muon_parameters(model)
    groups = [
        {
            "params": auxiliary_params,
            "lr": adam_lr,
            "betas": betas,
            "eps": 1.0e-10,
            "weight_decay": weight_decay,
            "use_muon": False,
        },
        {
            "params": muon_params,
            "lr": muon_lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "use_muon": True,
        },
    ]
    class _DRMSingleDeviceMuonWithAuxAdam(SingleDeviceMuonWithAuxAdam):
        """Muon 0.1.0 wrapper that permits legitimately inactive DRM heads."""

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                if group["use_muon"]:
                    for parameter in group["params"]:
                        if parameter.grad is None:
                            continue
                        state = self.state[parameter]
                        if not state:
                            state["momentum_buffer"] = torch.zeros_like(parameter)
                        update = muon_update(
                            parameter.grad,
                            state["momentum_buffer"],
                            beta=group["momentum"],
                        )
                        if update.shape != parameter.shape:
                            update = update.reshape_as(parameter)
                        parameter.mul_(
                            1 - group["lr"] * group["weight_decay"]
                        )
                        parameter.add_(update, alpha=-group["lr"])
                else:
                    for parameter in group["params"]:
                        if parameter.grad is None:
                            continue
                        state = self.state[parameter]
                        if not state:
                            state["exp_avg"] = torch.zeros_like(parameter)
                            state["exp_avg_sq"] = torch.zeros_like(parameter)
                            state["step"] = 0
                        state["step"] += 1
                        update = adam_update(
                            parameter.grad,
                            state["exp_avg"],
                            state["exp_avg_sq"],
                            state["step"],
                            group["betas"],
                            group["eps"],
                        )
                        parameter.mul_(
                            1 - group["lr"] * group["weight_decay"]
                        )
                        parameter.add_(update, alpha=-group["lr"])
            return loss

    optimizer = _DRMSingleDeviceMuonWithAuxAdam(groups)
    optimizer.backend = "muon_optimizer_0.1.0"  # type: ignore[attr-defined]
    for group in optimizer.param_groups:
        group["_drm_lr_scale"] = (
            muon_lr / adam_lr if group["use_muon"] else 1.0
        )
    return optimizer


def make_dense_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str,
    lr: float,
    betas: tuple[float, float],
    weight_decay: float,
    muon_lr: float,
    muon_momentum: float,
) -> torch.optim.Optimizer:
    normalized = optimizer_name.strip().lower().replace("-", "_")
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise ValueError("DRM has no trainable dense parameters")
    if normalized == "adamw":
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
        )
        optimizer.backend = "torch_adamw"  # type: ignore[attr-defined]
        return optimizer
    if normalized in {"adam_atan2", "adamatan2"}:
        return make_adam_atan2(
            trainable_parameters,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
        )
    if normalized == "muon":
        return make_muon_with_aux_adam(
            model,
            adam_lr=lr,
            muon_lr=muon_lr,
            betas=betas,
            weight_decay=weight_decay,
            momentum=muon_momentum,
        )
    raise ValueError(
        f"Unknown optimizer {optimizer_name!r}; expected adamw, adam_atan2, or muon"
    )
