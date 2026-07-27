"""Portable PyTorch implementation of the Adam-atan2 update.

The optional ``adam-atan2`` package ships a CUDA extension tied to the build's
Python, Torch, and CUDA versions. Kaggle images change those versions often,
so the DRM submission path falls back to this implementation when the fused
extension cannot be imported. State names and update equations match v0.0.3.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.optimizer import ParamsT


class AdamATan2Fallback(Optimizer):
    """Unfused Adam-atan2 with decoupled weight decay."""

    def __init__(
        self,
        params: ParamsT,
        lr: float | Tensor = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 1e-2,
    ) -> None:
        if isinstance(lr, Tensor):
            if lr.numel() != 1:
                raise ValueError("Tensor learning rate must be scalar")
            lr_value = float(lr.item())
        else:
            lr_value = float(lr)
        if lr_value < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1:
            raise ValueError(f"Invalid beta parameters: {betas}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        super().__init__(
            params,
            dict(lr=lr, betas=betas, weight_decay=weight_decay),
        )

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            learning_rate = group["lr"]
            if isinstance(learning_rate, Tensor):
                learning_rate = float(learning_rate.item())
            learning_rate = float(learning_rate)
            beta1, beta2 = group["betas"]
            weight_decay = float(group["weight_decay"])
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("AdamATan2 does not support sparse gradients")
                state = self.state[parameter]
                if not state:
                    # A host integer avoids synchronizing CUDA once per
                    # parameter merely to compute scalar bias corrections.
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                saved_step = state["step"]
                if isinstance(saved_step, Tensor):
                    # Compatibility with optimizer states written by the
                    # optional fused package. This conversion is paid only on
                    # the first step after loading such a state.
                    saved_step = int(saved_step.detach().cpu().item())
                step_value = int(saved_step) + 1
                state["step"] = step_value
                bias_correction1 = 1.0 - beta1**step_value
                bias_correction2_sqrt = (1.0 - beta2**step_value) ** 0.5

                parameter.mul_(1.0 - learning_rate * weight_decay)
                exp_avg.lerp_(gradient, 1.0 - beta1)
                exp_avg_sq.lerp_(gradient.square(), 1.0 - beta2)
                denominator = exp_avg_sq.sqrt().div_(bias_correction2_sqrt)
                update = torch.atan2(exp_avg, denominator)
                parameter.add_(update, alpha=-(learning_rate / bias_correction1))

        return loss
