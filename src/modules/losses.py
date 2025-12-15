"""Loss utilities (Tversky and Focal Tversky).

The implementations follow the definitions from *Focal Tversky Loss Function
for Image Segmentation* (Abraham & Khan, 2019). They work for binary masks
(`B x 1 x ...`) and multi-class segmentations (`B x C x ...` or integer class
maps). Predictions are expected to be probabilities; set `from_logits=True` to
apply the appropriate activation internally.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _flatten_binary(y_true: torch.Tensor, y_pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten binary targets/predictions to (B, N)."""
    return y_true.contiguous().view(y_true.size(0), -1), y_pred.contiguous().view(y_pred.size(0), -1)


def tversky_index(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    alpha: float = 0.7,
    beta: float = 0.3,
    eps: float = 1e-6,
    from_logits: bool = False,
) -> torch.Tensor:
    """Compute the Tversky index for binary segmentation (per batch element).

    Args:
        y_true: Binary ground truth of shape (B, 1, ...).
        y_pred: Predicted probabilities of shape (B, 1, ...). If `from_logits`
            is True, a sigmoid is applied first.
        alpha: Weight for false positives.
        beta: Weight for false negatives.
        eps: Numerical stability constant.
        from_logits: Whether to apply sigmoid to `y_pred`.
    """
    if from_logits:
        y_pred = torch.sigmoid(y_pred)
    y_true_f, y_pred_f = _flatten_binary(y_true, y_pred)
    tp = (y_pred_f * y_true_f).sum(dim=1)
    fp = (y_pred_f * (1.0 - y_true_f)).sum(dim=1)
    fn = ((1.0 - y_pred_f) * y_true_f).sum(dim=1)
    return (tp + eps) / (tp + alpha * fp + beta * fn + eps)


def tversky_loss(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    alpha: float = 0.7,
    beta: float = 0.3,
    eps: float = 1e-6,
    from_logits: bool = False,
) -> torch.Tensor:
    """Binary Tversky loss: (1 - TI) averaged over the batch."""
    ti = tversky_index(y_true, y_pred, alpha=alpha, beta=beta, eps=eps, from_logits=from_logits)
    return (1.0 - ti).mean()


def focal_tversky_loss(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    alpha: float = 0.7,
    beta: float = 0.3,
    gamma: float = 4.0 / 3.0,
    eps: float = 1e-6,
    from_logits: bool = False,
) -> torch.Tensor:
    """Focal Tversky loss: (1 - TI) ** (1 / gamma) averaged over the batch."""
    ti = tversky_index(y_true, y_pred, alpha=alpha, beta=beta, eps=eps, from_logits=from_logits)
    return torch.pow(1.0 - ti, 1.0 / gamma).mean()


def tversky_index_multiclass(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    alpha: float = 0.7,
    beta: float = 0.3,
    eps: float = 1e-6,
    from_logits: bool = False,
) -> torch.Tensor:
    """Tversky index for multi-class segmentation (returns B x C tensor).

    Args:
        y_true: Either integer class map (B, H, W) or one-hot tensor (B, C, H, W).
        y_pred: Probabilities (B, C, H, W). If `from_logits`, softmax is applied.
    """
    if from_logits:
        y_pred = F.softmax(y_pred, dim=1)
    if y_true.dim() == 3:  # integer mask -> one-hot
        y_true = F.one_hot(y_true.long(), num_classes=y_pred.size(1)).permute(0, 3, 1, 2).float()
    else:
        y_true = y_true.float()
    y_true_f = y_true.contiguous().view(y_true.size(0), y_true.size(1), -1)
    y_pred_f = y_pred.contiguous().view(y_pred.size(0), y_pred.size(1), -1)
    tp = (y_pred_f * y_true_f).sum(dim=2)
    fp = (y_pred_f * (1.0 - y_true_f)).sum(dim=2)
    fn = ((1.0 - y_pred_f) * y_true_f).sum(dim=2)
    return (tp + eps) / (tp + alpha * fp + beta * fn + eps)


def tversky_loss_multiclass(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    alpha: float = 0.7,
    beta: float = 0.3,
    eps: float = 1e-6,
    from_logits: bool = False,
) -> torch.Tensor:
    """Multi-class Tversky loss averaged over batch and classes."""
    ti = tversky_index_multiclass(y_true, y_pred, alpha=alpha, beta=beta, eps=eps, from_logits=from_logits)
    return (1.0 - ti).mean()


def focal_tversky_loss_multiclass(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    alpha: float = 0.7,
    beta: float = 0.3,
    gamma: float = 4.0 / 3.0,
    eps: float = 1e-6,
    from_logits: bool = False,
) -> torch.Tensor:
    """Multi-class Focal Tversky loss averaged over batch and classes."""
    ti = tversky_index_multiclass(y_true, y_pred, alpha=alpha, beta=beta, eps=eps, from_logits=from_logits)
    return torch.pow(1.0 - ti, 1.0 / gamma).mean()


class GradientHarmonizer(torch.nn.Module):
    """GHM helper: tracks gradient density per bin with EMA and returns weights."""

    def __init__(self, bins: int = 30, momentum: float = 0.75, eps: float = 1e-6):
        super().__init__()
        self.bins = bins
        self.momentum = momentum
        self.eps = eps
        self.register_buffer("bin_ema", torch.zeros(bins))

    @torch.no_grad()
    def _update_ema(self, bin_counts: torch.Tensor):
        if self.bin_ema.sum() == 0:
            self.bin_ema.copy_(bin_counts)
        else:
            self.bin_ema.mul_(self.momentum).add_(bin_counts * (1.0 - self.momentum))

    def forward(self, grad_norm: torch.Tensor) -> torch.Tensor:
        g = grad_norm.detach().clamp(0.0, 1.0 - 1e-12)
        if self.bin_ema.device != g.device:
            self.bin_ema = self.bin_ema.to(g.device)
        flat_g = g.view(-1)
        bin_idx = (flat_g * self.bins).long().clamp_(0, self.bins - 1)
        counts = torch.bincount(bin_idx, minlength=self.bins).float()
        self._update_ema(counts)
        N = flat_g.numel()
        M = float(self.bins)
        ema_per_example = self.bin_ema[bin_idx] + self.eps
        gd_hat = ema_per_example * M
        beta = N / gd_hat
        beta = beta / (beta.mean() + self.eps)
        return beta.view_as(g)


class GHMC_Loss(torch.nn.Module):
    """Gradient Harmonized Mechanism for binary/multi-label classification."""

    def __init__(self, bins: int = 30, momentum: float = 0.75, eps: float = 1e-6):
        super().__init__()
        self.harmonizer = GradientHarmonizer(bins=bins, momentum=momentum, eps=eps)
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_raw = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        with torch.no_grad():
            p = torch.sigmoid(logits)
            g = torch.abs(p - targets)
            weights = self.harmonizer(g)
        weighted = loss_raw * weights
        return weighted.sum() / (weights.sum() + self.eps)
