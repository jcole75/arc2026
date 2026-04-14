"""Loss utilities (Tversky and Focal Tversky).

The implementations follow the definitions from *Focal Tversky Loss Function
for Image Segmentation* (Abraham & Khan, 2019). They work for binary masks
(`B x 1 x ...`) and multi-class segmentations (`B x C x ...` or integer class
maps). Predictions are expected to be probabilities; set `from_logits=True` to
apply the appropriate activation internally.
"""

from __future__ import annotations

import torch
import torch.nn as nn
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


def token_ce_loss(logits, labels, label_smoothing: float = 0.0):
    vocab_size = logits.size(-1)
    criterion = nn.CrossEntropyLoss(
        ignore_index=-100,
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    return criterion(logits.view(-1, vocab_size), labels.view(-1)).view_as(labels)


def token_focal_loss(logits, labels, gamma: float = 2.0, alpha: float | None = 0.25):
    batch_size, seq_len, vocab_size = logits.shape
    log_probs = F.log_softmax(logits, dim=-1)
    labels_clamped = labels.clamp(min=0)
    gathered = log_probs.view(-1, vocab_size).gather(1, labels_clamped.view(-1, 1)).view(batch_size, seq_len)
    ignored = labels.eq(-100)
    gathered = gathered.masked_fill(ignored, 0.0)
    pt = gathered.exp().clamp(min=1e-8, max=1.0)
    modulation = (1.0 - pt) ** float(gamma)
    if alpha is not None:
        modulation = modulation * float(alpha)
    return (-modulation * gathered).masked_fill(ignored, 0.0)


def token_poly_focal_loss(
    logits,
    labels,
    gamma: float = 2.0,
    alpha: float | None = 0.25,
    poly_epsilon: float = 1.0,
    poly_degree: int = 1,
    eps: float = 1e-8,
):
    batch_size, seq_len, vocab_size = logits.shape
    log_probs = F.log_softmax(logits, dim=-1)
    labels_clamped = labels.clamp(min=0)
    valid = labels.ne(-100)

    log_pt = log_probs.view(-1, vocab_size).gather(1, labels_clamped.view(-1, 1)).view(batch_size, seq_len)
    log_pt = log_pt.masked_fill(~valid, 0.0)
    pt = log_pt.exp().clamp(min=eps, max=1.0)

    focal_weight = torch.pow(1.0 - pt, float(gamma))
    if alpha is not None:
        focal_weight = focal_weight * float(alpha)
    focal_term = -focal_weight * log_pt

    poly_term = torch.zeros_like(focal_term)
    if float(poly_epsilon) > 0.0 and int(poly_degree) >= 1:
        one_minus_pt = 1.0 - pt
        for degree in range(1, int(poly_degree) + 1):
            poly_term = poly_term + torch.pow(one_minus_pt, degree)
        poly_term = float(poly_epsilon) * poly_term

    return (focal_term + poly_term).masked_fill(~valid, 0.0)


def token_loss_weights(labels, proc_or_tok=None, eos_weight: float = 1.0, pos_scheme: str = "none", pos_max: float = 1.0):
    with torch.no_grad():
        device = labels.device
        batch_size, seq_len = labels.shape
        weights = torch.ones((batch_size, seq_len), device=device)
        ignored = labels.eq(-100)
        weights = weights.masked_fill(ignored, 0.0)
        if pos_scheme != "none" and pos_max and pos_max > 1.0:
            valid = labels.ne(-100)
            lengths = valid.sum(1).clamp(min=1)
            positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
            norm = (lengths - 1).clamp(min=1).unsqueeze(1).expand_as(positions)
            frac = (positions / norm).clamp(0, 1)
            pos_weights = (
                (1.0 + (float(pos_max) - 1.0) * frac)
                if pos_scheme == "linear"
                else (float(pos_max) ** frac if pos_scheme == "exp" else 1.0)
            )
            weights = torch.where(valid, weights * pos_weights, weights)
        eos_id = getattr(proc_or_tok, "eos_token_id", None)
        if eos_weight and eos_weight != 1.0 and eos_id is not None:
            weights = torch.where(labels.eq(eos_id), weights * float(eos_weight), weights)
        return weights


def scaled_focal_gamma(
    *,
    focal_gamma: float = 2.0,
    focal_gamma_scaling_enabled: bool = False,
    focal_gamma_start: float = 2.0,
    focal_gamma_end: float = 2.0,
    initial_lr: float | None = None,
    current_lr: float | None = None,
) -> float:
    if not focal_gamma_scaling_enabled:
        return float(focal_gamma)
    if initial_lr is None or current_lr is None:
        return float(focal_gamma)
    initial_lr_value = float(initial_lr)
    if initial_lr_value == 0.0:
        return float(focal_gamma)
    lr_ratio = float(current_lr) / initial_lr_value
    return float(focal_gamma_start) + (float(focal_gamma_end) - float(focal_gamma_start)) * lr_ratio


def compute_seq2seq_loss(
    logits,
    labels,
    *,
    loss_variant: str = "standard",
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
    focal_alpha: float | None = 0.25,
    focal_gamma_scaling_enabled: bool = False,
    focal_gamma_start: float = 2.0,
    focal_gamma_end: float = 2.0,
    focal_dice_weight: float = 0.0,
    poly_epsilon: float = 0.0,
    poly_degree: int = 1,
    eos_weight: float = 1.0,
    position_weight_scheme: str = "none",
    position_weight_max: float = 1.0,
    proc_or_tok=None,
    initial_lr: float | None = None,
    current_lr: float | None = None,
):
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite logits encountered during seq2seq loss computation.")

    variant = str(loss_variant or "standard").lower()
    gamma = scaled_focal_gamma(
        focal_gamma=focal_gamma,
        focal_gamma_scaling_enabled=focal_gamma_scaling_enabled,
        focal_gamma_start=focal_gamma_start,
        focal_gamma_end=focal_gamma_end,
        initial_lr=initial_lr,
        current_lr=current_lr,
    )
    if variant == "poly_focal":
        per_token = token_poly_focal_loss(
            logits,
            labels,
            gamma=gamma,
            alpha=focal_alpha,
            poly_epsilon=poly_epsilon,
            poly_degree=poly_degree,
        )
    elif variant == "focal":
        per_token = token_focal_loss(logits, labels, gamma=gamma, alpha=focal_alpha)
    else:
        per_token = token_ce_loss(logits, labels, label_smoothing=label_smoothing)
    if not torch.isfinite(per_token).all():
        raise FloatingPointError("Non-finite per-token loss encountered during seq2seq loss computation.")

    weights = token_loss_weights(
        labels,
        proc_or_tok,
        eos_weight=eos_weight,
        pos_scheme=position_weight_scheme,
        pos_max=position_weight_max,
    )
    loss = (per_token * weights).sum() / torch.clamp(weights.sum(), min=1.0)
    if not torch.isfinite(loss).all():
        raise FloatingPointError("Non-finite loss encountered during seq2seq loss computation.")

    if variant in {"focal", "poly_focal"} and float(focal_dice_weight) > 0.0:
        log_probs = F.log_softmax(logits, dim=-1)
        pt = log_probs.exp().view(-1, logits.size(-1)).gather(1, labels.clamp(min=0).view(-1, 1)).view_as(labels)
        pt = pt.masked_fill(labels.eq(-100), 0.0)
        valid = labels.ne(-100)
        intersection = pt.sum()
        union = pt.sum() + valid.sum()
        dice = 1.0 - (2.0 * intersection + 1.0) / (union + 1.0 + 1e-6)
        loss = loss + float(focal_dice_weight) * dice

    return loss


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
