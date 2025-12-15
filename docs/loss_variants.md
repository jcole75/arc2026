# Loss Variants for High-Precision Outputs

## Overview
- Training supports alternative token-level losses aimed at improving precise, exact outputs (e.g., grid strings).
- Variants are available for both seq2seq and causal-LM models. Prompts are unchanged (makeprompt); only the loss changes.

## Available Variants

### standard (default)
Token-wise negative log likelihood with optional label smoothing (`label_smoothing`).
- Base loss: `L = -∑_t log p(y_t | y_<t, x)` averaged over non-padding positions; padding is masked before any weighting.
- Label smoothing of strength `ε = label_smoothing` redistributes `ε/(V-1)` probability mass to each other vocabulary item, preventing infinite gradients when the model is already confident. At `ε = 0.05` and vocabulary `V`, the correct token keeps 95% probability mass.
- Smoothing is applied before any EOS or positional re-weighting so the total contribution of each position remains controlled.

### focal
Focal cross-entropy emphasizing hard tokens (Lin et al., 2017).
- Each token contributes `L_t = -(α_t)(1 - p_t)^γ log(p_t)` with `p_t = p(y_t | y_<t, x)`.
- `focal_gamma` (`γ`, default 2.0) controls how aggressively easy tokens are down-weighted; `γ = 0` reduces to standard cross-entropy.
- `focal_alpha` (`α_t`, default 0.25) scales the contribution of the gold token before the focal term; set to `None` to disable class weighting and keep the per-token learning rate unchanged.
- `focal_gamma_scaling_enabled` (bool, default False) enables linear interpolation of `γ` from `focal_gamma_start` to `focal_gamma_end` as the learning rate decreases from initial to 0.
- `focal_gamma_start` (float, default 2.0) is the focal gamma value used at the beginning of training (high learning rate).
- `focal_gamma_end` (float, default 2.0) is the focal gamma value used at the end of training (low learning rate).
- We compute `(1 - p_t)^γ` and `log(p_t)` using the existing log-softmax for numerical stability in mixed precision.
- Optional Dice coupling: Set `focal_dice_weight > 0` to add a Dice overlap penalty that pushes probability mass onto correct tokens.

### poly_focal
PolyLoss extension to focal loss for finer control over loss curve.
- Loss: `L = focal_loss + ε * Σ_{j=1}^{n} (1-p_t)^j`
- Polynomial terms adjust the loss curve to improve optimization dynamics.
- `poly_epsilon` (default 0.0): Weight for polynomial terms; 0 disables.
- `poly_degree` (default 1): Number of polynomial terms (1=linear, 2=quadratic, etc.). Higher degrees add more curvature adjustment.
- Supports `focal_dice_weight` for Dice coupling, and EOS/positional weighting.

## Optional Weighting (can be combined with any variant)

### EOS upweighting
- `eos_weight` (float ≥ 1.0) multiplies the loss on positions whose target is the EOS token. Effective loss becomes `L_t ← eos_weight * L_t`.
- Larger weights (> 2) tend to bias the decoder toward shorter sequences; monitor validation perplexity and exact-by-length metrics if you increase it.

### Positional weighting
- `position_weight_scheme`: `none` | `linear` | `exp` controls how weights ramp from the first to the last non-padding label.
- `position_weight_max` (float ≥ 1.0) is the weight applied at the final supervised token. Linear weights compute `w_t = 1 + (t/T) * (position_weight_max - 1)`; exponential uses `w_t = position_weight_max ** (t/T)`.
- These weights apply after label smoothing but before the batch reduction, so the average gradient magnitude increases as the mean weight rises.

## Deprecated/Removed Variants

The following loss variants were removed after empirical evaluation showed they underperformed compared to focal and poly_focal with Dice coupling:

- **focal_asym**: Focal loss with asymmetric negative suppression. Combined focal with ASL ideas but did not provide consistent improvements over standard focal with Dice coupling.
- **tversky / focal_tversky**: Token-wise Tversky loss. Did not outperform focal loss for ARC-AGI tasks.
- **ghm**: Gradient Harmonizing Mechanism. Added complexity without measurable benefit.
- **bce_dice**: BCE with Dice loss combination. Superseded by focal + Dice coupling.
- **asymmetric**: Asymmetric Loss (ASL). Did not provide advantages over simpler focal variants.
- **lovasz**: Lovasz loss. Did not show improvements for token-level classification.
- **cb_focal**: Class-Balanced Focal Loss. Unnecessary for ARC-AGI vocabulary distributions.
- **MiLe**: Entropy-weighted CE. Consistently underperformed focal loss in sweeps.

For ARC-AGI precision tasks, `focal` with `focal_dice_weight = 2.0` provides the best results.

## Numerical Behavior
- Losses are reduced by the mean weight over valid tokens. When stacking focal loss and positional/EOS weights, keep the expected multiplier close to 1.0 so learning rate schedules remain calibrated.
- Mixed-precision training keeps the reweighting in float32 before the final cast. If NaNs appear, drop `focal_gamma`, clip logits before the loss call, or lower `position_weight_max`.
- Gradient clipping should occur after the loss aggregation; avoid re-scaling the already weighted loss outside the criterion to prevent double counting.

## How to Configure

### 1) In model config (preferred for repeatability)
Edit the model's `training` block (e.g., `src/modules/config/model_configs/codet5_small.py`).

```python
# Standard CE example
'loss_variant': 'standard', 'label_smoothing': 0.05

# Focal CE example
'loss_variant': 'focal', 'focal_gamma': 2.0, 'focal_alpha': 0.25

# Focal + Dice example (recommended for ARC-AGI)
'loss_variant': 'focal', 'focal_gamma': 1.0, 'focal_dice_weight': 2.5

# PolyFocal example (best for ARC-AGI)
'loss_variant': 'poly_focal', 'poly_epsilon': 1.0, 'poly_degree': 1, 'focal_dice_weight': 2.0
```

### 2) From a notebook (no code changes)
```python
from src.modules.config import apply_notebook_config
apply_notebook_config(notebook_model_settings={
    '/kaggle/input/codet5-large': {
        'training': { ...settings... }
    }
})
```

### 3) CLI flow (advanced)
These settings are passed to the training worker via `train_distributed(..)`; main propagates any keys present in the model's `training` block.

## Tips
- Start with `standard + label_smoothing=0.05` for stability; add EOS/positional weighting if outputs truncate or drift late.
- Use `focal` when specific token errors persist (e.g., rare symbol columns); reduce `focal_alpha` if the loss grows unstable or gradients explode.
- For ARC-AGI precision tasks, `poly_focal` with `focal_dice_weight > 0` provides the strongest baseline. The Dice term pushes probability mass onto correct tokens.
- For `poly_focal`, start with `poly_epsilon=1.0, poly_degree=1` (linear PolyLoss). Increase degree for more curvature adjustment.
- Try `focal_gamma_scaling_enabled=True` with `focal_gamma_start=0.0` and `focal_gamma_end=3.0` to start with minimal focusing and increase it as learning rate decays.
- Keep `position_weight_max` modest (≤ 1.5) to avoid over-fitting the tail of sequences.

## Grid Search Examples

Use `_grid_zip_groups` to sweep aligned parameter combinations in implicit grid searches.

### PolyFocal + Dice sweep:
```python
"_grid_zip_groups": [
    ["poly_epsilon", "poly_degree", "focal_dice_weight"]
],
"poly_epsilon": [0.5, 1.0, 1.5],
"poly_degree": [1, 1, 2],
"focal_dice_weight": [1.5, 2.0, 2.5],
```
This creates 3 configurations sweeping polynomial strength and Dice weight.

### Focal gamma sweep:
```python
"_grid_zip_groups": [
    ["focal_gamma", "focal_dice_weight"]
],
"focal_gamma": [0.5, 1.0, 2.0],
"focal_dice_weight": [1.5, 2.0, 2.5],
```

## Verification
Training logs print a single line with active loss settings:
```
LOSS_SETTINGS: variant=... label_smoothing=... focal_gamma=... focal_alpha=... focal_dice_weight=... poly_epsilon=... poly_degree=... eos_weight=... pos_scheme=... pos_max=...
```
