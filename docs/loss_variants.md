Loss Variants- `focal_gamma` (`γ`, default 2.0) controls how aggressively easy tokens are down-weighted; `γ = 0` reduces to standard cross-entropy.
- `focal_alpha` (`α_t`, default 0.25) scales the contribution of the gold token before the focal term; set to `None` to disable class weighting and keep the per-token learning rate unchanged.
- `focal_gamma_scale_mode`: `"none"` | `"scale_to_lr"` | `"inverse_scale_to_lr"` controls dynamic scaling of `γ` based on the current learning rate relative to the initial learning rate. `"scale_to_lr"` scales `γ` from the base value down to 0 as LR decreases from initial to 0. `"inverse_scale_to_lr"` scales `γ` from 0 up to the base value as LR decreases from initial to 0. Useful for adapting focal loss intensity as learning progresses.or High-Precision Outputs

Overview
- Training now supports alternative token-level losses aimed at improving precise, exact outputs (e.g., grid strings).
- Variants are available for both seq2seq and causal-LM models. Prompts are unchanged (makeprompt); only the loss changes.

Available Variants
- standard (default): Token-wise negative log likelihood with optional label smoothing (`label_smoothing`).
  - Base loss: `L = -∑_t log p(y_t | y_<t, x)` averaged over non-padding positions; padding is masked before any weighting.
  - Label smoothing of strength `ε = label_smoothing` redistributes `ε/(V-1)` probability mass to each other vocabulary item, preventing infinite gradients when the model is already confident. At `ε = 0.05` and vocabulary `V`, the correct token keeps 95% probability mass.
  - Smoothing is applied before any EOS or positional re-weighting so the total contribution of each position remains controlled.
- focal: Focal cross-entropy emphasizing hard tokens (Lin et al., 2017).
  - Each token contributes `L_t = -(α_t)(1 - p_t)^γ log(p_t)` with `p_t = p(y_t | y_<t, x)`.
  - `focal_gamma` (`γ`, default 2.0) controls how aggressively easy tokens are down-weighted; `γ = 0` reduces to standard cross-entropy.
  - `focal_alpha` (`α_t`, default 0.25) scales the contribution of the gold token before the focal term; set to `None` to disable class weighting and keep the per-token learning rate unchanged.
  - `focal_gamma_scaling_enabled` (bool, default False) enables linear interpolation of `γ` from `focal_gamma_start` to `focal_gamma_end` as the learning rate decreases from initial to 0.
  - `focal_gamma_start` (float, default 2.0) is the focal gamma value used at the beginning of training (high learning rate).
  - `focal_gamma_end` (float, default 2.0) is the focal gamma value used at the end of training (low learning rate).
  - We compute `(1 - p_t)^γ` and `log(p_t)` using the existing log-softmax for numerical stability in mixed precision.

### Deprecated Variants
- MiLe (entropy-weighted CE) was removed after sweeps with `mile_gamma ∈ {0, 0.5, 1}` consistently underperformed focal loss; keep it out of configs unless a revised formulation shows clear and repeated wins.

Optional Weighting (can be combined with either variant)
- EOS upweighting
  - `eos_weight` (float ≥ 1.0) multiplies the loss on positions whose target is the EOS token. Effective loss becomes `L_t ← eos_weight * L_t`.
  - Larger weights (> 2) tend to bias the decoder toward shorter sequences; monitor validation perplexity and exact-by-length metrics if you increase it.
- Positional weighting
  - `position_weight_scheme`: `none` | `linear` | `exp` controls how weights ramp from the first to the last non-padding label.
  - `position_weight_max` (float ≥ 1.0) is the weight applied at the final supervised token. Linear weights compute `w_t = 1 + (t/T) * (position_weight_max - 1)`; exponential uses `w_t = position_weight_max ** (t/T)`.
  - These weights apply after label smoothing but before the batch reduction, so the average gradient magnitude increases as the mean weight rises.

Numerical Behavior
- Losses are reduced by the mean weight over valid tokens. When stacking focal loss and positional/EOS weights, keep the expected multiplier close to 1.0 so learning rate schedules remain calibrated.
- Mixed-precision training keeps the reweighting in float32 before the final cast. If NaNs appear, drop `focal_gamma`, clip logits before the loss call, or lower `position_weight_max`.
- Gradient clipping should occur after the loss aggregation; avoid re-scaling the already weighted loss outside the criterion to prevent double counting.

How to Configure
1) In model config (preferred for repeatability):
   - Edit `src/modules/config/models.py` under the model's `training` block. Example (seq2seq):
     - `'loss_variant': 'focal', 'label_smoothing': 0.05, 'focal_gamma': 2.0, 'focal_alpha': 0.25,
        'focal_gamma_scaling_enabled': True, 'focal_gamma_start': 0.0, 'focal_gamma_end': 3.0,
        'eos_weight': 1.5, 'position_weight_scheme': 'linear', 'position_weight_max': 1.5`

2) From a notebook (no code changes):
   - `from src.modules.config import apply_notebook_config`
   - `apply_notebook_config(notebook_model_settings={ '/kaggle/input/codet5-large': { 'training': { ...settings... }}})`

3) CLI flow (advanced):
   - These settings are passed to the training worker via `train_distributed(..)`; main propagates any keys present in the model's `training` block.

Tips
- Start with `standard + label_smoothing=0.05` for stability; add EOS/positional weighting if outputs truncate or drift late.
- Use `focal` when specific token errors persist (e.g., rare symbol columns); reduce `focal_alpha` if the loss grows unstable or gradients explode.
- Try `focal_gamma_scaling_enabled=True` with `focal_gamma_start=0.0` and `focal_gamma_end=3.0` to start with minimal focusing and increase it as learning rate decays, or `focal_gamma_start=3.0` and `focal_gamma_end=0.0` to start with strong focusing and reduce it.
- Keep `position_weight_max` modest (≤ 1.5) to avoid over-fitting the tail of sequences.

Verification
- Training logs print a single line with active loss settings:
  - `LOSS_SETTINGS: variant=... label_smoothing=... focal_gamma=... focal_alpha=... focal_gamma_scaling_enabled=... focal_gamma_start=... focal_gamma_end=... eos_weight=... pos_scheme=... pos_max=...`
