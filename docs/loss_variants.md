Loss Variants for High‑Precision Outputs

Overview
- Training now supports alternative token‑level losses aimed at improving precise, exact outputs (e.g., grid strings).
- Variants are available for both seq2seq and causal‑LM models. Prompts are unchanged (makeprompt); only the loss changes.

Available Variants
- standard (default): Cross‑entropy with optional label smoothing (`label_smoothing`).
- focal: Focal cross‑entropy emphasizing hard tokens.
  - `focal_gamma` (float, default 2.0)
  - `focal_alpha` (float, default 0.25; set null/None to disable class weighting)

Optional Weighting (can be combined with either variant)
- EOS upweighting
  - `eos_weight` (float >= 1.0). Multiplies loss on EOS tokens; helps terminate exactly.
- Positional weighting
  - `position_weight_scheme`: `none` | `linear` | `exp`
  - `position_weight_max` (float >= 1.0): max weight applied at the last label token.
  - Useful when later tokens are more error‑sensitive (e.g., long grid rows).

How to Configure
1) In model config (preferred for repeatability):
   - Edit `src/modules/config/models.py` under the model’s `training` block. Example (seq2seq):
     - `'loss_variant': 'focal', 'label_smoothing': 0.05, 'focal_gamma': 2.0, 'focal_alpha': 0.25,
        'eos_weight': 1.5, 'position_weight_scheme': 'linear', 'position_weight_max': 1.5`

2) From a notebook (no code changes):
   - `from src.modules.config import apply_notebook_config`
   - `apply_notebook_config(notebook_model_settings={ '/kaggle/input/codet5-large': { 'training': { ...settings... }}})`

3) CLI flow (advanced):
   - These settings are passed to the training worker via `train_distributed(..)`; main propagates any keys present in the model’s `training` block.

Tips
- Start with `standard + label_smoothing=0.05` for stability; add EOS/positional weighting if outputs truncate or drift late.
- Use `focal` when specific token errors persist (e.g., rare symbol columns); reduce `focal_alpha` if training becomes unstable.
- Keep `position_weight_max` modest (≤1.5) to avoid over‑fitting the tail of sequences.

Verification
- Training logs print a single line with active loss settings:
  - `LOSS_SETTINGS: variant=... label_smoothing=... focal_gamma=... focal_alpha=... eos_weight=... pos_scheme=... pos_max=...`

