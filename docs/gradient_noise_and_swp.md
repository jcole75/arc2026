# Gradient Noise and Stochastic Weight Perturbation

This note explains how the training stack injects gradient noise and stochastic weight perturbations (SWP) for both the PyTorch (`EnhancedSeq2SeqTrainer`) and Flax (`flax_trainer`) pipelines. It focuses on where the switches live, how random seeds are managed, and what safeguards are in place to keep the perturbations well behaved.

## Configuration Surface

- **PyTorch pipeline** — the CLI defined in `src/modules/training_worker.py` accepts `--add_gradient_noise` and `--gradient_noise_scale`, plus the SWP flags `--use_swp`, `--swp_scale`, `--swp_step_interval`, `--swp_apply_at_start`. These feed into `EnhancedSeq2SeqTrainer`, which stores normalized booleans/floats and initializes the SWP helper mixin (`StochasticWeightPerturbationMixin`).  
- **Flax pipeline** — `ModelArguments` in `src/modules/flax_trainer.py` exposes the same knobs (`add_gradient_noise`, `gradient_noise_scale`, `use_swp`, `swp_scale`, `swp_step_interval`, `swp_apply_at_start`). The distributed executor and pipeline orchestrator simply thread these values through from model configs and run-time overrides.

## Gradient Noise Injection

### PyTorch Trainer (`src/modules/training_worker.py`)

1. During `training_step`, after the backward pass completes, gradients are optionally perturbed *before* clipping:
   ```python
   if self.add_gradient_noise and self.gradient_noise_scale > 0:
       for p in model.parameters():
           if p.grad is not None:
               p.grad.add_(torch.randn_like(p.grad) * self.gradient_noise_scale)
   ```
2. The perturbation uses `torch.randn_like` so the noise lives on the same device/dtype as the gradient tensor.
3. Because the noise is applied before gradient clipping, any injected variance still respects downstream `max_grad_norm`.

### Flax Trainer (`src/modules/flax_trainer.py`)

1. Each `train_step` carries a PRNG key inside the training state (`TrainStateWithRng`). The state key is split every step into **dropout**, **gradient noise**, and **SWP** subkeys.
2. When `add_gradient_noise` is true, gradients are flattened, and an independent normal sample is drawn for every gradient leaf:
   ```python
   noise = gradient_noise_scale * jax.random.normal(key, g.shape, dtype=g.dtype)
   grad = grad + noise
   ```
3. On multi-device runs (`pmap`), the gradient tree is reduced with `lax.psum` *before* noise is injected, ensuring that noise is not amplified across replicas.

## Stochastic Weight Perturbation

SWP adds a small, learning-rate-scaled perturbation to model weights at a configurable interval. Embedding layers are excluded to keep token tables deterministic.

### PyTorch Trainer (`src/modules/training_worker.py`)

1. `_init_swp` normalizes the flag values, caches the exclusion list, and tracks the last step when SWP ran. When `swp_apply_at_start` is set, `_init_swp` immediately performs a one-time perturbation using the base learning rate.
2. `optimizer_step` delegates to the base implementation and then calls `_maybe_apply_swp()`, which also re-attempts the initial perturbation if it has not run yet (e.g., due to a late model attachment).
3. `_maybe_apply_swp` aborts unless all guards pass: feature enabled, positive scale, positive interval, optimizer/global step available, and learning rate > 0.
4. The perturbation standard deviation is `swp_scale * current_lr`. The method walks model parameters under `torch.no_grad()`, skips non-floating tensors and any `nn.Embedding` weights (identified by object id), then adds `torch.randn_like(param) * noise_std`.
5. Unit tests (`src/tests/test_training_worker.py:150-205`) cover both the interval-based updates and the new initialization-time perturbation.

### Flax Trainer (`src/modules/flax_trainer.py`)

1. At the start of each `train_step`, the code optionally applies a one-time perturbation when `swp_apply_at_start` is true and `state.step == 0`, using the configured base learning rate to size the noise.
2. After gradients are applied, the trainer checks `use_swp`, a positive `swp_scale`, and a valid `swp_step_interval`. The new global step modulus determines whether today is an SWP step.
3. The perturbation standard deviation is computed as `swp_scale * current_lr`, matching the PyTorch logic.
4. Parameters are flattened with `traverse_util.flatten_dict`. The code skips any leaf whose path token contains `"embed"` or whose dtype is non-floating to avoid touching embedding tables and integer buffers.
5. For eligible leaves, `jax.random.normal` keyed by the SWP PRNG produces the additive noise, and `lax.cond` keeps the update branch differentiable while avoiding unnecessary computation when the interval does not divide the current step.

## Seed and Safety Notes

- Both trainers derive independent RNG streams so dropout, gradient noise, and SWP do not reuse the same randomness.
- SWP noise magnitude scales with the instantaneous learning rate, so schedulers that anneal LR automatically reduce perturbation strength.
- Because embeddings are skipped in both implementations, vocabulary tables remain stable for downstream decoding and caching.
