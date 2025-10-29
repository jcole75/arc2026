# MCMC Power Sampling

This note documents the power-sampling module introduced for ARC task selection.
The sampler is a lightweight Metropolis–Hastings chain that biases selection
toward higher-weight tasks while retaining full support over the catalogue. It is
used when constructing TTT and AIRV datasets (`make_datasets`) and can be enabled
per-model through configuration.

## Algorithm overview

Given a discrete set of tasks with positive weights `w_i`, the sampler targets a
distribution proportional to `w_i^p`, where `p` is the user-specified *power*
parameter. Proposals are uniform over tasks and the acceptance test follows the
standard MH rule:

```
accept = min(1, (w_candidate / w_current) ** power)
```

Key implementation details:

- **Burn-in** – the sampler runs a configurable warm-up before emitting samples
  to reduce correlation with the initial state.
- **Jitter** – a tiny random jump probability avoids degeneracy when weights are
  identical.
- **Weight heuristics** – when explicit weights are not provided, grid-aware
  heuristics consider total cell count, palette size and train/test counts to
  derive a positive proxy for task complexity. Custom maps or JSON/CSV files can
  override these defaults.
- **Unique batches** – `next_unique(n)` walks the chain until it accumulates `n`
  distinct tasks (with a fallback to fill any gaps), making it a drop-in
  replacement for the previous `random.shuffle` ordering.

## Configuration surface

Add a `power_sampling` block inside the model's `training` section. The block is
optional; omitting it keeps the legacy behaviour.

```python
"training": {
    # ... existing fields ...
    "power_sampling": {
        "enabled": True,
        "targets": ["ttt", "inference"],  # choose which datasets to bias
        "power": 1.3,                       # >1 emphasises high-weight tasks
        "burn_in": 48,
        "seed": 1337,                       # optional; None => nondeterministic
        "min_weight": 1e-3,                 # floor for zero/negative scores
        # Optional extras:
        # "weights": {"task_123": 5.0},
        # "weights_file": "data/task_weights.json",
        # "boost_ids": ["task_42"],
        # "boost_multiplier": 1.5,
        # "weight_strategy": "balanced"  # auto | balanced | aggressive
    },
}
```

- `targets` accepts any subset of `{"ttt", "inference"}`.
- `weights_file` may point to a JSON `{task_id: weight}` map or a CSV with
  columns `task,weight` (tabs are also supported).
- `weight_strategy` controls the built-in heuristic: `auto` (default) scales with
  size and palette, `balanced` dampens large grids via `log1p`, and `aggressive`
  exaggerates differences.

When enabled, `make_datasets` reports a small summary under
`augmentation_stats["power_sampling"]` showing the active power, burn-in and the
min/mean/max derived weights for the current run.

## Example usage (re-ARC playground)

`external/re-arc-2/main.py` now demonstrates how to power-sample raw puzzles:

```python
from src.modules.power_sampling import PowerSampler, PowerSamplingSettings, estimate_task_weight

loader = DataLoader(include=["ARC-1 train"], use_generators=False)
puzzles = []
for puzzle in loader:
    puzzles.append(puzzle)
    if len(puzzles) >= 200:
        break

weights = {
    p["task_id"]: estimate_task_weight({"train": p.get("train", []), "test": p.get("test", [])})
    for p in puzzles
}

settings = PowerSamplingSettings.from_config({"enabled": True, "power": 1.4, "burn_in": 48, "seed": 13})
sampler = PowerSampler(list(weights.keys()), weights, power=settings.power, burn_in=settings.burn_in, seed=settings.seed)
print(sampler.sample(10))
```

Running the script prints a weighted list of puzzle IDs, favouring larger/denser
tasks. This mirrors the integration inside the orchestrator, where the sampler
feeds TTT and AIRV generation loops when `power_sampling.enabled` is true.

## Testing

- `pytest src/tests/test_power_sampling.py` covers the sampler bias, unique
  batching and configuration parsing.
- `make datasets` (or the full training pipeline) now logs the power-sampling
  summary when the feature is active, providing quick verification in the
  session log.
