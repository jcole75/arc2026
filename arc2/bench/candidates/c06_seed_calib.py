"""c06 — seed=2 → seed=11 (calibration: measures noise floor).

CRITICAL candidate: same algorithm, different TTT augmentation seed AND
eval augmentation seed. Measures how much paired Δ to expect from PURE
stochastic noise when nothing real has changed.

If this scores ±0.5pp on T1H paired vs champion, our noise floor is tight
and any gain >1pp is signal. If it scores ±2-3pp, we need bigger gains
to call something real.

Also catches bench-framework determinism bugs (workdir reuse, output
collision, etc.).
"""
NAME = "c06_seed_calib"
DESCRIPTION = "Same arc_solver, different RNG seeds (TTT seed 1→11, eval seed 2→13)"
HYPOTHESIS = "Stochastic noise floor — measures spread without real change"
EXPECTED_GAIN_PP = 0.0  # by design — this measures noise
HARDWARE = "4090"
EVAL_TIER = "T1H"

PATCHES = [
    (
        "train_ds = puzzle_ds.augment(n=16, shfl_keys=True, seed=1)",
        "train_ds = puzzle_ds.augment(n=16, shfl_keys=True, seed=11)  # c06: noise floor",
    ),
    (
        "eval_ds = puzzle_ds_multi.augment(n=2, seed=2)",
        "eval_ds = puzzle_ds_multi.augment(n=2, seed=13)  # c06: noise floor",
    ),
]
