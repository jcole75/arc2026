"""c01 — bump augmentation count 16 → 24 in decode.

NVARC's eval_ds.augment(n=2) produces 16 augmented variants (transpose × 2,
rot90 × 4, color permutations). Bumping the permutation count to n=3 gets
us 24 variants per test input. More votes → less noise in score_kgmon.

Cost: ~1.5× decode time. TTT unchanged. Should fit easily in budget.

If this wins on T1, we know aug count is a real lever and can sweep to
32 / 48 next.
"""
NAME = "c01_more_augs"
DESCRIPTION = "Bump augmentation count 16 → 24 (eval_ds.augment n=2 → n=3)"
HYPOTHESIS = "More votes per task → quieter aggregation → +0.5-1.5 pp"
EXPECTED_GAIN_PP = 1.0
HARDWARE = "4090"
EVAL_TIER = "T1"

PATCHES = [
    (
        # The eval-side augmentation count
        "eval_ds = puzzle_ds_multi.augment(n=2, seed=2)",
        "eval_ds = puzzle_ds_multi.augment(n=3, seed=2)  # c01: 16 → 24 augs",
    ),
]
