"""c05 — TTT learning rate 5e-5 → 1e-4 (with same cosine schedule).

NVARC uses lr=5e-5 for TTT. This is conservative. Per-task LoRA fits a
narrow distribution (one task's transformation rule), so we may benefit
from a higher LR that converges faster — letting the model see more of
the training-augmentation manifold before the cosine decay zeroes the
effective LR.

This is the cheapest non-trivial sweep direction (just a number change).

Cost: zero — same TTT step count, same wall-time.
"""
NAME = "c05_higher_lr"
DESCRIPTION = "TTT learning_rate 5e-5 → 1e-4"
HYPOTHESIS = "Higher LR converges faster within 128 steps → +0.5-1.5 pp"
EXPECTED_GAIN_PP = 1.0
HARDWARE = "4090"
EVAL_TIER = "T1"

PATCHES = [
    (
        "learning_rate=5e-5,",
        "learning_rate=1e-4,  # c05: 5e-5 → 1e-4",
    ),
]
