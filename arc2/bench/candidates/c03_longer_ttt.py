"""c03 — TTT 128 → 256 steps.

NVARC's per-task TTT trains for 1 epoch. With n=16 augs of train data and
batch=1, that's 128 gradient steps. Doubling to 256 steps (2 epochs) lets
the model overfit harder to the per-task pattern. ARC-AGI tasks are
high-rule-density / low-data so over-fitting per-task is GOOD up to a
point.

Cost: ~1.5-1.8× per-task wall (TTT is ~half the per-task time on 4090).
Fits within 12 h on 4× L4. On 4090 alone, 30 T1 tasks ≈ 3 h.

Risk: catastrophic forgetting of base capabilities is unlikely since the
LoRA adapter is per-task and discarded between tasks.
"""
NAME = "c03_longer_ttt"
DESCRIPTION = "TTT 128 → 256 steps (num_train_epochs 1 → 2)"
HYPOTHESIS = "More TTT steps → tighter per-task fit → +1-2 pp on harder tasks"
EXPECTED_GAIN_PP = 1.5
HARDWARE = "h100"  # 1.5× wall on 4090 → 4.5h for T1; H100 cuts to ~2h
EVAL_TIER = "T1"

PATCHES = [
    (
        "num_train_epochs=1,",
        "num_train_epochs=2,  # c03: 128 → 256 TTT steps",
    ),
]
