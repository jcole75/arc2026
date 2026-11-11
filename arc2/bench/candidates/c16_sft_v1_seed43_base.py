"""c16 — multi-seed sibling to c14: SFT v1 trained with seed=43 instead of 42.

Use AFTER:
  1. SFT v1_seed43 trained on Spark B
  2. LoRA merged: arc2/data/models/qwen3_4b_ours_sft_v1_seed43/

Hypothesis: if c14 (v1, seed=42) shows a real gain on T1H, c16 (v1, seed=43)
should show a similar gain (within σ_noise = ±2.5pp). If c14 shows +X but
c16 shows -X, the gain is stochastic noise, not real.

This is the multi-seed validation gate from the validation protocol.
"""
NAME = "c16_sft_v1_seed43_base"
DESCRIPTION = "SFT v1 with seed=43 (multi-seed validation sibling of c14)"
HYPOTHESIS = "Should match c14's paired Δ within ±σ_noise (~2.5pp)"
EXPECTED_GAIN_PP = 2.0  # same as c14, since same recipe
HARDWARE = "4090"
EVAL_TIER = "T1H"
SUBMITTABLE = True

PATCHES = [
    (
        '"/home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1"',
        '"/home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_ours_sft_v1_seed43"',
    ),
]
