"""c17 — SFT v2 trained on RE-ARC + ARC-AGI + ConceptARC + synth + handcraft.

Use AFTER:
  1. SFT v2 done (arc2/training/checkpoints/sft_v2/final/)
  2. LoRA merged to arc2/data/models/qwen3_4b_ours_sft_v2/

Hypothesis: synthetic_claude_v1 + handcraft are NEW DATA NVARC has not seen.
If "data NVARC didn't see" is the lever (vs the data was the issue), we
should see paired Δ ≥ 5pp (2× σ_noise from c06) on T1H. If still parity,
the lever is something else (model size, recipe, etc).

This is the FIRST candidate that has a real shot at improving over c14
(0.00pp parity from training on data NVARC already saw).
"""
NAME = "c17_sft_v2_synthpool"
DESCRIPTION = "SFT v2 with synth + handcraft (NEW data NVARC has not seen)"
HYPOTHESIS = "Novel data → real signal — first candidate with non-trivial chance to beat champion"
EXPECTED_GAIN_PP = 3.0
HARDWARE = "4090"
EVAL_TIER = "T1H"
SUBMITTABLE = True

PATCHES = [
    (
        '"/home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1"',
        '"/home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_ours_sft_v2"',
    ),
]
