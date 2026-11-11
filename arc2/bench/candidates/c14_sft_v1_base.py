"""c14 — swap NVARC's checkpoint for our SFT'd Qwen3-4B (when ready).

Use AFTER:
  1. Full SFT run completed: arc2/training/checkpoints/sft_v1/final/
  2. LoRA merged: arc2/data/models/qwen3_4b_ours_sft_v1/
       (run: python3 -m arc2.training.merge_lora --base ... --adapter ... --out ...)

This candidate points the TTT pipeline's `model_name` at our SFT'd merged
checkpoint. Same Qwen3-4B architecture, same LoRA-rank-256 TTT on top, same
4× L4 deployability. Only the BASE WEIGHTS change.

Hypothesis: better SFT data (RE-ARC + ARC-AGI-1/2 train + ConceptARC, all
augmented D₈ × color × demo-reorder × drop-one) produces a base model with
sharper ARC priors → TTT lifts from a higher floor → better leaderboard.

Expected gain depends on SFT run quality. If the new base is + 1-3pp pre-TTT,
we expect + 1-3pp post-TTT. Larger gains require more training data (Tier-C1
weakness-targeted generators) and/or longer training.
"""
NAME = "c14_sft_v1_base"
DESCRIPTION = "Swap base model: NVARC's qwen3_4b_grids15_sft139 → our qwen3_4b_ours_sft_v1"
HYPOTHESIS = "Better SFT data → sharper base → +1-3 pp on T1H/T2"
EXPECTED_GAIN_PP = 2.0
HARDWARE = "4090"  # any box that runs the base bench works
EVAL_TIER = "T1H"
SUBMITTABLE = True  # same architecture, fits 4× L4 identically

PATCHES = [
    (
        '"/home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1"',
        '"/home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_ours_sft_v1"',
    ),
]
