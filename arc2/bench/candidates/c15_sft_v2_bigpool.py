"""c15 — SFT v2: trained on a 4× bigger pool (160k+ puzzles).

Use AFTER:
  1. SFT v2 trained: arc2/training/checkpoints/sft_v2/final/
       (run with --max-per-family 250 in build_pool, then trainer with
        --max-steps 1500 instead of 300)
  2. LoRA merged: arc2/data/models/qwen3_4b_ours_sft_v2/

Hypothesis: more diverse training data + 5× longer training run captures
more ARC patterns. If c14 (v1) showed +1-2pp, c15 should push +2-4pp on top.

Build sequence:
    # 1. Bigger pool
    python3 -m arc2.training.data.build_pool --max-per-family 250
    # 2. Longer SFT
    arc2/training/scripts/launch_spark_full.sh sft_v2 --max-steps 1500
    # 3. Merge + bench
    python3 -m arc2.training.merge_lora --base ... --adapter ... --out arc2/data/models/qwen3_4b_ours_sft_v2
    python3 -m arc2.bench.run_candidate c15_sft_v2_bigpool --tier T1H
"""
NAME = "c15_sft_v2_bigpool"
DESCRIPTION = "SFT v2 on 4× bigger pool (250/family RE-ARC, 1500 steps) — followup to c14"
HYPOTHESIS = "Larger pool + longer training → +2-4 pp on top of c14"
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
