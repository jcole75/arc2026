"""c04 — LoRA rank 256 → 384 (RESEARCH-ONLY, NOT SUBMITTABLE as designed).

NVARC uses rank=256. Higher rank → more capacity for per-task transforms.

⚠️ KAGGLE-COMPATIBILITY WARNING ⚠️
Original design (rank 384 + embed/lm_head + grad_ckpt OFF) targets H100.
Per-L4 budget is 23 GB which is essentially identical to 4090's 24 GB.
This candidate will likely OOM on 4× L4 (Kaggle rerun hardware), so even
if it wins on T1H, it's NOT directly submittable. Rerun cycle:
  1. If T1H wins on H100, copy patches but RE-ENABLE gradient_checkpointing
     and DROP embed/lm_head from target_modules → that's the submittable form
  2. Re-run on 4090 to verify fit + measure new wall
  3. Only then promote to T2/T3 + Kaggle submit

For now: keep aggressive H100 form for capacity-ceiling research.
"""
NAME = "c04_bigger_lora"
DESCRIPTION = "LoRA rank 256 → 384 + re-add embed_tokens/lm_head (H100-only)"
HYPOTHESIS = "More LoRA capacity captures harder transforms → +1-2 pp"
EXPECTED_GAIN_PP = 1.5
HARDWARE = "h100"
EVAL_TIER = "T1"
SUBMITTABLE = False  # OOMs on 23 GB L4; H100-only research candidate

PATCHES = [
    (
        "r=256,",
        "r=384,  # c04: bigger rank on H100",
    ),
    (
        # Re-add embed_tokens / lm_head to LoRA targets (H100 has the budget).
        '"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"',
        '"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head"',
    ),
    (
        # Disable gradient checkpointing on H100 (memory not a constraint, faster).
        'use_gradient_checkpointing="unsloth",  # local-patch: 24GB 4090 vs NVARC\'s 4xL4',
        'use_gradient_checkpointing=False,  # c04: H100 has memory headroom',
    ),
    (
        "gradient_checkpointing=True,  # local-patch",
        "gradient_checkpointing=False,  # c04: H100",
    ),
]
