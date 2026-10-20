"""Take Jonathan Chan's arc_solver.py from his Kaggle notebook and apply our
RTX-4090 (24 GB) memory patches on top.

Why a separate variant: Jonathan's notebook adds several tweaks vs vanilla NVARC:
  - PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  - flash_sdp + mem_efficient_sdp enabled, math_sdp disabled
  - attn_implementation="sdpa" explicit
  - optim="adamw_torch_fused" (vs vanilla adamw_torch)
  - half_precision_backend="cpu_amp"
  - GradScaler no-op'd (bf16 doesn't need scaling)
  - nll dtype=bfloat16 (vs float32)

We want to measure whether THIS combination is what produces the 32.64-cluster
score on the leaderboard, vs our existing arc2/runner/ which is the same NVARC
algorithm but missing those tweaks.

Patches we apply on top (24 GB constraint — Jonathan's full config OOMs on 4090):
  - drop embed_tokens / lm_head from target_modules
  - flip use_gradient_checkpointing False → "unsloth"
  - flip gradient_checkpointing False → True
  - swap Kaggle model path → local model path

Usage:
    python3 -m arc2.runner_jc.build_solver
    # then run inference:
    python3 -m arc2.runner_jc.local_starter --tasks 0934a4d8
"""
from __future__ import annotations

import json
import re
from pathlib import Path

JC_NB = Path(__file__).resolve().parent.parent / "kaggle_kernel_jc" / "arc2026_jc_baseline.ipynb"
OUT = Path(__file__).resolve().parent / "arc_solver.py"

LOCAL_MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "data" / "models" / "qwen3_4b_grids15_sft139" / "transformers" / "bfloat16" / "1"
)


def main() -> None:
    if not JC_NB.exists():
        raise SystemExit(f"missing JC notebook: {JC_NB}")

    nb = json.loads(JC_NB.read_text())
    src_arc_solver = None
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        s = "".join(c.get("source", []))
        m = re.match(r"%%writefile arc_solver\.py\n(.*)", s, re.DOTALL)
        if m:
            src_arc_solver = m.group(1)
            break
    if src_arc_solver is None:
        raise SystemExit("couldn't extract arc_solver.py from JC notebook")

    # ── Patch 1: drop embed_tokens / lm_head from target_modules ─────────────
    needle = '"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head"],'
    replacement = '"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],  # 4090 patch'
    if needle not in src_arc_solver:
        raise SystemExit("patch 1: target_modules pattern not found")
    src_arc_solver = src_arc_solver.replace(needle, replacement)

    # ── Patch 2: peft use_gradient_checkpointing in peft_params ─────────────
    src_arc_solver = src_arc_solver.replace(
        "use_gradient_checkpointing=False,\n        random_state=42,",
        'use_gradient_checkpointing="unsloth",  # 4090\n        random_state=42,',
    )

    # ── Patch 3: train_args.gradient_checkpointing = True ───────────────────
    src_arc_solver = src_arc_solver.replace(
        "gradient_checkpointing=False,\n        half_precision_backend=",
        "gradient_checkpointing=True,  # 4090\n        half_precision_backend=",
    )

    # ── Patch 4: model path swap ────────────────────────────────────────────
    if not LOCAL_MODEL_PATH.exists():
        print(f"WARNING: local model dir missing: {LOCAL_MODEL_PATH}")
    src_arc_solver = src_arc_solver.replace(
        '/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1',
        str(LOCAL_MODEL_PATH),
    )

    # ── Patch 5: FastLanguageModel.from_pretrained kw ───────────────────────
    src_arc_solver = src_arc_solver.replace(
        "use_gradient_checkpointing=False,\n        max_seq_length=max_seq_length,",
        'use_gradient_checkpointing="unsloth",  # 4090\n        max_seq_length=max_seq_length,',
    )

    # ── Patch 6: write inference outputs to local path, not /kaggle/...
    src_arc_solver = src_arc_solver.replace(
        '"/kaggle/inference_outputs"',
        '"' + str(Path(__file__).resolve().parent.parent / "data" / "_kaggle_inference_outputs_jc") + '"',
    )

    # ── Patch 7: rewire eval_challenges path to our local copy
    local_eval = (
        Path(__file__).resolve().parent.parent
        / "data" / "_kaggle_input" / "arc-prize-2025" / "arc-agi_evaluation_challenges.json"
    )
    src_arc_solver = src_arc_solver.replace(
        '"/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"',
        '"' + str(local_eval) + '"',
    )

    OUT.write_text(src_arc_solver)
    print(f"wrote {OUT} ({len(src_arc_solver)} chars)")
    print("4090 patches applied: target_modules, gradient_checkpointing×2, model path, output path")


if __name__ == "__main__":
    main()
