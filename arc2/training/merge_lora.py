"""Merge a trained LoRA adapter back into the base model and save as a
HuggingFace-loadable checkpoint that the existing TTT pipeline can use.

Usage:
    python3 -m arc2.training.merge_lora \\
        --base /home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1 \\
        --adapter arc2/training/checkpoints/sft_v1/final \\
        --out arc2/data/models/qwen3_4b_ours_sft_v1

After merging, point NVARC's arc_solver.py model_name at the new dir and
re-run TTT/eval through the bench framework to measure delta vs the
unmerged base.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTHONNOUSERSITE", "1")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Path to base model dir")
    ap.add_argument("--adapter", required=True, help="Path to LoRA adapter dir")
    ap.add_argument("--out", required=True, help="Output dir for merged model")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[merge] base: {args.base}")
    print(f"[merge] adapter: {args.adapter}")
    print(f"[merge] out: {out}")

    print("[merge] loading base model...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map="cpu",  # merge on CPU to avoid GPU OOM during this step
    )
    print("[merge] applying LoRA adapter...")
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    print("[merge] merging weights...")
    model = model.merge_and_unload()
    print("[merge] saving merged model...")
    model.save_pretrained(str(out), safe_serialization=True)

    print("[merge] copying tokenizer...")
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    tok.save_pretrained(str(out))

    print(f"[merge] done — merged model at {out}")


if __name__ == "__main__":
    main()
