"""SFT trainer for Qwen3-4B on the ARC pool.

19-Oct-2026 (Claude Opus 5.5 Medium): --train-jsonl / --val-jsonl added so arc2/synth_hardset runs can
point the same trainer at a generated set mixed with replay rows; defaults are unchanged.

Vanilla HuggingFace + PEFT (no Unsloth) so this runs on H100 + 4090 +
DGX Sparks (post vanilla port). Uses LoRA with rank-256 matching NVARC's
TTT setup so the LoRA adapter is compatible with the same TTT pipeline
during inference.

Memory plan (Qwen3-4B + LoRA r=256, no embed/lm_head, grad-ckpt on, bf16):
  - Base BF16:        ~8 GB
  - LoRA params:      ~0.5 GB (r=256 over 7 modules)
  - Adam states:      ~3 GB (LoRA params only, since base is frozen)
  - Activations:      ~5-8 GB at seq=4096 batch=1 with grad-ckpt
  - Total:            ~16-19 GB → fits 24 GB 4090, easy on 80 GB H100

Usage:
    # smoke test (200 steps on 1 % of data)
    python3 -m arc2.training.train_sft \\
        --output-dir arc2/training/checkpoints/sft_smoke \\
        --max-steps 200 --train-frac 0.01

    # full run (estimated 10-15h on H100, 30+ h on 4090)
    python3 -m arc2.training.train_sft \\
        --output-dir arc2/training/checkpoints/sft_v1 \\
        --num-epochs 1 --gradient-accumulation 8

After training, checkpoints land in OUTPUT_DIR. To use during TTT/inference,
swap NVARC's `model_name` path in arc_solver.py to point at the merged model:

    python3 -m arc2.training.merge_lora \\
        --base /home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1 \\
        --adapter arc2/training/checkpoints/sft_v1 \\
        --out arc2/data/models/qwen3_4b_ours_sft_v1
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

# CRITICAL: PYTHONNOUSERSITE=1 must be set in env (skips broken user-site torch).
# Set it as a hard belt-and-suspenders.
os.environ.setdefault("PYTHONNOUSERSITE", "1")

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from arc2.training.dataset import ARCSftDataset, collate_pad


ARC2_ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = ARC2_ROOT / "data" / "models" / "qwen3_4b_grids15_sft139" / "transformers" / "bfloat16" / "1"
TRAIN_JSONL = ARC2_ROOT / "training" / "data" / "sft_pool" / "train.jsonl"
VAL_JSONL = ARC2_ROOT / "training" / "data" / "sft_pool" / "val.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--base-model", default=str(BASE_MODEL))
    ap.add_argument("--lora-rank", type=int, default=256)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--num-epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--per-device-batch-size", type=int, default=1)
    ap.add_argument("--gradient-accumulation", type=int, default=8)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--eval-steps", type=int, default=500)
    ap.add_argument("--no-eval", action="store_true",
                    help="Skip eval entirely — saves wall on long runs (val takes O(val_size) per eval)")
    ap.add_argument("--logging-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="Fraction of train.jsonl to use (for smoke runs)")
    ap.add_argument("--train-jsonl", default=str(TRAIN_JSONL),
                    help="puzzle rows {train, test:[pair]}; default the RE-ARC/ConceptARC sft_pool")
    ap.add_argument("--val-jsonl", default=str(VAL_JSONL))
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="Disable gradient checkpointing (only for H100, not 4090)")
    args = ap.parse_args()

    set_seed(args.seed)

    print("=" * 60)
    print(f"[train_sft] base model: {args.base_model}")
    print(f"[train_sft] output dir: {args.output_dir}")
    print(f"[train_sft] LoRA rank: {args.lora_rank}, alpha: {args.lora_alpha}")
    print(f"[train_sft] max_length: {args.max_length}, batch: {args.per_device_batch_size}, "
          f"grad_accum: {args.gradient_accumulation}")
    print("=" * 60)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base model in bf16 on cuda:0 (CUDA_VISIBLE_DEVICES handles which GPU)
    print("[train_sft] loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": 0},
    )

    # Wrap with LoRA — same target_modules as NVARC's TTT (drop embed/lm_head for memory)
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_rslora=True,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Gradient checkpointing — required for 4090, optional for H100
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable()

    # Datasets
    train_ds = ARCSftDataset(
        args.train_jsonl, tokenizer,
        max_length=args.max_length,
        augment=True,
        augment_seed=args.seed,
    )
    if args.train_frac < 1.0:
        n = int(len(train_ds) * args.train_frac)
        train_ds._lines = train_ds._lines[:n]
        print(f"[train_sft] subset: keeping first {n} train examples")

    val_ds = ARCSftDataset(
        args.val_jsonl, tokenizer,
        max_length=args.max_length,
        augment=False,
    )

    # TrainingArguments
    train_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        weight_decay=0.0,
        max_grad_norm=1.0,
        seed=args.seed,
        bf16=True,
        fp16=False,
        gradient_checkpointing=not args.no_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=20,  # keep all checkpoints — bench EACH to find the best step
        eval_strategy="no" if args.no_eval else "steps",
        eval_steps=args.eval_steps,
        report_to="none",
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=None if args.no_eval else val_ds,
        data_collator=collate_pad,
    )

    print("[train_sft] starting trainer.train()...")
    trainer.train()

    # Save final adapter
    final_dir = Path(args.output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"[train_sft] saved final adapter to {final_dir}")


if __name__ == "__main__":
    main()
