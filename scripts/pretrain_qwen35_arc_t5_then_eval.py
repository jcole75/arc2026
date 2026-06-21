#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.pretrain_qwenarc_t5_then_eval import (
    ASSISTANT_ID,
    build_ttt_samples,
    collect_pretrain_batches,
    eval_task_airv,
    maybe_init_wandb,
    train_on_batches,
)
from src.modules.qwen35_arc_t5_model import Qwen35ArcT5ForConditionalGeneration


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain Qwen3.5 ARC-T5 and run hard-N eval.")
    parser.add_argument(
        "--encoder-model-path",
        default="/media/jcole75/8T/arc2026-models/qwen35-arc16/qwen3.5-9b-arc16-textonly",
    )
    parser.add_argument(
        "--decoder-model-path",
        default="/media/jcole75/8T/arc2026-models/qwen35-arc16/qwen3.5-2b-arc16-textonly",
    )
    parser.add_argument("--cache-dir", default="/media/jcole75/8T/hf_cache")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dataset", default="mindware/nvarc-augmented-rebuilt-v2-balanced")
    parser.add_argument("--pretrain-pool-records", type=int, default=50000)
    parser.add_argument("--pretrain-steps", type=int, default=1000)
    parser.add_argument("--pretrain-batch-size", type=int, default=1)
    parser.add_argument("--pretrain-grad-accum", type=int, default=2)
    parser.add_argument("--pretrain-lr", type=float, default=5e-4)
    parser.add_argument("--pretrained-state-path", type=Path, default=None)
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--shuffle-buffer", type=int, default=4096)
    parser.add_argument(
        "--challenges",
        type=Path,
        default=Path("data/arc-agi-1-5_eval_set_100_hard_challenges.json"),
    )
    parser.add_argument(
        "--solutions",
        type=Path,
        default=Path("data/arc-agi-1-5_eval_set_100_hard_solutions.json"),
    )
    parser.add_argument("--task-ids", default="task_11,task_20,task_21")
    parser.add_argument("--color-augs", type=int, default=4)
    parser.add_argument("--geometric-augs", action="store_true")
    parser.add_argument("--airv-use-ttt-perms", action="store_true")
    parser.add_argument("--airv-use-ttt-augs", action="store_true")
    parser.add_argument("--ttt-steps", type=int, default=256)
    parser.add_argument(
        "--ttt-examples",
        type=int,
        default=0,
        help="If >0, override --ttt-steps with ceil(examples / ttt effective batch).",
    )
    parser.add_argument("--ttt-batch-size", type=int, default=1)
    parser.add_argument("--ttt-grad-accum", type=int, default=1)
    parser.add_argument("--ttt-lr", type=float, default=5e-4)
    parser.add_argument("--inference-items", type=int, default=50)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--max-source-tokens", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=930)
    parser.add_argument("--cross-attention-layers", default="upper_half")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--quantize-backbones-4bit", action="store_true")
    parser.add_argument("--output-logit-adapter", action="store_true")
    parser.add_argument("--train-encoder-embeddings", action="store_true")
    parser.add_argument("--train-decoder-embeddings", action="store_true")
    parser.add_argument("--train-lm-head", action="store_true")
    parser.add_argument("--seed", type=int, default=20260616)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.run_name = args.run_name or args.output_dir.name

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.environ.setdefault("HF_HOME", args.cache_dir)
    os.environ.setdefault("HF_HUB_CACHE", str(Path(args.cache_dir) / "hub"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    encoder_path = Path(args.encoder_model_path)
    decoder_path = Path(args.decoder_model_path)
    if not encoder_path.exists():
        raise FileNotFoundError(f"Missing encoder checkpoint: {encoder_path}")
    if not decoder_path.exists():
        raise FileNotFoundError(f"Missing decoder checkpoint: {decoder_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(decoder_path, trust_remote_code=True)
    wandb = maybe_init_wandb(args)

    print(
        f"Loading Qwen3.5 ARC-T5 encoder={encoder_path} decoder={decoder_path}",
        flush=True,
    )
    load_start = time.perf_counter()
    model = Qwen35ArcT5ForConditionalGeneration(
        encoder_model_path=str(encoder_path),
        decoder_model_path=str(decoder_path),
        cross_attention_layers=args.cross_attention_layers,
        torch_dtype=dtype,
        attn_implementation=args.attn_implementation,
        gradient_checkpointing=args.gradient_checkpointing,
        quantize_backbones_4bit=args.quantize_backbones_4bit,
        output_logit_adapter=args.output_logit_adapter,
    )
    if args.quantize_backbones_4bit:
        model.move_trainable_modules_to(device=device, dtype=dtype)
    else:
        model = model.to(device=device, dtype=dtype)
    model.freeze_backbones_for_warmup(
        train_encoder_embeddings=args.train_encoder_embeddings,
        train_decoder_embeddings=args.train_decoder_embeddings,
        train_lm_head=args.train_lm_head,
    )
    if args.quantize_backbones_4bit:
        model.move_trainable_modules_to(device=device, dtype=dtype)
    load_seconds = time.perf_counter() - load_start
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Model loaded in {load_seconds:.1f}s; total_params={total_params:,}; "
        f"trainable={trainable_params:,}",
        flush=True,
    )

    if args.skip_pretrain and args.pretrained_state_path is None:
        raise ValueError("--skip-pretrain requires --pretrained-state-path")

    if args.pretrained_state_path is not None:
        state_path = (
            args.pretrained_state_path
            if args.pretrained_state_path.is_absolute()
            else Path.cwd() / args.pretrained_state_path
        )
        if not state_path.exists():
            raise FileNotFoundError(f"Missing pretrained trainable state: {state_path}")
        print(f"Loading pretrained trainable state: {state_path}", flush=True)
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "state_dict" in payload:
            loaded_state = payload["state_dict"]
            pretrain_stats = payload.get(
                "pretrain_stats",
                {"steps": 0, "loss_first": None, "loss_last": None, "loss_mean": None},
            )
            collect_stats = payload.get("collect_stats", {"seen": 0, "skipped": 0, "kept": 0})
        elif isinstance(payload, dict):
            loaded_state = payload
            pretrain_stats = {"steps": 0, "loss_first": None, "loss_last": None, "loss_mean": None}
            collect_stats = {"seen": 0, "skipped": 0, "kept": 0}
        else:
            raise TypeError(f"Unsupported pretrained state payload type: {type(payload)!r}")
        model.load_trainable_state_dict_cpu(loaded_state)
        pretrained_state = model.trainable_state_dict_cpu()
        checkpoint_path = state_path
        pretrain_seconds = 0.0
        print(f"Restored {len(pretrained_state)} trainable tensors from pretrain checkpoint.", flush=True)
    else:
        needed_batches = args.pretrain_steps * args.pretrain_grad_accum * max(args.pretrain_batch_size, 1)
        print(
            f"Collecting pretrain batches: needed={needed_batches} pool={args.pretrain_pool_records}",
            flush=True,
        )
        pretrain_batches, collect_stats = collect_pretrain_batches(
            args.dataset,
            tokenizer,
            device,
            args.max_source_tokens,
            needed_batches,
            args.pretrain_pool_records,
            args.shuffle_buffer,
            args.seed,
        )
        print(f"Pretrain collection stats: {collect_stats}", flush=True)

        pretrain_start = time.perf_counter()
        pretrain_stats = train_on_batches(
            model,
            pretrain_batches,
            steps=args.pretrain_steps,
            lr=args.pretrain_lr,
            grad_accum=args.pretrain_grad_accum,
            log_every=args.log_every,
            wandb=wandb,
            log_prefix="pretrain",
            batch_size=args.pretrain_batch_size,
        )
        pretrain_seconds = time.perf_counter() - pretrain_start
        pretrained_state = model.trainable_state_dict_cpu()
        checkpoint_path = args.output_dir / "pretrained_trainable_state.pt"
        torch.save(
            {
                "state_dict": pretrained_state,
                "args": vars(args),
                "pretrain_stats": pretrain_stats,
                "collect_stats": collect_stats,
            },
            checkpoint_path,
        )
        print(f"Saved pretrained trainable state: {checkpoint_path}", flush=True)

    challenges_path = args.challenges if args.challenges.is_absolute() else Path.cwd() / args.challenges
    solutions_path = args.solutions if args.solutions.is_absolute() else Path.cwd() / args.solutions
    challenges = json.loads(challenges_path.read_text())
    solutions = json.loads(solutions_path.read_text())
    keys = [item.strip() for item in args.task_ids.split(",") if item.strip()]
    results = []
    results_path = args.output_dir / "results.jsonl"
    results_path.write_text("", encoding="utf-8")
    eval_start = time.perf_counter()
    for index, key in enumerate(keys, start=1):
        print(f"[{index}/{len(keys)}] {key}", flush=True)
        model.load_trainable_state_dict_cpu(pretrained_state)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        task = challenges[key]
        expected = solutions[key][0]
        ttt_samples, ttt_perms = build_ttt_samples(
            task,
            tokenizer,
            device,
            color_augs=args.color_augs,
            seed=args.seed + index,
            max_source_tokens=args.max_source_tokens,
            geometric_augs=args.geometric_augs,
        )
        ttt_effective_batch = max(1, args.ttt_batch_size) * max(1, args.ttt_grad_accum)
        ttt_steps = args.ttt_steps
        if args.ttt_examples and args.ttt_examples > 0:
            ttt_steps = math.ceil(args.ttt_examples / ttt_effective_batch)
        ttt_examples_consumed = ttt_steps * ttt_effective_batch
        print(
            f"    ttt_samples={len(ttt_samples)} ttt_examples_budget={args.ttt_examples or 'steps'} "
            f"ttt_steps={ttt_steps} effective_batch={ttt_effective_batch} "
            f"examples_consumed={ttt_examples_consumed}",
            flush=True,
        )
        ttt_start = time.perf_counter()
        ttt_stats = train_on_batches(
            model,
            ttt_samples,
            steps=ttt_steps,
            lr=args.ttt_lr,
            grad_accum=args.ttt_grad_accum,
            log_every=max(args.log_every, 8),
            wandb=wandb,
            log_prefix=f"ttt/{key}",
            batch_size=args.ttt_batch_size,
        )
        ttt_seconds = time.perf_counter() - ttt_start
        eval_stats = eval_task_airv(
            model,
            tokenizer,
            task,
            expected,
            device,
            inference_items=args.inference_items,
            seed=args.seed + 1000 + index,
            max_new_tokens=args.max_new_tokens,
            eval_batch_size=args.eval_batch_size,
            max_source_tokens=args.max_source_tokens,
            augmentations=ttt_perms if (args.airv_use_ttt_augs or args.airv_use_ttt_perms) else None,
        )
        record = {
            "key": key,
            "ttt_samples": len(ttt_samples),
            "ttt_examples_budget": args.ttt_examples,
            "ttt_optimizer_steps": ttt_steps,
            "ttt_examples_consumed": ttt_examples_consumed,
            "ttt": ttt_stats,
            "ttt_seconds": ttt_seconds,
            "eval": eval_stats,
        }
        results.append(record)
        with results_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"    top1={eval_stats['top1']} top2={eval_stats['top2']} "
            f"topmax={eval_stats['topmax']} pix2={eval_stats['best_pixel_2']:.3f} "
            f"invalid={eval_stats['invalid_generations']} gen_s={eval_stats['seconds']:.1f}",
            flush=True,
        )
        if wandb is not None:
            wandb.log(
                {
                    f"eval/{key}/top1": int(eval_stats["top1"]),
                    f"eval/{key}/top2": int(eval_stats["top2"]),
                    f"eval/{key}/topmax": int(eval_stats["topmax"]),
                    f"eval/{key}/best_pixel_2": eval_stats["best_pixel_2"],
                    f"eval/{key}/invalid_generations": eval_stats["invalid_generations"],
                }
            )
    eval_seconds = time.perf_counter() - eval_start
    top1 = sum(int(row["eval"]["top1"]) for row in results)
    top2 = sum(int(row["eval"]["top2"]) for row in results)
    topmax = sum(int(row["eval"]["topmax"]) for row in results)
    best_pixel_1 = sum(row["eval"]["best_pixel_1"] for row in results) / max(len(results), 1)
    best_pixel_2 = sum(row["eval"]["best_pixel_2"] for row in results) / max(len(results), 1)
    summary = {
        "status": "success",
        "architecture": "Qwen35ArcT5ForConditionalGeneration",
        "encoder_model": str(encoder_path),
        "decoder_model": str(decoder_path),
        "encoding_note": (
            "QwenARC exact 16-token chat tokenizer. Encoder full-attention layers "
            "are bidirectional; Qwen3.5 DeltaNet layers remain directional."
        ),
        "decoder_start_token_id": ASSISTANT_ID,
        "cross_attention_layers": args.cross_attention_layers,
        "train_encoder_embeddings": args.train_encoder_embeddings,
        "train_decoder_embeddings": args.train_decoder_embeddings,
        "train_lm_head": args.train_lm_head,
        "output_logit_adapter": args.output_logit_adapter,
        "pretrain": {
            "steps": args.pretrain_steps,
            "batch_size": args.pretrain_batch_size,
            "grad_accum": args.pretrain_grad_accum,
            "effective_batch": args.pretrain_batch_size * args.pretrain_grad_accum,
            "pool_records": args.pretrain_pool_records,
            "seconds": pretrain_seconds,
            "stats": pretrain_stats,
            "collect_stats": collect_stats,
            "checkpoint_path": str(checkpoint_path),
        },
        "eval": {
            "keys": keys,
            "geometric_augs": args.geometric_augs,
            "airv_use_ttt_augs": args.airv_use_ttt_augs or args.airv_use_ttt_perms,
            "ttt_steps": args.ttt_steps,
            "ttt_examples": args.ttt_examples,
            "ttt_batch_size": args.ttt_batch_size,
            "ttt_grad_accum": args.ttt_grad_accum,
            "ttt_effective_batch": args.ttt_batch_size * args.ttt_grad_accum,
            "inference_items": args.inference_items,
            "eval_batch_size": args.eval_batch_size,
            "seconds": eval_seconds,
            "top1": top1,
            "top2": top2,
            "topmax": topmax,
            "top1_rate": top1 / len(results) if results else math.nan,
            "top2_rate": top2 / len(results) if results else math.nan,
            "topmax_rate": topmax / len(results) if results else math.nan,
            "best_pixel_1_mean": best_pixel_1,
            "best_pixel_2_mean": best_pixel_2,
        },
        "load_seconds": load_seconds,
        "total_params": total_params,
        "trainable_params": trainable_params,
    }
    results_path.write_text("".join(json.dumps(row) + "\n" for row in results), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if wandb is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
