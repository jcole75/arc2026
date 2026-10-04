#!/usr/bin/env python3
"""Build the original-4B primary (public 32–34 recipe) with the direct+KGMon fallback.

Base: notebooks/arc2026-nvarc-direct-kgmon-fallback-20261003.ipynb (93k primary, direct fallback).
NVARC changes reproduce our 32.36 submission / the public 33.89 recipe: model sorokin/qwen3_4b_grids15_sft139,
per-task LoRA r=256 alpha=32, 16 color-permutation passes (128 training items per task), 1,200 s per-task
cap. Inference (16 views), rescoring (8 views), lr 5e-5 and the direct fallback are unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from repair_arcsmith_nvarc_runtime_20260925 import put, replace_assignment, source  # noqa: E402
from create_direct_kgmon_fallback_20261003 import assignment_literal, replace_once  # noqa: E402

BASE = ROOT / "notebooks/arc2026-nvarc-direct-kgmon-fallback-20261003.ipynb"
OUTPUT = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-kgmon-20261003.ipynb"
TRAIN_BATCH = 1  # set via --train-batch; 4 is the tested faster option
INFER_PERMUTE = 2  # set via --inference-permute; 1 = 8 views (tested), 2 = 16 views (public recipe)
TRAIN_PERMUTE = 16  # set via --train-permute; 16 = 128 items (public recipe), 1 = 8 items (fast first pass)
KEY_CAP = 1200  # set via --key-cap; per-task seconds
DIRECT_CONCURRENCY = 0  # set via --direct-concurrency; 0 keeps the base notebook's value
MODEL_CANDIDATES = [
    "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1",
    "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1",
    "/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1",
    "/kaggle/input/qwen3_4b_grids15_sft139/Transformers/bfloat16/1",
]


def writefile_cell(nb, name):
    return next(c for c in nb["cells"] if source(c).startswith(f"%%writefile {name}\n"))


def file_hashes(cell):
    body = source(cell).split("\n", 1)[1]
    written = body if body.endswith("\n") else body + "\n"
    return sorted({hashlib.sha256(body.encode()).hexdigest(), hashlib.sha256(written.encode()).hexdigest()})


def build():
    nb = json.loads(BASE.read_text())

    settings_cell = writefile_cell(nb, "settings.py")
    text = source(settings_cell)
    text = replace_once(text, 'MODEL_PATH = "/kaggle/input/models/jcole75/nvarc-qwen3-4b-step93000/transformers/bfloat16/1"\n',
                        "# Original NVARC 4B (sorokin/qwen3_4b_grids15_sft139); Kaggle mounts model sources under either prefix.\n"
                        f"_MODEL_CANDIDATES = {json.dumps(MODEL_CANDIDATES, indent=4)}\n"
                        "MODEL_PATH = next((p for p in _MODEL_CANDIDATES if os.path.isdir(p)), _MODEL_CANDIDATES[0])\n")
    text = replace_once(text, "MAX_SECONDS_PER_KEY = 1320\n", f"MAX_SECONDS_PER_KEY = {KEY_CAP}\n")
    text = replace_once(text, "TRAIN_AUG_PERMUTE_N = 4\n", f"TRAIN_AUG_PERMUTE_N = {TRAIN_PERMUTE}\n")
    if INFER_PERMUTE != 2:  # 8 views (permute 1): holdout30 9/50 vs 9/50 at 16 views, −35% task time (3090, 2026-10-03)
        text = replace_once(text, "INFERENCE_AUG_PERMUTE_N = 2\n", f"INFERENCE_AUG_PERMUTE_N = {INFER_PERMUTE}\n")
        text = text.replace("passes (16 prompts), and 1 rescore pass (8 prompts).",
                            f"passes ({8 * INFER_PERMUTE} prompts), and 1 rescore pass (8 prompts).")
        text = text.replace("This notebook uses 16 training permutation passes (128 items), 2 inference\n",
                            f"This notebook uses {TRAIN_PERMUTE} training permutation passes ({8 * TRAIN_PERMUTE} items), {INFER_PERMUTE} inference\n")
    text = replace_once(text, "# With the defaults: 8 * 4 = 32 training items per source puzzle.\n",
                        "# With the defaults: 8 * 16 = 128 training items per source puzzle (public 32-34 recipe).\n")
    text = replace_once(text, "This notebook uses 4 training permutation passes (32 items), 2 inference\n",
                        "This notebook uses 16 training permutation passes (128 items), 2 inference\n")
    text = replace_once(text, "# Model, LR and augmentation settings follow the 28.89 reference primary.\n",
                        "# Model, LoRA rank, augmentation and per-task cap follow the 32.36 original-4B submission\n"
                        "# (the public 33.89 recipe); LR and inference settings are unchanged.\n")
    put(settings_cell, text)

    solver_cell = writefile_cell(nb, "arc_solver.py")
    text = source(solver_cell)
    text = replace_once(text, "        r=64,\n", "        r=256,\n")
    text = replace_once(text, "        lora_alpha=128,\n", "        lora_alpha=32,\n")
    if TRAIN_BATCH != 1:  # holdout30 arms (93k): batch 4 = 11/50 and 10/50 vs 11/50 and 9/50, 9-13% less task time
        text = replace_once(text, "        per_device_train_batch_size=1,\n",
                            f"        per_device_train_batch_size={TRAIN_BATCH},\n")
    put(solver_cell, text)

    check_cell = next(c for c in nb["cells"] if "expected_runtime_hashes = {" in source(c))
    text = source(check_cell)
    hashes = assignment_literal(text, "expected_runtime_hashes")
    hashes["settings.py"] = file_hashes(settings_cell)
    hashes["arc_solver.py"] = file_hashes(solver_cell)
    text = replace_assignment(text, "expected_runtime_hashes", hashes)
    expected = assignment_literal(text, "expected_primary_settings")
    assert expected["MAX_SECONDS_PER_KEY"] == 1320 and expected["TRAIN_AUG_PERMUTE_N"] == 4 and expected["TRAIN_AUG_COUNT"] == 32
    expected.update(MAX_SECONDS_PER_KEY=KEY_CAP, TRAIN_AUG_PERMUTE_N=TRAIN_PERMUTE, TRAIN_AUG_COUNT=8 * TRAIN_PERMUTE,
                    INFERENCE_AUG_PERMUTE_N=INFER_PERMUTE, INFERENCE_AUG_COUNT=8 * INFER_PERMUTE)
    text = replace_assignment(text, "expected_primary_settings", expected)
    compile(text, "check_cell", "exec")
    put(check_cell, text)

    kaggle_settings_cell = next(c for c in nb["cells"] if source(c).startswith("# Edit these values"))
    settings = assignment_literal(source(kaggle_settings_cell), "SETTINGS")
    settings["run_id"] = settings["run_id"].replace("_direct_kgmon", "_orig4b_direct_kgmon")
    if DIRECT_CONCURRENCY:
        settings["direct_concurrency"] = DIRECT_CONCURRENCY
        settings["max_num_seqs"] = DIRECT_CONCURRENCY
    put(kaggle_settings_cell, replace_assignment(source(kaggle_settings_cell), "SETTINGS", settings))

    header = nb["cells"][0]
    assert header["cell_type"] == "markdown"
    text = source(header)
    text = replace_once(text, "# NVARC + ARCsmith: lowest-quartile KGMon targeting\n",
                        "# NVARC (original 4B, public recipe) + direct-prompt KGMon fallback\n")
    text = replace_once(text, "NVARC runs first with the unchanged submission recipe: 4 training passes x 8\n"
                        "geometry variants = 32 training examples, 16 inference views, 8 rescoring views.\n",
                        "NVARC runs first with the original 4B (`sorokin/qwen3_4b_grids15_sft139`) and the public\n"
                        "recipe: LoRA r=256 alpha=32, 16 training passes x 8 geometry variants = 128 training\n"
                        "examples, 16 inference views, 8 rescoring views, 1,200 s per task.\n")
    put(header, text)
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--train-batch", type=int, default=1)
    ap.add_argument("--inference-permute", type=int, default=2)
    ap.add_argument("--train-permute", type=int, default=16)
    ap.add_argument("--key-cap", type=int, default=1200)
    ap.add_argument("--direct-concurrency", type=int, default=0)
    args = ap.parse_args()
    global TRAIN_BATCH, INFER_PERMUTE, TRAIN_PERMUTE, KEY_CAP, DIRECT_CONCURRENCY
    TRAIN_BATCH = args.train_batch
    INFER_PERMUTE = args.inference_permute
    TRAIN_PERMUTE = args.train_permute
    KEY_CAP = args.key_cap
    DIRECT_CONCURRENCY = args.direct_concurrency
    nb = build()
    args.output.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "cells": len(nb["cells"]), "chars": sum(len(source(c)) for c in nb["cells"])}))


if __name__ == "__main__":
    main()
