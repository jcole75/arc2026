# %% [markdown]
# # ARC AGI 2026: Qwen 4B & CodeT5 Large Ensembled TTT Pipeline
# **Author**: Antigravity AI
# **Hardware**: 4x NVIDIA L4 GPUs on Kaggle
#
# This script integrates causal Qwen 4B and seq2seq CodeT5 Large models in a multi-GPU TTT pipeline.
# It uses weighted pixel same-shape consensus ensembling to synthesize optimal attempts.
#
# Jupytext percent format is active. You can run this in Kaggle Script Mode, or change it to Notebook Mode.

# %%
# ==============================================================================
# 0. CONFIGURATIONS & HYPERPARAMETERS
# ==============================================================================
from __future__ import annotations

import argparse
import bz2
import copy
import gc
import hashlib
import io
import json
import math
import os
import pickle
import re
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty
from typing import Any, Union

import numpy as np
import torch
import torch.multiprocessing as mp
from datasets import Dataset
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import DataLoader

# -----------------------------------------------------------------------------
# Jupyter Multiprocessing Compatibility Patch
# -----------------------------------------------------------------------------
def write_jupyter_workers() -> bool:
    if "ipykernel" not in sys.modules:
        return False
    try:
        import linecache
        from IPython import get_ipython
        
        # 1. Get code of the currently executing cell
        current_cell_code = ""
        try:
            frame = sys._getframe()
            while frame is not None:
                if frame.f_globals.get("__name__") == "__main__":
                    break
                frame = frame.f_back
            if frame is not None:
                filename = frame.f_code.co_filename
                lines = linecache.getlines(filename)
                if lines:
                    current_cell_code = "".join(lines)
        except Exception:
            pass

        # 2. Get code of all previously completed cells in the session
        completed_cells = []
        ipy = get_ipython()
        if ipy is not None:
            user_ns = ipy.user_ns
            all_inputs = user_ns.get("In", [])
            keywords = {
                "qwen_worker", "codet5_worker", "USE_CONSENSUS_SYNTHESIS",
                "QwenFormatter", "CodeT5Formatter", "apply_runtime_environment",
                "_spawn_phase", "clear_worker_flags", "make_submission"
            }
            for cell in all_inputs:
                if any(kw in cell for kw in keywords):
                    completed_cells.append(cell)

        # 3. Combine and deduplicate
        all_code_blocks = []
        for cell in completed_cells:
            trimmed = cell.strip()
            if trimmed and trimmed not in all_code_blocks:
                all_code_blocks.append(cell)
        
        if current_cell_code and current_cell_code.strip() not in [c.strip() for c in all_code_blocks]:
            all_code_blocks.append(current_cell_code)
            
        if all_code_blocks:
            full_code = "\n\n# %% [markdown]\n# Next Cell\n# %%\n".join(all_code_blocks)
            with open("kaggle_workers.py", "w") as f:
                f.write(full_code)
            
            if "kaggle_workers" in sys.modules:
                del sys.modules["kaggle_workers"]
            
            if "." not in sys.path:
                sys.path.insert(0, ".")
            print(f"*** [Jupyter Patch] Dynamically wrote kaggle_workers.py with {len(all_code_blocks)} code blocks.")
            return True
    except Exception as e:
        print(f"*** [Jupyter Patch Warning] Could not write kaggle_workers.py: {e}")
    return False

# -----------------------------------------------------------------------------
# Global Hardware, Time & Environment Configs
# -----------------------------------------------------------------------------
NUM_GPUS = 4                                                 # 4x L4 GPUs
TOTAL_RUN_SECONDS = 12 * 3600                                # Max Kaggle running time
TIMEOUT_SAFETY_SECONDS = 10 * 60                             # 10 min time safety buffer
MIN_SECONDS_TO_START_GROUP = 120                             # Timeout safety margin to begin TTT group
OMP_NUM_THREADS = 6                                          # Threads per process

# Competition Directory Mapping
COMPETITION_DIR = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
TEST_CHALLENGES_PATH = f"{COMPETITION_DIR}/arc-agi_test_challenges.json"
EVALUATION_CHALLENGES_PATH = f"{COMPETITION_DIR}/arc-agi_evaluation_challenges.json"
EVALUATION_SOLUTIONS_PATH = f"{COMPETITION_DIR}/arc-agi_evaluation_solutions.json"

# Output Locations
OUTPUT_DIR = "/kaggle/inference_outputs"
QWEN_OUTPUT_DIR = f"{OUTPUT_DIR}/qwen"
CODET5_OUTPUT_DIR = f"{OUTPUT_DIR}/codet5"
SUBMISSION_PATH = "submission.json"

# Unsloth/PTXAS Runtime Env Variable Configuration
RUNTIME_ENV = {
    "UNSLOTH_DISABLE_STATISTICS": "1",
    "TRITON_PTXAS_PATH": "/usr/local/cuda/bin/ptxas",
    "OMP_NUM_THREADS": str(OMP_NUM_THREADS),
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

# Shortcut keys for local local local testing (if not in rerun)
EVAL_ONLY_KEYS = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]

# -----------------------------------------------------------------------------
# Qwen 4B Specific Hyperparameters (Causal LM)
# -----------------------------------------------------------------------------
QWEN_MODEL_PATH = "/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1"
QWEN_MAX_SEQ_LENGTH = 8192
QWEN_N_GUESSES = 2
QWEN_MAX_SCORE = None
QWEN_TRAIN_AUG_PERMUTE_N = 16
QWEN_INFERENCE_AUG_PERMUTE_N = 2
QWEN_INFERENCE_PROMPTS_PER_BASE_BATCH = 4
QWEN_KGMON_RESCORING_MODE = "both"
QWEN_SELECTION_ALGORITHM = "score_kgmon"

# Qwen Training and LoRA settings
QWEN_LEARNING_RATE = 2e-5
QWEN_NUM_TRAIN_EPOCHS = 1
QWEN_BATCH_SIZE = 1
QWEN_LORA_R = 256
QWEN_LORA_ALPHA = 32
QWEN_LORA_DROPOUT = 0.0

# -----------------------------------------------------------------------------
# CodeT5 Large Specific Hyperparameters (Seq2Seq LM)
# -----------------------------------------------------------------------------
CODET5_MODEL_PATH = "/kaggle/input/codet5-large"            # Salesforce/codet5-large referenced on Kaggle
CODET5_MAX_SEQ_LENGTH = 2048
CODET5_MAX_TARGET_LENGTH = 550
CODET5_N_GUESSES = 2
CODET5_NUM_BEAMS = 2
CODET5_NUM_RETURN_SEQUENCES = 2
CODET5_LEARNING_RATE = 2e-5
CODET5_NUM_TRAIN_EPOCHS = 1
CODET5_TRAIN_AUG_PERMUTE_N = 16
CODET5_INFERENCE_AUG_PERMUTE_N = 2
CODET5_BATCH_SIZE = 1
CODET5_LORA_ENABLED = True
CODET5_LORA_R = 16
CODET5_LORA_ALPHA = 32
CODET5_LORA_DROPOUT = 0.05

# -----------------------------------------------------------------------------
# Ensembling & Consensus Synthesis Configurations
# -----------------------------------------------------------------------------
USE_CONSENSUS_SYNTHESIS = True
CONSENSUS_POLICY = "agreement_gate"                          # "agreement_gate" or "fusion_diverse"
CONSENSUS_TOP_K = 4
CONSENSUS_MIN_GROUP_SIZE = 2
CONSENSUS_WEIGHT_MODE = "rank"                              # "rank", "votes", "flat", or "score"
CONSENSUS_EXCLUDE_SYMBOLIC_REJECTED = False                 # Disabled by default (symbolic filtering off)

# Threshold Gates for Attempt 2 Consensus
QWEN_MIN_AGREEMENT = 0.0                                     # Allow all Qwen consensus grids by default
CODET5_MIN_AGREEMENT = 0.90                                  # Require high agreement for CodeT5 consensus grids
CODET5_MARGIN = -0.05                                       # Score margin relative to Qwen

# Quality Score Fusion Weights
FUSION_QWEN_WEIGHT = 1.0
FUSION_CODET5_WEIGHT = 1.0
FUSION_BOTH_WEIGHT = 0.0
FUSION_DIVERSE_WINDOW = 16
FUSION_DIVERSITY_PENALTY = 0.6

# Optional runtime robustness knobs.  Defaults preserve the current one-task TTT
# behavior and the Qwen kgmon-rescore amount used by the baseline notebook.
GROUP_SIZE = 1
QWEN_TTT_GROUP_SIZE = GROUP_SIZE
QWEN_INFERENCE_GROUP_SIZE = GROUP_SIZE
CODET5_TTT_GROUP_SIZE = "auto"                               # "auto" splits tasks evenly across GPUs; None puts all on 1 GPU

# Legacy aliases for backward compatibility
TTT_GROUP_SIZE = QWEN_TTT_GROUP_SIZE
INFERENCE_GROUP_SIZE = QWEN_INFERENCE_GROUP_SIZE
MAX_SECONDS_PER_KEY = 1320
MAX_SECONDS_PER_GROUP = None
RESCORE_AUG_PERMUTE_N = 1
RESCORE_AUG_EXACT_COUNT = None
RESCORE_AUG_SEED = None
RESCORE_BATCH_SIZE = 4
RUN_LOCAL_BENCHMARK = True
UNINSTALL_TENSORFLOW = True
FALLBACK_GROUPS_ON_ERROR = True

# %%
# ==============================================================================
# 2. RUNTIME UTILITIES & SYMBOL ENCODING
# ==============================================================================
def apply_runtime_environment() -> None:
    for key, value in RUNTIME_ENV.items():
        if value is not None:
            os.environ.setdefault(key, str(value))

def compute_end_time() -> float:
    return time.time() + TOTAL_RUN_SECONDS - TIMEOUT_SAFETY_SECONDS

def group_timeout_seconds(num_keys: int) -> float | None:
    if MAX_SECONDS_PER_GROUP is not None:
        return float(MAX_SECONDS_PER_GROUP)
    if MAX_SECONDS_PER_KEY is None:
        return None
    return float(MAX_SECONDS_PER_KEY) * max(1, int(num_keys))

def clone_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in state_dict.items()}

def finite_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except Exception:
        return None
    return value if math.isfinite(value) else None

def is_rerun() -> bool:
    val = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()
    return val in {"1", "true", "t", "yes", "y"}

def challenges_path() -> str:
    return TEST_CHALLENGES_PATH if is_rerun() else EVALUATION_CHALLENGES_PATH

def solutions_path() -> str:
    return EVALUATION_SOLUTIONS_PATH

# ------------------------------------------------------------
# Symbol Encoding (Digits <-> Letters) for CodeT5 format
# ------------------------------------------------------------
_DIGITS = "0123456789"
_LETTERS = "abcdefghij"

_SYM_ENABLED_ENV = os.getenv("SYMBOL_ENCODING_ENABLED", "false").strip().lower()
SYMBOL_ENCODING_ENABLED = _SYM_ENABLED_ENV in {"1", "true", "t", "yes", "y"}

def encode_symbol(val: int) -> str:
    if SYMBOL_ENCODING_ENABLED and isinstance(val, int) and 0 <= val < 10:
        return _LETTERS[val]
    return str(val)

def decode_symbols_in_text(text: str) -> str:
    """Map letter symbols back to digits case-insensitively. a->0, b->1..."""
    if not isinstance(text, str):
        text = str(text)
    trans = {}
    for i, ch in enumerate(_LETTERS):
        trans[ord(ch)] = ord(_DIGITS[i])
        trans[ord(ch.upper())] = ord(_DIGITS[i])
    return text.translate(trans)

def is_valid_grid(grid: Any) -> bool:
    if not isinstance(grid, list) or not grid:
        return False
    if not (0 < len(grid) <= 30):
        return False
    if not all(isinstance(row, list) for row in grid):
        return False
    first_row_len = len(grid[0])
    if not (0 < first_row_len <= 30):
        return False
    if not all(len(row) == first_row_len for row in grid):
        return False
    return all(
        isinstance(x, int) and 0 <= x < 10
        for row in grid
        for x in row
    )

def is_valid_prediction(grid: Any) -> bool:
    if grid is None or not is_valid_grid(grid):
        return False
    if len(grid) == 1 and len(grid[0]) == 1 and grid[0][0] == 0:
        return False
    return True

def convert_grid_to_string(grid) -> str:
    """Newline separated rows, digits contiguous."""
    text = ""
    for row in grid:
        for cell in row:
            text += str(int(cell))
        text += "\n"
    return text.strip()

def safe_write_pickle_bz2(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with bz2.BZ2File(tmp, "w") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)

# %%
# ==============================================================================
# 3. FORMATTERS (Qwen Causal vs CodeT5 Seq2Seq)
# ==============================================================================
class QwenFormatter:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def fmt_query(self, query) -> str:
        grid_input = convert_grid_to_string(query[0]["input"])
        return "<|im_start|>user\n" + grid_input + "<|im_end|><|im_start|>assistant\n"

    def fmt_reply(self, reply) -> str:
        return convert_grid_to_string(reply[0]) + "<|im_end|>"

    def fmt_train(self, train, last_is_challenge=False) -> str:
        if last_is_challenge:
            if len(train) == 0:
                return ""
            test = train[-1]
            train = train[:-1]
        else:
            test = None
        text = ""
        for x in train:
            grid_input = convert_grid_to_string(x["input"])
            grid_output = convert_grid_to_string(x["output"])
            text += f"<|im_start|>user\n{grid_input}<|im_end|><|im_start|>assistant\n{grid_output}<|im_end|>"
        if test is not None:
            text += self.fmt_query([test]) + self.fmt_reply([test["output"]])
        return text

    def max_new_tokens(self):
        max_sized_reply = np.zeros([30, 30], dtype=int)
        tokens = self.tokenizer.encode(self.fmt_reply([max_sized_reply]))
        return len(tokens) + 1

    def convert_tokens_to_array(self, tokens, limit_rows=30):
        if len(tokens) < 2:
            return None
        text = self.tokenizer.decode(tokens[:-1])
        try:
            lines = text.strip().split("\n")
            by_rows = [row for row in [[int(x) for x in line if x.isdigit()] for line in lines] if len(row)]
            if len(by_rows) > limit_rows:
                by_rows = by_rows[:limit_rows]
            array = np.array(by_rows, dtype=int)
            if is_valid_prediction(array.tolist()):
                return array
        except Exception:
            pass
        return None


class CodeT5Formatter:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def grid_to_string(self, grid: list[list[int]]) -> str:
        if not is_valid_grid(grid):
            return ""
        return " ".join(["".join(encode_symbol(cell) for cell in row) for row in grid])

    def shape(self, grid: list[list[int]]) -> tuple[int, int]:
        return len(grid), len(grid[0]) if grid else 0

    def output_prefix(self, grid: list[list[int]]) -> str:
        outputnums = []
        for r in grid:
            for sym in r:
                if sym not in outputnums:
                    outputnums.append(sym)
        outputnums = "".join(encode_symbol(sym) for sym in outputnums)
        h, w = self.shape(grid)
        totsiz = w * h + h - 1
        return f"{totsiz} {h} {w} {outputnums} "

    def fmt_train(self, train: list[dict]) -> str:
        prompt = "solve: train"
        valid_count = 0
        for idx, ex in enumerate(train):
            input_str = self.grid_to_string(ex["input"])
            output_str = self.grid_to_string(ex["output"])
            if not input_str or not output_str:
                continue
            valid_count += 1
            prompt += f" input{idx + 1} {input_str}"
            prompt += f" output{idx + 1} {self.output_prefix(ex['output'])}{output_str}."
        if valid_count == 0:
            prompt += " [no_valid_train_examples]"
        return prompt

    def fmt_query(self, test_input: list[list[int]]) -> str:
        test_input_str = self.grid_to_string(test_input)
        if test_input_str:
            return f" test tinput1 {test_input_str} toutput1 "
        return " test tinput1 [invalid_grid] toutput1 "

    def fmt_target(self, test_output: list[list[int]]) -> str:
        return f"{self.output_prefix(test_output)}{self.grid_to_string(test_output)}."

    def fmt_full(self, train: list[dict], test_input: list[list[int]], test_output: list[list[int]] | None = None) -> str:
        prompt = self.fmt_train(train) + self.fmt_query(test_input)
        if test_output is not None:
            prompt += self.fmt_target(test_output)
        return prompt

# ------------------------------------------------------------
# CodeT5 Output Text Grid Parser
# ------------------------------------------------------------
def _strip_generation_text(output: str) -> str:
    raw = "" if output is None else str(output)
    for sentinel in ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "</s>", "<pad>"):
        raw = raw.replace(sentinel, " ")
    return decode_symbols_in_text(raw).replace("\r\n", "\n").replace("\r", "\n")

def _valid_grid_or_none(rows: list[list[int]]) -> list[list[int]] | None:
    if is_valid_prediction(rows):
        return [[int(c) for c in row] for row in rows]
    return None

def output_to_grid(output: str) -> list[list[int]] | None:
    """Parse CodeT5 compact output back into an ARC grid.

    Primary format: ``<total> <height> <width> <unique_digits> row1 row2 ... .``
    Fallback: consistent digit rows, without padding malformed rows.  Padding
    ragged rows is dangerous for ARC because it silently fabricates structure.
    """
    try:
        text = _strip_generation_text(output)
        before_period = text.split(".", 1)[0]
        tokens = re.findall(r"[0-9]+", before_period)

        # Strict header parse.  The fourth token is the unique digit list.
        if len(tokens) >= 4:
            total = int(tokens[0])
            h = int(tokens[1])
            w = int(tokens[2])
            if 1 <= h <= 30 and 1 <= w <= 30:
                row_tokens = tokens[4:]
                rows = []
                if len(row_tokens) >= h and all(len(tok) == w for tok in row_tokens[:h]):
                    rows = [[int(ch) for ch in tok[:w]] for tok in row_tokens[:h]]
                elif row_tokens and len("".join(row_tokens)) >= h * w:
                    flat = "".join(row_tokens)[:h * w]
                    rows = [[int(ch) for ch in flat[r * w:(r + 1) * w]] for r in range(h)]
                parsed = _valid_grid_or_none(rows)
                if parsed is not None:
                    return parsed

        # Fallback: keep only consistent digit groups from the generated text.
        groups = re.findall(r"[0-9]+", before_period)
        if len(groups) > 4:
            groups = groups[4:]
        if groups:
            width_counts = Counter(len(g) for g in groups if len(g) <= 30)
            if width_counts:
                width = width_counts.most_common(1)[0][0]
                rows = [[int(ch) for ch in g] for g in groups if len(g) == width]
                parsed = _valid_grid_or_none(rows[:30])
                if parsed is not None:
                    return parsed
        return None
    except Exception:
        return None

def output_to_string(output: str) -> str:
    grid = output_to_grid(output)
    if grid is None:
        return ""
    return " ".join("".join(str(c) for c in row) for row in grid)

# %%
# ==============================================================================
# 4. DATASET & AUGMENTATIONS
# ==============================================================================
def permute_mod(a, descriptor, invert=False):
    permutation = [int(i) for i in descriptor if str(i).isdigit()]
    assert sorted(permutation) == list(range(10))
    a = np.asarray(a)
    if a.ndim == 3:
        if not invert:
            permutation = np.argsort(permutation)
        a = a[..., permutation]
    else:
        assert a.ndim == 2
        if invert:
            permutation = np.argsort(permutation)
        a = np.asarray(permutation)[a]
    return a

def permute_rnd_all_(query):
    permutation = np.random.permutation(10).tolist()
    return "permute" + "".join(map(str, permutation))


class ArcDataset:
    @staticmethod
    def forward_mod(a, key, use_perm=True):
        if a is None:
            return a
        for op in key.split(".")[1:]:
            if op == "rot90":
                a = np.rot90(a)
            elif op == "transpose":
                a = np.swapaxes(a, 0, 1)
            elif op.startswith("permute"):
                a = permute_mod(a, op, invert=False) if use_perm else a
            elif op.startswith("copy"):
                a = np.copy(a)
        return a

    @staticmethod
    def invert_mod(a, key, inv_perm=True):
        if a is None:
            return a
        for op in key.split(".")[1:][::-1]:
            if op == "rot90":
                a = np.rot90(a, k=3)
            elif op == "transpose":
                a = np.swapaxes(a, 0, 1)
            elif op.startswith("permute"):
                a = permute_mod(a, op, invert=True) if inv_perm else a
            elif op.startswith("copy"):
                a = np.copy(a)
        return a

    def __init__(self, queries, replies=None, keys=None, is_orig=False):
        replies = {} if replies is None else replies
        if keys is not None:
            keys = [k for k in keys if k is not None]
        self.queries = queries if keys is None else {k: queries[k] for k in keys}
        self.replies = replies if keys is None else {k: replies[k] for k in keys if k in replies}
        self.is_orig = is_orig
        self.keys = sorted(queries.keys()) if keys is None else keys
        self.transposed_dataset = None

    def change_keys(self, keys, keep_flags=False):
        flags = dict(is_orig=self.is_orig) if keep_flags else {}
        return self.__class__(queries=self.queries, replies=self.replies, keys=keys, **flags)

    @classmethod
    def from_file(cls, queries_file, keys=None):
        with open(queries_file) as f:
            queries = f.read()
        return cls(queries=json.loads(queries), is_orig=True, keys=keys)

    def load_replies(self, replies_file):
        print(f"*** Load solutions from '{replies_file}'...")
        with open(replies_file) as f:
            replies = f.read()
        replies_parsed = json.loads(replies)
        self.replies = {k: replies_parsed[k] for k in self.keys if k in replies_parsed}
        return self

    def split_multi_replies(self):
        key_indices = [(k, i) for k in self.keys for i in range(len(self.queries[k]["test"]))]
        return self.__class__(
            keys=[f"{k}_{i}" for k, i in key_indices],
            queries={f"{k}_{i}": {"train": self.queries[k]["train"], "test": [self.queries[k]["test"][i]]} for k, i in key_indices},
            replies={f"{k}_{i}": [self.replies[k][i]] for k, i in key_indices if k in self.replies},
        )

    def shuffled(self):
        return self.__class__(queries=self.queries, replies=self.replies, keys=np.random.permutation(self.keys).tolist())

    def append(*datasets):
        if not datasets:
            return ArcDataset(queries={}, replies={}, keys=[])
        return datasets[0].__class__(
            queries={k: v for d in datasets for k, v in d.queries.items()},
            replies={k: v for d in datasets for k, v in d.replies.items()},
            keys=[k for d in datasets for k in d.keys],
        )

    def mod_single(self, mod_func, descriptor, i, keep_key, inputs_only):
        queries = {}
        replies = {}
        keys = []
        for k0 in self.keys:
            desc = (("copy{i}" if mod_func is np.copy else mod_func.__name__) if descriptor is None else descriptor if isinstance(descriptor, str) else descriptor(self.queries[k0])).format(i=i)
            func = lambda a, d: np.asarray(mod_func(a) if descriptor is None else mod_func(a, d)).tolist()
            k1 = k0 if keep_key else f"{k0}.{'I' if inputs_only else ''}{desc}"
            keys.append(k1)
            queries[k1] = {m: [{t: (func(a, desc) if t == "input" or not inputs_only else a) for t, a in x.items()} for x in e] for m, e in self.queries[k0].items()}
            if k0 in self.replies:
                replies[k1] = [func(a, desc) for a in self.replies[k0]]
        return self.__class__(queries=queries, replies=replies, keys=keys)

    def mod(self, mod_func, descriptor=None, n=1, stack=None, keep=False, keep_key=False, shuffle=False, join=True, inputs_only=False):
        assert not (keep and keep_key)
        cur = self
        ret = [cur.shuffled() if shuffle else cur] if keep else []
        if stack is None:
            stack = mod_func.__name__.startswith("rot")
        for i in range(n):
            cur = (cur if stack else self).mod_single(mod_func, descriptor, i=i, keep_key=keep_key, inputs_only=inputs_only)
            ret.append(cur.shuffled() if shuffle else cur)
        return self.__class__.append(*ret) if join else ret

    def get(self, key, formatter):
        train = formatter.fmt_train(self.queries[key]["train"])
        query = formatter.fmt_query(self.queries[key]["test"])
        reply = formatter.fmt_reply(self.replies[key]) if key in self.replies else ""
        text = train + query + reply if reply else formatter.fmt_train(self.queries[key]["train"], last_is_challenge=True)
        return dict(key=key, train=train, query=query, reply=reply, input=train + query, text=text)

    def as_list(self, formatter):
        return [self.get(key, formatter) for key in self.keys]

    def get_length(self, key, formatter, name, max_of_transposed=False):
        datasets = [self]
        if max_of_transposed:
            if self.transposed_dataset is None:
                self.transposed_dataset = self.mod(np.transpose, keep=False, keep_key=True)
            datasets.append(self.transposed_dataset)
        return max(len(formatter.tokenizer.encode(ds.get(key, formatter=formatter)[name])) for ds in datasets)

    def cut_to_len(self, formatter, name, max_len, from_end=False):
        temp_ds = self.change_keys(self.keys)
        new_keys = []
        new_queries = {}
        new_replies = {}
        for original_key in self.keys:
            key = original_key
            reply = temp_ds.replies.get(key)
            while max_len < temp_ds.get_length(key, formatter=formatter, name=name):
                query = temp_ds.queries[key]
                if len(query.get("train", [])) <= 1:
                    break
                if not key.split(".")[-1].startswith("ex"):
                    key = f"{key}.ex{''.join(map(str, range(len(query['train']))))}"
                key_split = key.split(".")
                assert key_split[-1].startswith("ex")
                current_ex = key_split[-1][2:]
                next_ex = current_ex[:-1] if from_end else current_ex[1:]
                key = ".".join(key_split[:-1] + [f"ex{next_ex}"])
                temp_ds.queries[key] = {k: ((v[:-1] if from_end else v[1:]) if k == "train" else v) for k, v in query.items()}
                if reply is not None:
                    temp_ds.replies[key] = reply
            new_keys.append(key)
            new_queries[key] = temp_ds.queries[key]
            if reply is not None:
                new_replies[key] = reply
        return self.__class__(keys=new_keys, queries=new_queries, replies=new_replies)

    def shuffle_ex(self, perm=None, keep_max=None):
        new_keys = []
        new_queries = {}
        new_replies = {}
        for key in self.keys:
            n = len(self.queries[key]["train"])
            if n == 0:
                p = np.array([], dtype=int)
            else:
                p = np.random.permutation(n) if perm is None else np.asarray(perm)
            if keep_max is not None:
                p = p[:keep_max]
            sep = "-" if len(p) and p.max() > 9 else ""
            new_key = f"{key}.ex" + sep.join(map(str, p.tolist()))
            new_keys.append(new_key)
            new_queries[new_key] = {k: (np.array(v, dtype=object)[p].tolist() if k == "train" else v) for k, v in self.queries[key].items()}
            if key in self.replies:
                new_replies[new_key] = self.replies[key]
        return self.__class__(queries=new_queries, replies=new_replies, keys=new_keys)

    def augment(self, n=1, shfl_keys=False, seed=42):
        np.random.seed(seed)
        d = self
        d = d.mod(np.transpose, keep=True)
        d = d.mod(np.rot90, n=3, keep=True)
        d = d.mod(permute_mod, permute_rnd_all_, n=n, shuffle=shfl_keys, keep=False)
        d = d.shuffle_ex()
        return d

    def augment_count(self, exact_count=None, permute_n=1, shfl_keys=False, seed=42):
        if exact_count is None:
            return self.augment(n=permute_n, shfl_keys=shfl_keys, seed=seed)
        exact_count = int(exact_count)
        permute_n_needed = max(1, math.ceil(exact_count / 8))
        augmented = self.augment(n=permute_n_needed, shfl_keys=shfl_keys, seed=seed)
        counts = {key: 0 for key in self.keys}
        selected_keys = []
        for augmented_key in augmented.keys:
            base_key = augmented_key.split(".", 1)[0]
            if base_key in counts and counts[base_key] < exact_count:
                selected_keys.append(augmented_key)
                counts[base_key] += 1
        return augmented.change_keys(selected_keys)

    def get_submission(self, results=None):
        submission = {k: [{f"attempt_{i+1}": [[0]] for i in range(2)} for _ in range(len(self.queries[k]["test"]))] for k in self.keys}
        if results is not None:
            for k, v in results.items():
                try:
                    base_id, base_nr = k.rsplit("_", 1)
                    target_dict = submission[base_id][int(base_nr)]
                except Exception as exc:
                    print(f"Skipping malformed result key {k!r}: {exc}")
                    continue
                for i, g in enumerate(v[:len(target_dict)]):
                    target_dict[f"attempt_{i+1}"] = np.asarray(g).tolist()
        return submission

    def validate_submission(self, submission):
        score = 0.0
        for k, v in self.replies.items():
            for i, r in enumerate(v):
                for attempt in ("attempt_1", "attempt_2"):
                    try:
                        if np.array_equal(r, submission[k][i][attempt]):
                            score += 1.0 / max(1, len(v))
                            break
                    except Exception:
                        pass
        return score

# %%
# ==============================================================================
# 5. MULTI-MODEL CONSENSUS SYNTHESIS ENSEMBLER
# ==============================================================================
@dataclass
class ConsensusCandidate:
    grid: list[list[int]]
    first_seen: int
    votes: int = 0
    qwen_votes: int = 0
    codet5_votes: int = 0
    qwen_aug_scores: list[float] = field(default_factory=list)     # lower is better
    qwen_beam_scores: list[float] = field(default_factory=list)    # lower is better
    codet5_scores: list[float] = field(default_factory=list)       # higher is better
    qwen_selection_ranks: list[int] = field(default_factory=list)
    codet5_selection_ranks: list[int] = field(default_factory=list)
    samples: list[dict[str, Any]] = field(default_factory=list)
    source_labels: set[str] = field(default_factory=set)
    symbolic_rejected: bool = False
    q_rank_score: float = 0.0
    c_rank_score: float = 0.0


def _grid_key(grid: Any) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0]) if grid else 0


def _normalize_grid(grid: Any) -> list[list[int]] | None:
    if hasattr(grid, "tolist"):
        grid = grid.tolist()
    if not isinstance(grid, list) or not grid:
        return None
    rows = []
    width = None
    for row in grid:
        if hasattr(row, "tolist"):
            row = row.tolist()
        if not isinstance(row, list) or not row:
            return None
        if width is None:
            width = len(row)
        elif len(row) != width:
            return None
        clean = []
        for cell in row:
            if isinstance(cell, (bool, np.bool_)):
                return None
            if not isinstance(cell, (int, np.integer)):
                return None
            value = int(cell)
            if not (0 <= value <= 9):
                return None
            clean.append(value)
        rows.append(clean)
    return rows if is_valid_prediction(rows) else None


def _score_aug_values(sample: dict[str, Any]) -> list[float]:
    values = sample.get("score_aug")
    if values is None or len(values) == 0:
        beam = finite_float_or_none(sample.get("beam_score"))
        return [beam if beam is not None else 999.0]
    out = []
    for value in values:
        f = finite_float_or_none(value)
        if f is not None:
            out.append(f)
    return out or [999.0]


def _same_shape_pixel_similarity(a: list[list[int]], b: list[list[int]]) -> float:
    if _shape(a) != _shape(b):
        return 0.0
    h, w = _shape(a)
    area = h * w
    if area <= 0:
        return 0.0
    matches = sum(1 for r_idx in range(h) for c_idx in range(w) if int(a[r_idx][c_idx]) == int(b[r_idx][c_idx]))
    return matches / area


def _candidate_score(cand: ConsensusCandidate, source: str | None = None) -> float:
    """Higher-is-better quality, with Qwen kgmon semantics preserved."""
    if source == "qwen":
        if cand.qwen_selection_ranks:
            return -float(min(cand.qwen_selection_ranks))
        if cand.qwen_aug_scores:
            return float(cand.qwen_votes) - float(np.mean(cand.qwen_aug_scores))
        if cand.qwen_beam_scores:
            return -float(np.mean(cand.qwen_beam_scores))
        return float(cand.qwen_votes)
    if source == "codet5":
        if cand.codet5_selection_ranks:
            return -float(min(cand.codet5_selection_ranks))
        if cand.codet5_scores:
            return float(max(cand.codet5_scores))
        return float(cand.codet5_votes)
    return max(_candidate_score(cand, "qwen"), _candidate_score(cand, "codet5"), float(cand.votes))


def _candidate_allowed(cand: ConsensusCandidate) -> bool:
    return (not CONSENSUS_EXCLUDE_SYMBOLIC_REJECTED) or (not cand.symbolic_rejected)


def _assign_rank_scores(candidates: list[ConsensusCandidate]) -> None:
    for source, attr in (("qwen", "q_rank_score"), ("codet5", "c_rank_score")):
        pool = [c for c in candidates if source in c.source_labels and _candidate_allowed(c)]
        if not pool:
            pool = [c for c in candidates if _candidate_allowed(c)] or list(candidates)
        ranked = sorted(pool, key=lambda c: (-_candidate_score(c, source), c.first_seen))
        denom = max(1, len(ranked) - 1)
        for idx, cand in enumerate(ranked):
            setattr(cand, attr, 1.0 - idx / denom)


def _ranked_source(candidates: list[ConsensusCandidate], source: str) -> list[ConsensusCandidate]:
    pool = [c for c in candidates if source in c.source_labels and _candidate_allowed(c)]
    if not pool:
        pool = [c for c in candidates if _candidate_allowed(c)] or list(candidates)
    attr = "q_rank_score" if source == "qwen" else "c_rank_score"
    return sorted(pool, key=lambda c: (-float(getattr(c, attr)), -_candidate_score(c, source), c.first_seen))


def _quality_score(cand: ConsensusCandidate) -> float:
    return max(cand.q_rank_score, cand.c_rank_score, _fusion_score(cand))


def _fusion_score(cand: ConsensusCandidate) -> float:
    return (
        FUSION_QWEN_WEIGHT * cand.q_rank_score
        + FUSION_CODET5_WEIGHT * cand.c_rank_score
        + FUSION_BOTH_WEIGHT * float("qwen" in cand.source_labels and "codet5" in cand.source_labels)
    )


def _rank_fusion_diverse(candidates: list[ConsensusCandidate]) -> list[ConsensusCandidate]:
    pool = [cand for cand in candidates if _candidate_allowed(cand)] or list(candidates)
    ranked = sorted(pool, key=lambda c: (-_fusion_score(c), c.first_seen))
    if len(ranked) <= 2:
        return ranked
    first = ranked[0]
    window = ranked[1 : min(len(ranked), max(2, FUSION_DIVERSE_WINDOW))]
    second = max(
        window,
        key=lambda c: (
            _fusion_score(c) - FUSION_DIVERSITY_PENALTY * _same_shape_pixel_similarity(first.grid, c.grid),
            -c.first_seen,
        ),
    )
    return [first, second] + [cand for cand in ranked[1:] if cand is not second]


def _weight(cand: ConsensusCandidate, mode: str) -> float:
    mode = str(mode or "rank").lower()
    if mode == "votes":
        return float(max(1, cand.votes, len(cand.samples)))
    if mode == "score":
        return max(0.01, _quality_score(cand) + 0.01)
    if mode == "flat":
        return 1.0
    return math.exp(3.0 * max(cand.q_rank_score, cand.c_rank_score))


def _consensus_candidates(ranked: list[ConsensusCandidate], top_k: int, mode: str, min_group_size: int) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for cand in ranked:
        if is_valid_prediction(cand.grid) and _candidate_allowed(cand):
            groups[_shape(cand.grid)].append(cand)
    out = []
    seen = set()
    for shape, group in groups.items():
        group = sorted(group, key=_quality_score, reverse=True)[:max(1, int(top_k))]
        if len(group) < max(1, int(min_group_size)):
            continue
        h, w = shape
        grid = []
        cell_agreement = 0.0
        for r in range(h):
            row = []
            for c in range(w):
                counts = Counter()
                for cand in group:
                    counts[int(cand.grid[r][c])] += _weight(cand, mode)
                total = sum(counts.values()) or 1.0
                color, weight = counts.most_common(1)[0]
                row.append(int(color))
                cell_agreement += float(weight) / float(total)
            grid.append(row)
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        weight_sum = sum(_weight(cand, mode) for cand in group)
        agreement = cell_agreement / max(1, h * w)
        out.append({
            "grid": grid,
            "shape": list(shape),
            "group_size": len(group),
            "score": float(weight_sum * agreement / max(1, h * w)),
            "agreement": float(agreement),
        })
    return sorted(out, key=lambda row: (row["score"], row["agreement"], row["group_size"]), reverse=True)


def _dedupe_grids(grids: list[Any]) -> list[list[list[int]]]:
    out = []
    seen = set()
    for grid in grids:
        grid = _normalize_grid(grid)
        if grid is None:
            continue
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        out.append(grid)
    return out


def _build_unique_candidates(predictions: list[Any]) -> list[ConsensusCandidate]:
    grouped: dict[tuple[tuple[int, ...], ...], ConsensusCandidate] = {}
    first_seen = 0
    for pred_item in predictions:
        if not isinstance(pred_item, dict):
            continue
        grid = _normalize_grid(pred_item.get("solution", pred_item.get("grid")))
        if grid is None:
            continue
        key = _grid_key(grid)
        if key not in grouped:
            grouped[key] = ConsensusCandidate(grid=grid, first_seen=first_seen)
            first_seen += 1
        cand = grouped[key]
        cand.votes += 1
        source = str(pred_item.get("model_source", "unknown")).lower()
        cand.source_labels.add(source)
        cand.samples.append(pred_item)
        if source == "qwen":
            cand.qwen_votes += 1
            cand.qwen_aug_scores.extend(_score_aug_values(pred_item))
            beam = finite_float_or_none(pred_item.get("beam_score"))
            if beam is not None:
                cand.qwen_beam_scores.append(beam)
            rank = pred_item.get("selection_rank")
            if rank is not None:
                cand.qwen_selection_ranks.append(int(rank))
        elif source == "codet5":
            cand.codet5_votes += 1
            score = finite_float_or_none(pred_item.get("score"))
            if score is None:
                score = finite_float_or_none(pred_item.get("beam_score"))
            if score is not None:
                cand.codet5_scores.append(score)
            rank = pred_item.get("selection_rank")
            if rank is not None:
                cand.codet5_selection_ranks.append(int(rank))
        if pred_item.get("symbolic_rejected"):
            cand.symbolic_rejected = True
    candidates = list(grouped.values())
    _assign_rank_scores(candidates)
    return candidates


def synthesize_ensemble_attempts(predictions: list[Any]) -> tuple[list[list[list[int]]], dict[str, Any]]:
    candidates = _build_unique_candidates(predictions)
    if not candidates:
        return [[[0]], [[0]]], {"enabled": False, "reason": "no_candidates"}

    qwen_ranked = _ranked_source(candidates, "qwen")
    codet5_ranked = _ranked_source(candidates, "codet5")
    fusion_ranked = _rank_fusion_diverse(candidates)

    if not USE_CONSENSUS_SYNTHESIS:
        ranked_grids = _dedupe_grids([c.grid for c in qwen_ranked] + [c.grid for c in codet5_ranked] + [c.grid for c in fusion_ranked])
        while len(ranked_grids) < 2:
            ranked_grids.append([[0]])
        return ranked_grids[:2], {"enabled": False, "reason": "disabled", "candidate_count": len(candidates)}

    # Preserve the strongest Qwen/kgmon grid in attempt_1 whenever Qwen exists.
    slot1_cand = qwen_ranked[0] if any("qwen" in c.source_labels for c in qwen_ranked) else (fusion_ranked[0] if fusion_ranked else candidates[0])
    slot1 = copy.deepcopy(slot1_cand.grid)

    qwen_consensus = _consensus_candidates(qwen_ranked, top_k=CONSENSUS_TOP_K, mode=CONSENSUS_WEIGHT_MODE, min_group_size=CONSENSUS_MIN_GROUP_SIZE)
    codet5_consensus = _consensus_candidates(codet5_ranked, top_k=CONSENSUS_TOP_K, mode=CONSENSUS_WEIGHT_MODE, min_group_size=CONSENSUS_MIN_GROUP_SIZE)

    options: list[tuple[str, list[list[int]], float]] = []
    if CONSENSUS_POLICY == "fusion_diverse":
        if qwen_consensus and float(qwen_consensus[0]["agreement"]) >= QWEN_MIN_AGREEMENT:
            options.append(("qwen_consensus", qwen_consensus[0]["grid"], float(qwen_consensus[0]["agreement"])))
        if len(fusion_ranked) > 1:
            options.append(("fusion_diverse", fusion_ranked[1].grid, _fusion_score(fusion_ranked[1])))
    else:
        if qwen_consensus and float(qwen_consensus[0]["agreement"]) >= QWEN_MIN_AGREEMENT:
            options.append(("qwen_consensus", qwen_consensus[0]["grid"], float(qwen_consensus[0]["agreement"])))
        if codet5_consensus and float(codet5_consensus[0]["agreement"]) >= CODET5_MIN_AGREEMENT:
            options.append(("codet5_consensus", codet5_consensus[0]["grid"], float(codet5_consensus[0]["agreement"]) + CODET5_MARGIN))
        options.sort(key=lambda item: item[2], reverse=True)

    ranked_grids = _dedupe_grids(
        [slot1]
        + [grid for _source, grid, _score in options]
        + [cand.grid for cand in qwen_ranked[1:]]
        + [cand.grid for cand in codet5_ranked]
        + [cand.grid for cand in fusion_ranked]
    )
    while len(ranked_grids) < 2:
        ranked_grids.append([[0]])

    selected_source = "fallback"
    if len(ranked_grids) > 1:
        selected_source = next((source for source, grid, _score in options if _grid_key(grid) == _grid_key(ranked_grids[1])), "fallback")
    info = {
        "enabled": True,
        "policy": CONSENSUS_POLICY,
        "candidate_count": len(candidates),
        "qwen_candidate_count": len([c for c in candidates if "qwen" in c.source_labels]),
        "codet5_candidate_count": len([c for c in candidates if "codet5" in c.source_labels]),
        "slot2_source": selected_source,
        "qwen_consensus_agreement": qwen_consensus[0]["agreement"] if qwen_consensus else None,
        "codet5_consensus_agreement": codet5_consensus[0]["agreement"] if codet5_consensus else None,
    }
    return ranked_grids[:2], info

# %%
# ==============================================================================
# 6. PHASE 1: QWEN 4B TRAINING & INFERENCE LOOP (UNSLOTH)
# ==============================================================================
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import DataCollatorForLanguageModeling, TrainerCallback

FastLanguageModel = None
UnslothTrainingArguments = None
UnslothFixedTrainer = None

class TimeoutCallback(TrainerCallback):
    def __init__(self, end_time: float):
        self.end_time = end_time

    def on_step_begin(self, args, state, control, **kwargs):
        if time.time() >= self.end_time:
            control.should_training_stop = True
        return control

    def on_substep_end(self, args, state, control, **kwargs):
        if time.time() >= self.end_time:
            control.should_training_stop = True
        return control


def get_unsloth_runtime():
    """Import Unsloth after each spawned worker has set CUDA_VISIBLE_DEVICES."""
    global FastLanguageModel, UnslothTrainingArguments, UnslothFixedTrainer
    if FastLanguageModel is not None:
        return FastLanguageModel, UnslothFixedTrainer, UnslothTrainingArguments

    from unsloth import FastLanguageModel as _FastLanguageModel
    from unsloth import UnslothTrainer as _UnslothTrainer
    from unsloth import UnslothTrainingArguments as _UnslothTrainingArguments

    class _UnslothFixedTrainer(_UnslothTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if self.label_smoother is not None and "labels" in inputs:
                labels = inputs.pop("labels")
            else:
                labels = None
            outputs = model(**inputs)
            if labels is not None:
                unwrapped_model = self.accelerator.unwrap_model(model)
                if hasattr(unwrapped_model, "_get_name") and "unsloth" in unwrapped_model._get_name().lower():
                    loss = self.label_smoother(outputs, labels, shift_labels=True)
                else:
                    loss = self.label_smoother(outputs, labels)
            else:
                loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
            if hasattr(loss, "clone"):
                loss = loss.clone()
            if self.accelerator.num_processes > 1:
                loss = loss * self.accelerator.num_processes
            return (loss, outputs) if return_outputs else loss

    FastLanguageModel = _FastLanguageModel
    UnslothTrainingArguments = _UnslothTrainingArguments
    UnslothFixedTrainer = _UnslothFixedTrainer
    return FastLanguageModel, UnslothFixedTrainer, UnslothTrainingArguments


class QwenDataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):
    def torch_call(self, examples: list[Union[list[int], Any, dict[str, Any]]]) -> dict[str, Any]:
        batch = super().torch_call(examples)
        for i in range(len(examples)):
            labels = batch["input_ids"][i].clone()
            user_start_idx = np.where(labels == 11)[0].tolist()
            assistant_start_idx = np.where(labels == 12)[0].tolist()
            start_idx = sorted(user_start_idx + assistant_start_idx)
            end_idx = np.where(labels == 15)[0]
            batch["labels"][i, :] = -100
            for j, (start, end) in enumerate(zip(start_idx, end_idx)):
                assert start < end
                if j % 2 == 1:
                    start += 2
                    end += 1
                    batch["labels"][i, start:end] = labels[start:end]
        return batch

def stable_seed(text: str, modulo: int = 1024**2) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16) % modulo

@torch.no_grad()
def turbo_dfs(model, logits, max_new_tokens, max_score, scores, pos, cache, attention_mask, start_time, end_time) -> dict:
    n = logits.size(0)
    nll = torch.tensor(scores, dtype=torch.bfloat16).view(n, 1) - logits.float().cpu().log_softmax(-1)
    suffixes = defaultdict(list)
    candidates = {}
    tokens_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15]
    for i in range(n):
        candidates[i] = []
        for t in tokens_list:
            score = nll[i, t].item()
            if score < max_score:
                if t == 15:
                    suffixes[i].append((score, [t]))
                elif max_new_tokens > 1:
                    candidates[i].append((score, t))
        candidates[i] = sorted(candidates[i], key=lambda x: x[0])
    while time.time() - start_time < 540 and time.time() < end_time:
        batch_tokens = []
        batch_scores = []
        num_alive_beams = 0
        for i in range(n):
            if len(candidates[i]) == 0:
                batch_tokens.append(13)
                batch_scores.append(1000)
            else:
                score, t = candidates[i].pop(0)
                batch_tokens.append(t)
                batch_scores.append(score)
                num_alive_beams += 1
        if num_alive_beams == 0:
            break
        next_attention_mask = torch.cat([attention_mask, torch.ones((n, 1), device=model.device, dtype=attention_mask.dtype)], dim=1)
        if not torch.is_tensor(pos):
            pos_tensor = torch.full((n,), int(pos), device=model.device, dtype=torch.long)
        else:
            pos_tensor = pos.to(device=model.device, dtype=torch.long).view(n)
        outputs = model(
            input_ids=torch.tensor(batch_tokens, device=model.device, dtype=torch.long).view(-1, 1),
            attention_mask=next_attention_mask,
            position_ids=pos_tensor.view(n, 1),
            past_key_values=cache,
            return_dict=True,
            use_cache=True,
        )
        next_suffixes = turbo_dfs(
            model,
            logits=outputs.logits[:, -1],
            max_new_tokens=max_new_tokens - 1,
            max_score=max_score,
            scores=batch_scores,
            pos=pos_tensor + 1,
            cache=outputs.past_key_values,
            attention_mask=next_attention_mask,
            start_time=start_time,
            end_time=end_time,
        )
        for batch_id, beams in next_suffixes.items():
            for score, suffix_tokens in beams:
                suffix_tokens.insert(0, batch_tokens[batch_id])
                suffixes[batch_id].append((score, suffix_tokens))
    return suffixes

@torch.no_grad()
def inference_turbo_dfs(model, prefix_tokens, max_new_tokens, max_score, end_time):
    if not prefix_tokens:
        return []
    lengths = torch.tensor([len(tokens) for tokens in prefix_tokens], device=model.device, dtype=torch.long)
    max_len = int(lengths.max().item())
    padded = []
    masks = []
    for tokens in prefix_tokens:
        pad_len = max_len - len(tokens)
        padded.append([13] * pad_len + tokens)
        masks.append([0] * pad_len + [1] * len(tokens))
    input_ids = torch.tensor(padded, device=model.device, dtype=torch.long)
    attention_mask = torch.tensor(masks, device=model.device, dtype=torch.long)
    position_ids = attention_mask.cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        return_dict=True,
        use_cache=True,
    )
    suffixes = turbo_dfs(
        model,
        logits=outputs.logits[:, -1],
        max_new_tokens=max_new_tokens,
        max_score=max_score,
        scores=[0.0] * input_ids.size(0),
        pos=lengths,
        cache=outputs.past_key_values,
        attention_mask=attention_mask,
        start_time=time.time(),
        end_time=end_time,
    )
    result = []
    for batch_id, beams in suffixes.items():
        sorted_beams = sorted(beams, key=lambda x: x[0])
        result.append((batch_id, sorted_beams))
    return result

@torch.no_grad()
def calc_scores(queries, answers, tokenizer, model):
    if not queries:
        return []
    batch_query_tokens = []
    batch_answer_tokens = []
    batch_tokens = []
    batch_lengths = []
    for query, answer in zip(queries, answers):
        query_tokens = tokenizer.encode(query)
        answer_tokens = tokenizer.encode(answer)
        tokens = query_tokens + answer_tokens
        batch_query_tokens.append(query_tokens)
        batch_answer_tokens.append(answer_tokens)
        batch_tokens.append(tokens)
        batch_lengths.append(len(tokens))
    max_len = max(batch_lengths)
    padded_tokens = []
    attention_masks = []
    for tokens in batch_tokens:
        pad_len = max_len - len(tokens)
        padded_tokens.append(tokens + [13] * pad_len)
        attention_masks.append([1] * len(tokens) + [0] * pad_len)
    input_ids = torch.tensor(padded_tokens, device=model.device, dtype=torch.long)
    attention_mask = torch.tensor(attention_masks, device=model.device, dtype=torch.long)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True, use_cache=True)
    batch_logits = outputs.logits.float().cpu().log_softmax(-1)
    result = []
    for logits, query_tokens, answer_tokens in zip(batch_logits, batch_query_tokens, batch_answer_tokens):
        query_length = len(query_tokens)
        answer_logits = logits[query_length - 1:query_length - 1 + len(answer_tokens)]
        answer_score = answer_logits[torch.arange(len(answer_tokens)), answer_tokens].sum()
        result.append(-answer_score.item())
    return result


def calc_scores_batched(queries, answers, tokenizer, model, batch_size: int):
    out = []
    batch_size = max(1, int(batch_size))
    for start in range(0, len(queries), batch_size):
        out.extend(calc_scores(queries[start:start + batch_size], answers[start:start + batch_size], tokenizer, model))
    return out


def compute_model_aug_scores(bk, solution, puzzle_ds_multi, formatter, tokenizer, model, max_seq_length, max_new_tokens):
    if not hasattr(solution, "tolist"):
        solution = np.asarray(solution, dtype=int)
    aug_dataset = ArcDataset(
        keys=[bk],
        queries={bk: puzzle_ds_multi.queries.get(bk)},
        replies={bk: [solution.tolist()]},
    )
    rescore_seed = stable_seed(bk) if RESCORE_AUG_SEED is None else int(RESCORE_AUG_SEED)
    aug_dataset = aug_dataset.augment_count(
        exact_count=RESCORE_AUG_EXACT_COUNT,
        permute_n=RESCORE_AUG_PERMUTE_N,
        seed=rescore_seed,
    )
    aug_dataset = aug_dataset.cut_to_len(formatter=formatter, name="input", max_len=max_seq_length - max_new_tokens)
    aug_queries = []
    aug_answers = []
    for augmented_sample in aug_dataset.as_list(formatter):
        aug_queries.append(augmented_sample["input"])
        aug_answers.append(augmented_sample["reply"])
    return calc_scores_batched(aug_queries, aug_answers, tokenizer, model, RESCORE_BATCH_SIZE)


def score_aug_for_grid(grid_id, beam_score, model_scores_cache, inference_score_bank):
    mode = str(QWEN_KGMON_RESCORING_MODE or "both").lower()
    inference_scores = list(inference_score_bank.get(grid_id, [])) or [beam_score]
    if mode == "inference":
        return inference_scores
    model_scores = model_scores_cache.get(grid_id) or []
    if mode == "both":
        return list(model_scores) + inference_scores
    return list(model_scores) if model_scores else inference_scores


def materialize_qwen_entries(entries, model_scores_cache, inference_score_bank):
    materialized = []
    for entry in entries:
        grid_id = entry["_grid_id"]
        materialized.append({
            "beam_score": float(entry["beam_score"]),
            "score_aug": score_aug_for_grid(grid_id, float(entry["beam_score"]), model_scores_cache, inference_score_bank),
            "solution": entry["solution"],
            "model_source": "qwen",
        })
    # Stable best-first rank metadata helps the final ensembler if score ties.
    materialized.sort(key=lambda row: (float(np.mean(row.get("score_aug") or [999.0])), float(row.get("beam_score", 999.0))))
    for rank, row in enumerate(materialized):
        row["selection_rank"] = rank
    return materialized


def flush_qwen_decoded(decoded_by_subkey, model_scores_cache, inference_score_bank, rank: int):
    flushed = 0
    for subkey, entries in list(decoded_by_subkey.items()):
        if not entries:
            continue
        outputs = materialize_qwen_entries(entries, model_scores_cache, inference_score_bank)
        safe_write_pickle_bz2(os.path.join(QWEN_OUTPUT_DIR, subkey), outputs)
        flushed += 1
    if flushed:
        print(f"[Qwen Rank {rank}] flushed {flushed} decoded subkey files")


def build_base_batches(subkeys):
    subkeys = sorted(subkeys)
    if len(subkeys) >= 16 and QWEN_INFERENCE_AUG_PERMUTE_N == 2:
        patterns = [([0, 4], 2), ([2, 6], 2), ([8, 12], 2), ([10, 14], 2)]
        batches = []
        for offsets, width in patterns:
            batch = []
            for offset in offsets:
                batch.extend(subkeys[offset:offset + width])
            if batch:
                batches.append(batch)
        return batches
    width = max(1, int(QWEN_INFERENCE_PROMPTS_PER_BASE_BATCH))
    return [subkeys[i:i + width] for i in range(0, len(subkeys), width)]


def build_qwen_inference_batches(eval_ds):
    base_to_subkeys = defaultdict(list)
    for subkey in eval_ds.keys:
        base_to_subkeys[subkey.split(".")[0]].append(subkey)
    base_ids = sorted(base_to_subkeys)
    per_base_batches = {base_id: build_base_batches(subkeys) for base_id, subkeys in base_to_subkeys.items()}
    combined_batches = []
    for base_start in range(0, len(base_ids), max(1, int(INFERENCE_GROUP_SIZE or 1))):
        base_chunk = base_ids[base_start:base_start + max(1, int(INFERENCE_GROUP_SIZE or 1))]
        max_num_batches = max(len(per_base_batches[base_id]) for base_id in base_chunk)
        for batch_idx in range(max_num_batches):
            combined = []
            for base_id in base_chunk:
                if batch_idx < len(per_base_batches[base_id]):
                    combined.extend(per_base_batches[base_id][batch_idx])
            if combined:
                combined_batches.append(combined)
    return combined_batches

def qwen_process_group(rank, group_keys, arc_test_set, model, tokenizer, default_weights, collator, formatter, max_new_tokens, max_score, end_time):
    FastLanguageModelRuntime, UnslothFixedTrainerRuntime, UnslothTrainingArgumentsRuntime = get_unsloth_runtime()
    group_keys = list(group_keys)
    group_label = ",".join(group_keys)
    group_start = time.time()
    group_limit = group_timeout_seconds(len(group_keys))
    decoded_by_subkey = defaultdict(list)
    model_scores_cache = {}
    inference_score_bank = defaultdict(list)

    def group_timed_out() -> bool:
        return time.time() >= end_time or (group_limit is not None and (time.time() - group_start) > group_limit)

    try:
        if time.time() > end_time - MIN_SECONDS_TO_START_GROUP:
            print(f"[Qwen Rank {rank}] not starting group [{group_label}]: too close to end_time")
            return
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        set_peft_model_state_dict(model, clone_state_dict(default_weights), adapter_name="default")
        model = FastLanguageModelRuntime.for_training(model)
        group_ds = arc_test_set.change_keys(group_keys)
        train_ds = group_ds.augment_count(
            exact_count=None,
            permute_n=QWEN_TRAIN_AUG_PERMUTE_N,
            shfl_keys=True,
            seed=1,
        )
        train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=QWEN_MAX_SEQ_LENGTH)
        with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):
            trainer = UnslothFixedTrainerRuntime(
                model=model,
                tokenizer=tokenizer,
                data_collator=collator,
                train_dataset=Dataset.from_list(train_ds.as_list(formatter)),
                dataset_text_field="text",
                max_seq_length=QWEN_MAX_SEQ_LENGTH,
                args=UnslothTrainingArgumentsRuntime(
                    per_device_train_batch_size=QWEN_BATCH_SIZE,
                    gradient_accumulation_steps=1,
                    num_train_epochs=QWEN_NUM_TRAIN_EPOCHS,
                    warmup_ratio=0.1,
                    learning_rate=QWEN_LEARNING_RATE,
                    optim="adamw_torch_fused",
                    lr_scheduler_type="cosine",
                    seed=42,
                    report_to="none",
                    save_strategy="no",
                    bf16=True,
                    gradient_checkpointing=False,
                ),
                callbacks=[TimeoutCallback(end_time)],
            )
            stats = trainer.train()
            model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
            del trainer
        model = FastLanguageModelRuntime.for_inference(model)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[Qwen Rank {rank}] finished TTT for group [{group_label}]")
        puzzle_ds_multi = group_ds.split_multi_replies()
        eval_ds = puzzle_ds_multi.augment_count(
            exact_count=None,
            permute_n=QWEN_INFERENCE_AUG_PERMUTE_N,
            seed=2,
        )
        eval_ds = eval_ds.cut_to_len(formatter=formatter, name="input", max_len=QWEN_MAX_SEQ_LENGTH - max_new_tokens)
        batches = build_qwen_inference_batches(eval_ds)
        with torch.inference_mode():
            for batch_index, subkeys in enumerate(batches):
                if group_timed_out():
                    print(f"[Qwen Rank {rank}] timeout during inference for group [{group_label}]")
                    break
                tokens = []
                for subkey in subkeys:
                    data = eval_ds.get(subkey, formatter)
                    tokens.append(tokenizer.encode(data["input"]))
                dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time)
                for subkey_id, scored_beams in dfs_result:
                    subkey = subkeys[subkey_id]
                    bk = subkey.split(".")[0]
                    for beam_score, beam_tokens in scored_beams:
                        array = formatter.convert_tokens_to_array(beam_tokens)
                        if array is None:
                            continue
                        solution = puzzle_ds_multi.invert_mod(array, subkey, inv_perm=True)
                        grid_id = (bk, tuple(map(tuple, solution)))
                        inference_score_bank[grid_id].append(float(beam_score))
                        mode = str(QWEN_KGMON_RESCORING_MODE or "both").lower()
                        if mode in {"rescore", "both"} and grid_id not in model_scores_cache:
                            model_scores_cache[grid_id] = compute_model_aug_scores(
                                bk=bk,
                                solution=solution,
                                puzzle_ds_multi=puzzle_ds_multi,
                                formatter=formatter,
                                tokenizer=tokenizer,
                                model=model,
                                max_seq_length=QWEN_MAX_SEQ_LENGTH,
                                max_new_tokens=max_new_tokens,
                            )
                        decoded_by_subkey[subkey].append({
                            "beam_score": float(beam_score),
                            "solution": solution,
                            "_grid_id": grid_id,
                        })
                    if decoded_by_subkey.get(subkey):
                        outputs = materialize_qwen_entries(decoded_by_subkey[subkey], model_scores_cache, inference_score_bank)
                        safe_write_pickle_bz2(os.path.join(QWEN_OUTPUT_DIR, subkey), outputs)
        flush_qwen_decoded(decoded_by_subkey, model_scores_cache, inference_score_bank, rank)
        print(f"[Qwen Rank {rank}] finished group [{group_label}] in {time.time() - group_start:.1f}s")
    finally:
        try:
            flush_qwen_decoded(decoded_by_subkey, model_scores_cache, inference_score_bank, rank)
        except Exception:
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()

def qwen_worker(rank, queue, end_time):
    apply_runtime_environment()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = RUNTIME_ENV.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        torch.set_default_device("cpu")
    except Exception:
        pass
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)

    # Work around Unsloth global patching races by importing in rank order.
    if rank > 0:
        while not os.path.exists(f"/kaggle/worker{rank - 1}"):
            time.sleep(1)
    FastLanguageModelRuntime, _TrainerCls, _ArgsCls = get_unsloth_runtime()
    with open(f"/kaggle/worker{rank}", "w") as f:
        f.write("Ok")

    model, tokenizer = FastLanguageModelRuntime.from_pretrained(
        model_name=QWEN_MODEL_PATH,
        full_finetuning=False,
        load_in_4bit=False,
        local_files_only=True,
        max_seq_length=QWEN_MAX_SEQ_LENGTH,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = FastLanguageModelRuntime.get_peft_model(
        model,
        r=QWEN_LORA_R,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head"],
        lora_alpha=QWEN_LORA_ALPHA,
        lora_dropout=QWEN_LORA_DROPOUT,
        bias="none",
        use_rslora=True,
        use_gradient_checkpointing=False,
        random_state=42,
    )
    default_weights = clone_state_dict(get_peft_model_state_dict(model, adapter_name="default"))
    collator = QwenDataCollatorForCompletionOnlyLM(tokenizer=tokenizer, mlm=False)
    formatter = QwenFormatter(tokenizer=tokenizer)
    max_new_tokens = formatter.max_new_tokens()
    arc_test_set = ArcDataset.from_file(challenges_path())

    max_score = -np.log(0.2) if QWEN_MAX_SCORE is None else float(QWEN_MAX_SCORE)
    while True:
        if time.time() > end_time - MIN_SECONDS_TO_START_GROUP:
            print(f"[Qwen Rank {rank}] stop: too close to end_time")
            break
        try:
            group_keys = queue.get(timeout=2)
        except Empty:
            break
        if group_keys is None:
            break
        if isinstance(group_keys, str):
            group_keys = (group_keys,)
        try:
            qwen_process_group(rank, group_keys, arc_test_set, model, tokenizer, default_weights, collator, formatter, max_new_tokens, max_score, end_time)
        except Exception as e:
            print(f"[Qwen Rank {rank}] ERROR in group {group_keys}: {e}")
            traceback.print_exc()
            if FALLBACK_GROUPS_ON_ERROR and len(group_keys) > 1 and time.time() < end_time - MIN_SECONDS_TO_START_GROUP:
                for key in group_keys:
                    queue.put((key,))
            gc.collect()
            torch.cuda.empty_cache()

# %%
# ==============================================================================
# 7. PHASE 2: CODET5 LARGE TRAINING & INFERENCE LOOP (SEQ2SEQ)
# ==============================================================================
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class CodeT5TaskDataset(TorchDataset):
    def __init__(self, samples: list[dict], tokenizer):
        self.inputs = [x["input"] for x in samples]
        self.targets = [x["reply"] for x in samples]
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        in_toks = self.tokenizer(
            self.inputs[idx],
            max_length=CODET5_MAX_SEQ_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        target_toks = self.tokenizer(
            self.targets[idx],
            max_length=CODET5_MAX_TARGET_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = target_toks["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids": in_toks["input_ids"].squeeze(0),
            "attention_mask": in_toks["attention_mask"].squeeze(0),
            "labels": labels,
        }


def capture_codet5_state(model):
    if CODET5_LORA_ENABLED:
        return clone_state_dict(get_peft_model_state_dict(model))
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def restore_codet5_state(model, state_dict):
    if CODET5_LORA_ENABLED:
        set_peft_model_state_dict(model, clone_state_dict(state_dict))
    else:
        model.load_state_dict(state_dict, strict=False)


def materialize_codet5_entries(entries):
    # CodeT5 sequence scores are higher-is-better.  Deduplicate only in the final
    # ensembler so vote count across augmentations is preserved here.
    entries = list(entries)
    entries.sort(key=lambda row: (-float(row.get("score", row.get("beam_score", -999.0))), int(row.get("selection_rank", 10**9))))
    for rank, row in enumerate(entries):
        row["selection_rank"] = rank
    return entries


def codet5_process_group(rank, group_keys, arc_test_set, model, tokenizer, base_state_dict, formatter, end_time):
    group_keys = list(group_keys)
    group_label = ",".join(group_keys)
    group_start = time.time()
    group_limit = group_timeout_seconds(len(group_keys))
    decoded_by_subkey = defaultdict(list)

    def group_timed_out() -> bool:
        return time.time() >= end_time or (group_limit is not None and (time.time() - group_start) > group_limit)

    try:
        if time.time() > end_time - MIN_SECONDS_TO_START_GROUP:
            print(f"[CodeT5 Rank {rank}] not starting group [{group_label}]: too close to end_time")
            return
        restore_codet5_state(model, base_state_dict)
        group_ds = arc_test_set.change_keys(group_keys)
        train_ds = group_ds.augment_count(
            exact_count=None,
            permute_n=CODET5_TRAIN_AUG_PERMUTE_N,
            shfl_keys=True,
            seed=1,
        )

        train_samples = []
        for key in train_ds.keys:
            q = train_ds.queries[key]
            train_examples = q.get("train", [])
            for idx, ex in enumerate(train_examples):
                sub_train = train_examples[:idx] + train_examples[idx + 1:]
                train_samples.append({
                    "input": formatter.fmt_full(sub_train, ex["input"]),
                    "reply": formatter.fmt_target(ex["output"]),
                })

        if train_samples:
            dataset = CodeT5TaskDataset(train_samples, tokenizer)
            dataloader = DataLoader(dataset, batch_size=CODET5_BATCH_SIZE, shuffle=True, num_workers=0)
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=CODET5_LEARNING_RATE)
            model.train()
            if hasattr(model, "config"):
                model.config.use_cache = False
            for _epoch in range(CODET5_NUM_TRAIN_EPOCHS):
                for batch in dataloader:
                    if group_timed_out():
                        break
                    optimizer.zero_grad(set_to_none=True)
                    batch = {k: v.to(model.device) for k, v in batch.items()}
                    outputs = model(**batch)
                    loss = outputs.loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                if group_timed_out():
                    break

        print(f"[CodeT5 Rank {rank}] finished TTT for group [{group_label}]")
        model.eval()
        if hasattr(model, "config"):
            model.config.use_cache = True
        puzzle_ds_multi = group_ds.split_multi_replies()
        eval_ds = puzzle_ds_multi.augment_count(
            exact_count=None,
            permute_n=CODET5_INFERENCE_AUG_PERMUTE_N,
            seed=2,
        )

        with torch.inference_mode():
            for subkey in eval_ds.keys:
                if group_timed_out():
                    print(f"[CodeT5 Rank {rank}] timeout during inference for group [{group_label}]")
                    break
                q_data = eval_ds.queries[subkey]
                input_str = formatter.fmt_full(q_data["train"], q_data["test"][0]["input"])
                encoded = tokenizer(
                    input_str,
                    max_length=CODET5_MAX_SEQ_LENGTH,
                    truncation=True,
                    return_tensors="pt",
                )
                encoded = {k: v.to(model.device) for k, v in encoded.items()}
                generated = model.generate(
                    **encoded,
                    max_new_tokens=CODET5_MAX_TARGET_LENGTH,
                    num_beams=CODET5_NUM_BEAMS,
                    num_return_sequences=CODET5_NUM_RETURN_SEQUENCES,
                    early_stopping=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                sequences = generated.sequences
                seq_scores = getattr(generated, "sequences_scores", None)
                for idx, gen_seq in enumerate(sequences):
                    output_text = tokenizer.decode(gen_seq, skip_special_tokens=True)
                    solution = output_to_grid(output_text)
                    if solution is None:
                        continue
                    inverted_solution = puzzle_ds_multi.invert_mod(solution, subkey, inv_perm=True)
                    score = float(seq_scores[idx].detach().cpu().item()) if seq_scores is not None else -float(idx)
                    decoded_by_subkey[subkey].append({
                        "solution": inverted_solution,
                        "beam_score": score,
                        "score": score,
                        "selection_rank": int(idx),
                        "model_source": "codet5",
                        "raw_text": output_text[:512],
                    })
                if decoded_by_subkey.get(subkey):
                    safe_write_pickle_bz2(os.path.join(CODET5_OUTPUT_DIR, subkey), materialize_codet5_entries(decoded_by_subkey[subkey]))
        print(f"[CodeT5 Rank {rank}] finished group [{group_label}] in {time.time() - group_start:.1f}s")
    finally:
        try:
            for subkey, entries in decoded_by_subkey.items():
                if entries:
                    safe_write_pickle_bz2(os.path.join(CODET5_OUTPUT_DIR, subkey), materialize_codet5_entries(entries))
        except Exception:
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()


def codet5_worker(rank, queue, end_time):
    apply_runtime_environment()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = RUNTIME_ENV.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        torch.set_default_device("cpu")
    except Exception:
        pass
    with open(f"/kaggle/worker{rank}", "w") as f:
        f.write("Ok")

    try:
        tokenizer = AutoTokenizer.from_pretrained(CODET5_MODEL_PATH, local_files_only=True)
    except Exception:
        from transformers import PreTrainedTokenizerFast
        tokenizer = PreTrainedTokenizerFast.from_pretrained(CODET5_MODEL_PATH, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        CODET5_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).cuda()

    if CODET5_LORA_ENABLED:
        peft_config = LoraConfig(
            r=CODET5_LORA_R,
            lora_alpha=CODET5_LORA_ALPHA,
            target_modules=["q", "v"],
            lora_dropout=CODET5_LORA_DROPOUT,
            bias="none",
            task_type=TaskType.SEQ_2_SEQ_LM if hasattr(TaskType, "SEQ_2_SEQ_LM") else TaskType.SEQ2SEQ_LM,
        )
        model = get_peft_model(model, peft_config)
    base_state_dict = capture_codet5_state(model)
    formatter = CodeT5Formatter(tokenizer)
    arc_test_set = ArcDataset.from_file(challenges_path())

    while True:
        if time.time() > end_time - MIN_SECONDS_TO_START_GROUP:
            print(f"[CodeT5 Rank {rank}] stop: too close to end_time")
            break
        try:
            group_keys = queue.get(timeout=2)
        except Empty:
            break
        if group_keys is None:
            break
        if isinstance(group_keys, str):
            group_keys = (group_keys,)
        try:
            codet5_process_group(rank, group_keys, arc_test_set, model, tokenizer, base_state_dict, formatter, end_time)
        except Exception as e:
            print(f"[CodeT5 Rank {rank}] ERROR in group {group_keys}: {e}")
            traceback.print_exc()
            if FALLBACK_GROUPS_ON_ERROR and len(group_keys) > 1 and time.time() < end_time - MIN_SECONDS_TO_START_GROUP:
                for key in group_keys:
                    queue.put((key,))
            gc.collect()
            torch.cuda.empty_cache()

# %%
# ==============================================================================
# 8. SUBMISSION GENERATOR & BENCHMARKING
# ==============================================================================
def _load_predictions_from_dir(store: str, model_source: str, by_base_key: dict[str, list[dict[str, Any]]]) -> int:
    loaded = 0
    if not os.path.exists(store):
        return 0
    for filename in sorted(os.listdir(store)):
        if filename.startswith(".") or filename.endswith(".tmp") or filename.endswith(".lock"):
            continue
        path = os.path.join(store, filename)
        if not os.path.isfile(path):
            continue
        try:
            with bz2.BZ2File(path) as f:
                samples = pickle.load(f)
        except Exception as exc:
            print(f"*** Skipping unreadable {model_source} output {filename!r}: {exc}")
            continue
        if not isinstance(samples, list):
            print(f"*** Skipping malformed {model_source} output {filename!r}: expected list")
            continue
        # Augmented output files are named like '<puzzle>_<test_idx>.<augmentation...>'.
        # Submission keys must be only '<puzzle>_<test_idx>'.
        base_key = filename.split(".", 1)[0]
        for i, sample in enumerate(samples):
            if not isinstance(sample, dict):
                continue
            sample = dict(sample)
            sample.setdefault("model_source", model_source)
            sample["subkey"] = filename
            sample["base_key"] = base_key
            sample.setdefault("selection_rank", i)
            by_base_key[base_key].append(sample)
            loaded += 1
    return loaded


def make_submission():
    apply_runtime_environment()
    try:
        data = ArcDataset.from_file(challenges_path())
        if not is_rerun() and os.path.exists(solutions_path()):
            data = data.load_replies(solutions_path())

        by_base_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
        q_loaded = _load_predictions_from_dir(QWEN_OUTPUT_DIR, "qwen", by_base_key)
        c_loaded = _load_predictions_from_dir(CODET5_OUTPUT_DIR, "codet5", by_base_key)
        print(f"*** Loaded decoded samples: qwen={q_loaded}, codet5={c_loaded}, base_outputs={len(by_base_key)}")

        selected = {}
        diagnostics = Counter()
        for base_key, predictions in by_base_key.items():
            attempts, info = synthesize_ensemble_attempts(predictions)
            selected[base_key] = attempts
            diagnostics[str(info.get("slot2_source", info.get("reason", "unknown")))] += 1
        if diagnostics:
            print(f"*** Ensemble diagnostics slot2/reason: {dict(diagnostics)}")

        submission = data.get_submission(selected)
        tmp_path = f"{SUBMISSION_PATH}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(submission, f)
        os.replace(tmp_path, SUBMISSION_PATH)
        print(f"*** Wrote ensembled submission to {SUBMISSION_PATH} with {len(selected)} decoded base outputs.")

        if not is_rerun() and os.path.exists(solutions_path()) and RUN_LOCAL_BENCHMARK:
            print("*** Ensembled reload score:", data.validate_submission(submission))
    except Exception:
        print("*** Ensembled submission generation failed; writing basic zero fallback.")
        traceback.print_exc()
        data = ArcDataset.from_file(challenges_path())
        submission = data.get_submission({})
        with open(SUBMISSION_PATH, "w") as f:
            json.dump(submission, f)

# %%
# ==============================================================================
# 9. MAIN EXECUTION & MULTIPROCESSING ORCHESTRATION
# ==============================================================================
def chunked(items, group_size):
    items = list(items)
    if group_size is None:
        return [tuple(items)] if items else []
    group_size = max(1, int(group_size))
    return [tuple(items[i:i + group_size]) for i in range(0, len(items), group_size)]

def clear_worker_flags(num_gpus: int):
    for rank in range(num_gpus):
        path = Path(f"/kaggle/worker{rank}")
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except Exception as exc:
            print(f"Could not remove stale worker flag {path}: {exc}")

def keys_to_run():
    with open(challenges_path(), "r") as f:
        data = json.load(f)
    keys = sorted(data.keys())
    if not is_rerun() and EVAL_ONLY_KEYS is not None:
        allowed = set(EVAL_ONLY_KEYS)
        keys = [key for key in keys if key in allowed]
    return keys

def _spawn_phase(worker_fn, phase_name: str, groups: list[tuple[str, ...]], end_time: float) -> None:
    if time.time() > end_time - MIN_SECONDS_TO_START_GROUP:
        print(f"--- SKIPPING {phase_name}: too close to end_time ---")
        return
    print(f"--- STARTING {phase_name} on {sum(len(g) for g in groups)} keys / {len(groups)} groups ---")
    
    # Use "spawn" context to avoid CUDA re-initialization and pickling issues.
    ctx = mp.get_context("spawn")
    
    # Dynamically write worker module in Jupyter and re-route the target function
    is_notebook = write_jupyter_workers()
    if is_notebook:
        try:
            if "kaggle_workers" in sys.modules:
                del sys.modules["kaggle_workers"]
            import kaggle_workers
            import importlib
            importlib.reload(kaggle_workers)
            worker_fn = getattr(kaggle_workers, worker_fn.__name__)
            print(f"*** [Jupyter Patch] Re-routed worker function to kaggle_workers.{worker_fn.__name__}")
        except Exception as e:
            print(f"*** [Jupyter Patch Error] Could not re-route worker function: {e}")

    manager = None
    processes = []
    try:
        manager = ctx.Manager()
        queue = manager.Queue()
        for group in groups:
            queue.put(group)
        for _ in range(NUM_GPUS):
            queue.put(None)
        clear_worker_flags(NUM_GPUS)
        
        orig_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        orig_cuda_alloc = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
        for rank in range(NUM_GPUS):
            os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = RUNTIME_ENV.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            p = ctx.Process(target=worker_fn, args=(rank, queue, end_time))
            p.start()
            processes.append(p)
            
        if orig_cuda_visible is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = orig_cuda_visible
        else:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            
        if orig_cuda_alloc is not None:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = orig_cuda_alloc
        else:
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            
        for p in processes:
            p.join()
            
        for rank, p in enumerate(processes):
            if p.exitcode != 0:
                print(f"ERROR: Process {rank} terminated with exit code {p.exitcode}")
                
    except Exception as exc:
        print(f"ERROR in {phase_name} worker spawning: {exc}")
        traceback.print_exc()
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
        if manager is not None:
            try:
                manager.shutdown()
            except Exception:
                pass


def main():
    apply_runtime_environment()
    end_time = compute_end_time()
    print(f"Computed end_time={end_time:.3f}; usable budget after safety margin={(end_time - time.time()) / 3600:.2f} hours")

    os.makedirs(QWEN_OUTPUT_DIR, exist_ok=True)
    os.makedirs(CODET5_OUTPUT_DIR, exist_ok=True)

    keys = keys_to_run()
    if QWEN_TTT_GROUP_SIZE == "auto":
        resolved_qwen_size = math.ceil(len(keys) / NUM_GPUS) if keys else 1
    else:
        resolved_qwen_size = QWEN_TTT_GROUP_SIZE

    if CODET5_TTT_GROUP_SIZE == "auto":
        resolved_codet5_size = math.ceil(len(keys) / NUM_GPUS) if keys else 1
    else:
        resolved_codet5_size = CODET5_TTT_GROUP_SIZE

    qwen_groups = chunked(keys, resolved_qwen_size)
    codet5_groups = chunked(keys, resolved_codet5_size)
    print(f"Queued {len(keys)} keys:")
    print(f"  - QWEN PHASE: {len(qwen_groups)} groups; QWEN_TTT_GROUP_SIZE={QWEN_TTT_GROUP_SIZE} (resolved to {resolved_qwen_size}), QWEN_INFERENCE_GROUP_SIZE={QWEN_INFERENCE_GROUP_SIZE}")
    print(f"  - CODET5 PHASE: {len(codet5_groups)} groups; CODET5_TTT_GROUP_SIZE={CODET5_TTT_GROUP_SIZE} (resolved to {resolved_codet5_size})")

    _spawn_phase(qwen_worker, "QWEN 4B PHASE", qwen_groups, end_time)
    _spawn_phase(codet5_worker, "CODET5 LARGE PHASE", codet5_groups, end_time)

    print("--- STARTING ENSEMBLING POSTPROCESSING & SUBMISSION GENERATION ---")
    make_submission()

if __name__ == "__main__":
    try:
        if UNINSTALL_TENSORFLOW:
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "tensorflow"], check=False)
        main()
    except Exception:
        traceback.print_exc()
    finally:
        # Final safety catch to guarantee a valid submission is written
        make_submission()
