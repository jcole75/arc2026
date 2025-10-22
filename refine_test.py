#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SCR (span corruption refinement) time-conditioned denoising eval for ARC-AGI model (PyTorch / HF).

Test-time safe (NO dependence on gold for logic):
- Never assumes or forces any grid shape. The model may change shape between steps.
- No header/shape reconstruction. Whatever the model outputs is taken as-is (subject to parse checks).
- Token-level span corruption with <extra_id_i>.
- Denoise schedule feeds t_eff=T..1 (visible noise decreases over steps).
- Retry/revert: if a decode is unparseable, retry once at lower noise; if still unparseable, revert
  (keep previous accepted state) and continue.
- Optional "pixel-wise momentum" applies only when shapes match; otherwise bypassed.

Fixes / improvements vs prior version:
- Prints RAW model generations (truncated) at baseline and each step (+ retry when used).
- Shows extracted answer segment, parse status, candidate grid shape, first rows, etc.
- Retry now truly lowers noise (separate floor), not clamped by MIN_MASK_PCT anymore.
- Correct t_eff label in the prompt tag (no "???").
- Ensures the visualization strictly reflects accepted steps (no hidden swaps).

Gold (if provided) is used ONLY for scoring/plots—never for control flow.
"""

from typing import Dict, List, Optional, Tuple
import re, math, random, hashlib
import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from dataclasses import dataclass
try:
    from src.modules import grid_utils as _pipeline_grid_utils
except Exception:
    _pipeline_grid_utils = None

# ==============================================================================
# CONFIG
# ==============================================================================
MODEL_FOLDER = "model_fine_tuned" #"/mnt/models/jack-arc/arc-codet5-large-ar-refine"                              # HF folder or hub id
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---- SCR settings (gentle schedule for baseline refinement) ----
SCR_STEPS        = 8
TIMESTEP_PREFIX  = "diff_t="
SCHEDULE         = "cosine"
MIN_MASK_PCT     = 60.0                           # p(t=1) nominal
MAX_MASK_PCT     = 60.0                           # p(t=T) nominal
MEAN_SPAN_LEN    = 2                              # mean token span len
USE_TIME_TAG     = True
ANSWER_ONLY      = True                           # corrupt only the answer segment
PLACE_TAG_AFTER_PREFIX = True
PROTECT_HEADER   = True                           # preserve any 4-int header if present
DO_SAMPLE        = False                          # deterministic; flip to True for stochasticity

MAX_GEN_TOKENS_DEFAULT = 600                     # fallback when we can't infer budget
DEBUG_PRINT      = True
SHOW_RAW_GENERATIONS = True                      # <-- NEW: print raw model text
DEBUG_TRUNC = 420                                # chars to print from raw strings

# Retry behavior (now truly lower than the nominal p)
RETRY_P_FACTOR   = 0.5                           # retry uses p * factor
RETRY_P_FLOOR    = 0.08                          # absolute floor for retry p (8%)

# Momentum / acceptance controls
ENABLE_STICKY_MOMENTUM   = False                  # only when proposed grid shape matches current grid
MOMENTUM_PATIENCE        = 3
IDENTICAL_EARLY_STOP     = False                  # stop if grid identical to previous


# # ---- Paste your ARC prompt and gold answer here ----
# if 'prompt' not in globals():
#     prompt = "solve: train input1 3333333333333 3222222222223 3213131333123 3222222222223 3333333333333 output1 69 5 13 321 3333333333333 3222222222223 3213131313123 3222222222223 3333333333333. input2 4444444444444444444444 4222222222222222222224 4233433433433433443324 4233433433433433443324 4222222222222222222224 4444444444444444444444 4222222222222222222224 4214141411141414141424 4241414141414141414124 4222222222222222222224 4444444444444444444444 4222222222222222222224 4284488488848884888424 4288448884888488848824 4222222222222222222224 4444444444444444444444 4222222222222222222224 4294949494949494949924 4294949499949494949424 4222222222222222222224 4444444444444444444444 output2 482 21 22 423189 4444444444444444444444 4222222222222222222224 4233433433433433433424 4233433433433433433424 4222222222222222222224 4444444444444444444444 4222222222222222222224 4214141414141414141424 4241414141414141414124 4222222222222222222224 4444444444444444444444 4222222222222222222224 4284888488848884888424 4288848884888488848824 4222222222222222222224 4444444444444444444444 4222222222222222222224 4294949494949494949424 4294949494949494949424 4222222222222222222224 4444444444444444444444. test tinput1 88888888888888888888888888888 83333338333333833333383333338 83888838318883834488383888838 83822838381883834444383888838 83822838388183838884383899838 83888838388813834444383898838 83822838388183834888383888838 83822838381883834444383898838 83888838318883838884383899838 83822838381883834444383898838 83822838388183834888383888838 83888838388813834444383898838 83822838318183838884383899838 83822838381883834844383898838 83888838318883834888383888838 83822838381883834444383898838 83822838388183838884383899838 83888838388813834444383898838 83822838388183834888383888838 83822838381883834444383898838 83888838318883838884383899838 83822838381883834444383898838 83822838388183834888383888838 83888838388183834844383898838 83882838388183838884383899838 83822838381883834444383899838 83888838318883834888383888838 83333338333333833333383333338 88888888888888888888888888888 toutput1"
# if 'answer_str' not in globals():
#     answer_str = "869 29 29 831429 88888888888888888888888888888 83333338333333833333383333338 83888838318883834888383888838 83822838381883834444383898838 83822838388183838884383899838 83888838388813834444383898838 83822838388183834888383888838 83822838381883834444383898838 83888838318883838884383899838 83822838381883834444383898838 83822838388183834888383888838 83888838388813834444383898838 83822838388183838884383899838 83822838381883834444383898838 83888838318883834888383888838 83822838381883834444383898838 83822838388183838884383899838 83888838388813834444383898838 83822838388183834888383888838 83822838381883834444383898838 83888838318883838884383899838 83822838381883834444383898838 83822838388183834888383888838 83888838388813834444383898838 83822838388183838884383899838 83822838381883834444383898838 83888838318883834888383888838 83333338333333833333383333338 88888888888888888888888888888."
# "solve: train input1 4444444417771 4117771414444 4111111414114 4111111414114 4111111411441 4111111411111 4444444411111 output1 62 7 8 41 44444444 41144444 41141144 41141144 41114414 41111114 44444444. input2 4111111111714 4444441111444 1114141111111 1444441111111 1411111111111 1411111111111 1711111111111 output2 48 7 6 41 411111 444444 111414 144444 141111 141411 144411. input3 444 414 444 777 111 777 444 414 444 output3 23 6 3 41 444 414 444 444 414 444. input4 444411111 411411111 444444111 111114111 111117144 117111141 114444441 output4 64 5 12 41 444411111111 411411111111 444444111144 111114111141 111114444441. test tinput1 4444444444 4141414741 4141414141 4141414141 1111111111 1111111111 1117111111 1414111111 1414111111 1414111111 1444111111 toutput1","54 5 10 41 4444444444 4141444441 4141444441 4141444441 1111144411."

# use values from above from "solve: ..."
if 'prompt' not in globals():
    prompt = "solve: train input1 0000000000000000000000 0000000000000000000000 0033300000000000000000 0033388888800880000000 0033300000800800000000 0000000889999800000000 0004000809999004040000 0040485859999880400000 0004000809999004040000 0000000809999000000000 0022200800800000000000 0022288800888880000000 0022200000000000000000 0000000000000000000000 0000000000000006060000 0000088888888880600000 0000000000000006060000 0000000000000000000000 0000000000000000000000 0000000000000000000000 0000000000000000000000 0000000000000000000000 output1 505 22 22 03289456 0000000000000000000000 0000000000000000000000 0003000000000002020000 0030388888800880200000 0003000000800802020000 0000000889999800000000 0004000809999004040000 0040485859999880400000 0004000809999004040000 0000000809999000000000 0002000800800003030000 0020288800888880300000 0002000000000003030000 0000000000000000000000 0006000000000006060000 0060688888888880600000 0006000000000006060000 0000000000000000000000 0000000000000000000000 0000000000000000000000 0000000000000000000000 0000000000000000000000. input2 0000000000000000000000 0001110222033304440000 0001110222033304440000 0001110222033304440000 0000800080008000800000 0000800080008885858000 0000800050000000808000 0000888888888000808000 0000000050008000808000 0000000080008000808000 0000888585858588808000 0000800080008000008000 0000800080008000888000 0000800080008000800000 0000000000000000000000 0000000000000000000000 0000000000000000000000 0000000000000000000000 0000000000000000000000 output2 436 19 22 0123485 0000000000000000000000 0000100020003000400000 0001010202030304040000 0000100020003000400000 0000800080008000800000 0000800080008885858000 0000800050000000808000 0000888888888000808000 0000000050008000808000 0000000080008000808000 0000888585858588808000 0000800080008000008000 0000800080008000888000 0000800080008000800000 0004040202010103030000 0000400020001000300000 0004040202010103030000 0000000000000000000000 0000000000000000000000. input3 0000000000000000000000 0022200000444066600000 0022200000444066600000 0022200000444066600000 0008000800080008000000 0099900800080008000000 0099900888585808000000 0008000000080899990000 0008888800990899990000 0000000800990899990000 0008885858880808000000 0008000800000808000000 0008000800088808000000 0008000800080008000000 0000000000101000000000 0000000000010000000000 0000000000101000000000 0000000000000000000000 0000000000000000000000 0000000000000000000000 0000000000000000000000 0000000000000000000000 output3 505 22 22 02146895 0000000000000000000000 0002000100040006000000 0020201010404060600000 0002000100040006000000 0008000800080008000000 0099900800080008000000 0099900888585808000000 0008000000080899990000 0008888800990899990000 0000000800990899990000 0008885858880808000000 0008000800000808000000 0008000800088808000000 0008000800080008000000 0040402020101060600000 0004000200010006000000 0040402020101060600000 0000000000000000000000 0000000000000000000000 0000000000000000000000 0000000000000000000000 0000000000000000000000. test tinput1 00000000000000000000000000 01110000000222003330066600 01110000000222003330066600 01110000000222003330066600 00800008000080000800008000 00800008000088880800888000 00800008099000050500500000 00800008899888888888888000 00800000099000050500508000 00888888899880080800808000 00000000099080080800808000 00000000000080050809999900 00000008888585888809999900 00000008000080050009999900 00000008000080088800808000 09999008000099000500808000 09999858588599888888808000 09999008000080000500008000 00800008000080000800008000 00800008000080000800008000 00000000000000000000040400 00000000000000000000004000 00000000000000000000040400 00000000000000000000000000 00000000000000000000000000 00000000000000000000000000 toutput1 "
if 'answer_str' not in globals():
    answer_str = "701 26 26 014236895 00000000000000000000000000 00100004000020000300006000 01010040400202003030060600 00100004000020000300006000 00800008000080000800008000 00800008000088880800888000 00800008099000050500500000 00800008899888888888888000 00800000099000050500508000 00888888899880080800808000 00000000099080080800808000 00000000000080050809999900 00000008888585888809999900 00000008000080050009999900 00000008000080088800808000 09999008000099000500808000 09999858588599888888808000 09999008000080000500008000 00800008000080000800008000 00800008000080000800008000 06060030300101002020040400 00600003000010000200004000 06060030300101002020040400 00000000000000000000000000 00000000000000000000000000 00000000000000000000000000."


# # Optional determinism (seed Python/NumPy/PyTorch RNGs)
# SEED = 17
# random.seed(SEED)
# np.random.seed(SEED)
# try:
#     torch.manual_seed(SEED)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(SEED)
# except Exception:
#     pass

# ------------------------------------------------------------------------------
# Your exact prompt / gold (gold only for optional scoring/plots)
# ------------------------------------------------------------------------------
# Expect `prompt` to be defined by caller. If `answer_str` is present, it is used only for scoring/plots.

# ==============================================================================
# ARC parsing & scoring helpers (NO shape forcing anywhere)
# ==============================================================================
def is_grid(grid: List[List[int]]) -> bool:
    if _pipeline_grid_utils is not None:
        try:
            return bool(_pipeline_grid_utils.is_grid(grid))
        except Exception:
            pass
    if not isinstance(grid, list) or not grid or not isinstance(grid[0], list):
        return False
    cols = len(grid[0])
    return cols > 0 and all(isinstance(row, list) and len(row) == cols for row in grid)

def _string_to_grid_rows_only(grid_str: str) -> Optional[List[List[int]]]:
    try:
        row_tokens = [tok for tok in re.split(r"\s+", grid_str.strip()) if tok]
        rows = [[int(ch) for ch in row] for row in row_tokens]
        return rows if is_grid(rows) else None
    except Exception:
        return None

def _legacy_output_to_grid(output_str: str) -> Optional[List[List[int]]]:
    """Legacy parser kept as fallback when pipeline utilities are unavailable."""
    if not isinstance(output_str, str):
        return None
    first_seg = output_str.strip().split('.')[0]
    toks = first_seg.strip().split()

    def _is_int(s: str) -> bool:
        try:
            int(s); return True
        except Exception:
            return False

    # Headered format: totsize H W palette <grid...>
    if len(toks) >= 4 and all(_is_int(t) for t in toks[:4]):
        grid_part = ' '.join(toks[4:])
        g = _string_to_grid_rows_only(grid_part)
        if g is not None:
            return g

    # Plain rows
    g = _string_to_grid_rows_only(first_seg)
    return g if g is not None else None


def output_to_grid(output_str: str) -> List[List[int]]:
    """Parse ARC-style answer string into grid using project parser with legacy fallback."""
    if not isinstance(output_str, str):
        return [[0]]
    parsed: Optional[List[List[int]]] = None
    if _pipeline_grid_utils is not None:
        try:
            parsed = _pipeline_grid_utils.output_to_grid(output_str)
        except Exception:
            parsed = None
    if parsed is None:
        parsed = _legacy_output_to_grid(output_str)
    return parsed if parsed is not None else [[0]]

def rowwise_pixel_accuracy(predicted_grid: List[List[int]], correct_grid: List[List[int]]) -> Tuple[float, Optional[np.ndarray]]:
    if not (is_grid(correct_grid) and is_grid(predicted_grid)):
        return 0.0, None
    corr = np.asarray(correct_grid, dtype=int)
    pred = np.asarray(predicted_grid, dtype=int)
    Hcorr, Wcorr = corr.shape

    diff_map = np.ones((Hcorr, Wcorr), dtype=int)
    row_accs: List[float] = []
    for r in range(Hcorr):
        if r >= pred.shape[0]:
            row_accs.append(0.0)
            continue
        comp_len = min(Wcorr, pred.shape[1])
        eq = (pred[r, :comp_len] == corr[r, :comp_len]).astype(int)
        diff_map[r, :comp_len] = 1 - eq
        wrong = int((1 - eq).sum()) + max(0, Wcorr - pred.shape[1])
        row_accs.append((Wcorr - wrong) / float(Wcorr))
    return (float(np.mean(row_accs)) if row_accs else 0.0), diff_map

# ==============================================================================
# Schedule (training-aligned). We feed t_eff=T..1 so visible noise decreases.
# ==============================================================================
def _SCR_mask_prob_train_aligned(t: int, T: int, lo_pct: float, hi_pct: float, sched: str = "cosine") -> float:
    lo, hi = float(lo_pct) / 100.0, float(hi_pct) / 100.0
    if T <= 1:
        return lo
    tau = max(0.0, min(1.0, (t - 1) / (T - 1)))
    s = sched.lower()
    if s == "cosine":
        x = 0.5 * (1.0 - math.cos(math.pi * tau))
    elif s == "sqrt":
        x = math.sqrt(tau)
    else:
        x = tau
    return lo + (hi - lo) * x

# ==============================================================================
# Token-level T5 span corruption
# ==============================================================================
def span_corrupt_text_tokenlevel(text: str, tokenizer, mean_len: int, prob: float) -> str:
    tokens = tokenizer.tokenize(text)
    if not tokens:
        return text
    n = len(tokens)
    target = int(n * prob)
    if target <= 0:
        return text

    mask = np.zeros(n, dtype=bool)
    spans = []
    attempts = 0

    while mask.sum() < target and attempts < 4 * n:
        attempts += 1
        span_len = max(1, min(np.random.poisson(mean_len), max(1, n // 2)))
        conv = np.convolve((~mask).astype(int), np.ones(span_len, dtype=int), mode="valid")
        starts = np.where(conv == span_len)[0]
        if starts.size == 0:
            break
        s = int(np.random.choice(starts))
        e = s + span_len
        mask[s:e] = True
        spans.append((s, e))

    if not spans:
        return text

    spans.sort()
    corrupted, last = [], 0
    for i, (s, e) in enumerate(spans):
        corrupted.extend(tokens[last:s])
        corrupted.append(f"<extra_id_{i}>")
        last = e
    corrupted.extend(tokens[last:])
    return tokenizer.convert_tokens_to_string(corrupted)

# ==============================================================================
# Parsing & visuals
# ==============================================================================
def extract_answer_segment_strict(full_text: str) -> str:
    """Extract the answer segment after 'toutput1' with a strict regex that prefers digits/space content."""
    if not isinstance(full_text, str): return ""
    # headered or plain digits; stop at '.' or end
    m = re.search(r"\btoutput1\s+((?:\d+\s+\d+\s+\d+\s+\d+\s+)?[0-9\s]+)", full_text)
    if m:
        return m.group(1).strip()
    # fallback to loose capture if model omitted header/rows style
    m2 = re.search(r"(?:^|[^a-zA-Z0-9])toutput1\s+(.+)", full_text, flags=re.S)
    return (m2.group(1).split('.')[0].strip() if m2 else full_text.strip())

_cmap  = ListedColormap(['#000000','#0074D9','#FF4136','#2ECC40','#FFDC00',
                         '#AAAAAA','#F012BE','#FF851B','#7FDBFF','#870C25'])
_norm  = Normalize(vmin=0, vmax=9)

def _plot_grid(ax, grid: List[List[int]], title: str = "") -> None:
    g = np.asarray(grid, dtype=int)
    ax.imshow(g, cmap=_cmap, norm=_norm, origin='upper')
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    if g.size:
        ax.hlines(np.arange(g.shape[0]) + 0.5, -0.5, g.shape[1]-0.5, linewidth=0.5, color='gray', alpha=0.5)
        ax.vlines(np.arange(g.shape[1]) + 0.5, -0.5, g.shape[0]-0.5, linewidth=0.5, color='gray', alpha=0.5)
    ax.set_aspect('equal', adjustable='box')

def plot_prediction_strip(correct_grid: Optional[List[List[int]]], titled_grids: List[Tuple[str, List[List[int]]]]):
    if correct_grid is None:
        n = len(titled_grids)
        fig, axs = plt.subplots(1, n, figsize=(n * 2.2, 2.8), squeeze=False)
        for j, (title, grid) in enumerate(titled_grids):
            _plot_grid(axs[0, j], grid, title)
        fig.suptitle("Prediction Strip (no gold)", fontsize=14)
        plt.subplots_adjust(top=0.85, wspace=0.4, hspace=0.35)
        return fig

    items = [("Correct", correct_grid)] + titled_grids
    n = len(items)
    fig, axs = plt.subplots(2, n, figsize=(n * 2.2, 5.0), squeeze=False)
    err_cmap = ListedColormap(["#111111", "#FF4136"])  # 0=dark bg, 1=red

    for j, (title, grid) in enumerate(items):
        if j == 0:
            acc = 1.0
            diff_map = np.zeros_like(np.asarray(correct_grid), dtype=int)
        else:
            acc, diff_map = rowwise_pixel_accuracy(grid, correct_grid)
        _plot_grid(axs[0, j], grid, f"{title}\nRow Acc: {acc:.1%}")
        axs[1, j].imshow(diff_map, cmap=err_cmap, norm=Normalize(vmin=0, vmax=1), origin='upper')
        axs[1, j].set_title("Errors", fontsize=10)
        axs[1, j].set_xticks([]); axs[1, j].set_yticks([])
    fig.suptitle("Final Comparison Strip", fontsize=14)
    plt.subplots_adjust(top=0.88, wspace=0.4, hspace=0.35)
    return fig

# ==============================================================================
# Prefix / header helpers (header is preserved if present; never forced)
# ==============================================================================
def split_header_and_body(text: str, num_header_ints: int = 4) -> Tuple[str, str, bool]:
    if not isinstance(text, str):
        return "", "", False
    toks = text.strip().split()
    ints = []
    i = 0
    while i < len(toks) and len(ints) < num_header_ints:
        try:
            int(toks[i]); ints.append(toks[i]); i += 1
        except Exception:
            break
    if len(ints) == num_header_ints:
        return " ".join(ints), " ".join(toks[i:]), True
    return "", text.strip(), False

def _prefix_up_to_toutput1(prompt_str: str) -> str:
    m = re.search(r'(.*?\btoutput1\s+)', prompt_str, flags=re.S)
    return (m.group(1) if m else (prompt_str.rstrip() + ' '))

def grid_to_text_rows(grid: List[List[int]]) -> str:
    return " ".join("".join(str(x) for x in row) for row in grid)

def build_answer_from_grid(grid: List[List[int]], header_hint: str) -> str:
    """Recreate an answer string from a grid and a header hint (if any).
       Never inject or modify shape/palette; only reuse existing header if present."""
    body = grid_to_text_rows(grid)
    return f"{header_hint} {body}".strip() if header_hint else body

# ==============================================================================
# Sticky "pixel-wise momentum" (only applied when shapes match)
# ==============================================================================
class StickyGrid:
    def __init__(self, init_grid: List[List[int]], patience: int = 2):
        self.grid = np.array(init_grid, dtype=int)
        self.patience = max(1, int(patience))
        self.pending = np.zeros_like(self.grid, dtype=int)
        self.last_proposal = np.array(init_grid, dtype=int)

    def propose(self, new_grid: List[List[int]]) -> List[List[int]]:
        new = np.array(new_grid, dtype=int)
        if new.shape != self.grid.shape:
            # shape changed; reset momentum on new shape
            self.grid = new.copy()
            self.last_proposal = new.copy()
            self.pending = np.zeros_like(self.grid, dtype=int)
            return self.grid.tolist()

        same_proposal = (new == self.last_proposal)
        self.pending = np.where(same_proposal, self.pending + 1, 1)
        flip_mask = (new != self.grid) & (self.pending >= self.patience)
        self.grid[flip_mask] = new[flip_mask]
        self.last_proposal = new
        return self.grid.copy().tolist()

# ==============================================================================
# SCR iteration (no shape forcing) + retry/revert on unparseable decode
# ==============================================================================
def SCR_denoise_iter(tokenizer, model, prompt_str: str, start_answer_text: str):
    """
    - t_eff mapping gives decreasing corruption.
    - Corrupt only the answer body (optional header protection).
    - Retry decode once at lower noise if parse fails; otherwise revert and continue.
    - Momentum applies only when shapes match; otherwise we accept raw proposal.
    """
    prompt_clean = prompt_str.strip()
    current_answer = start_answer_text.strip()

    # Try to parse a starting grid (OK if it fails)
    current_grid = output_to_grid(current_answer)
    have_grid = is_grid(current_grid)

    # dynamic token budget from current known grid if any
    dyn_max_new = MAX_GEN_TOKENS_DEFAULT
    if have_grid:
        dyn_max_new = max(MAX_GEN_TOKENS_DEFAULT, int(np.prod(np.asarray(current_grid).shape) + 64))

    sticky = StickyGrid(current_grid if have_grid else [[0]], patience=MOMENTUM_PATIENCE) if ENABLE_STICKY_MOMENTUM else None
    prev_hash = None

    def _gen_once(step_idx: int, t_eff: int, corruption_p: float, tag_note: str) -> Tuple[Optional[str], Optional[List[List[int]]], str, str]:
        """Return (candidate_answer, candidate_grid, status, decoded_full_raw). status in {'accept','reject_malformed'}"""
        # Corrupt current answer; protect a leading 4-int header if present
        if PROTECT_HEADER:
            hdr, body, has_hdr = split_header_and_body(current_answer)
            body_corrupted = span_corrupt_text_tokenlevel(body, tokenizer, MEAN_SPAN_LEN, corruption_p)
            corrupted = (f"{hdr} {body_corrupted}".strip() if has_hdr else body_corrupted)
        else:
            corrupted = span_corrupt_text_tokenlevel(current_answer, tokenizer, MEAN_SPAN_LEN, corruption_p)

        # Build denoise prompt
        if USE_TIME_TAG:
            tag = f"{TIMESTEP_PREFIX}{t_eff:03d} p={corruption_p:.3f}:"
            if tag_note:
                tag = f"{tag} {tag_note}"
            denoise_prompt = f"{tag} {prompt_clean} {corrupted}".strip()
        else:
            denoise_prompt = f"{prompt_clean} {corrupted}".strip()

        if DEBUG_PRINT:
            print(f"  Denoise Prompt (step {step_idx}): {denoise_prompt[:DEBUG_TRUNC]}{'…' if len(denoise_prompt) > DEBUG_TRUNC else ''}")

        enc = tokenizer(denoise_prompt, max_length=2048, truncation=True, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        gen_kwargs = dict(
            max_new_tokens=dyn_max_new,
            num_beams=1 if not DO_SAMPLE else 1,
            early_stopping=False,
            repetition_penalty=1.0,
            do_sample=bool(DO_SAMPLE),
        )
        if DO_SAMPLE:
            gen_kwargs.update(dict(top_k=50, top_p=0.95))

        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)

        decoded_full = tokenizer.decode(out[0], skip_special_tokens=True).strip()
        if SHOW_RAW_GENERATIONS:
            print(f"  Raw Generation: {decoded_full[:DEBUG_TRUNC]}{'…' if len(decoded_full) > DEBUG_TRUNC else ''}")

        candidate_answer = extract_answer_segment_strict(decoded_full)
        print(f"  Extracted 'toutput1' segment: {candidate_answer[:DEBUG_TRUNC]}{'…' if len(candidate_answer) > DEBUG_TRUNC else ''}")

        candidate_grid = output_to_grid(candidate_answer)
        if not is_grid(candidate_grid):
            print("  Parse: MALFORMED (could not build a rectangular grid).")
            return None, None, "reject_malformed", decoded_full

        shape = np.asarray(candidate_grid).shape
        print(f"  Parse: OK | grid shape={shape[0]}x{shape[1]} | first row: {''.join(str(x) for x in candidate_grid[0][:min(shape[1], 50)])}")
        return candidate_answer, candidate_grid, "accept", decoded_full

    for step in range(1, SCR_STEPS + 1):
        t_eff = SCR_STEPS - step + 1
        p_nominal = _SCR_mask_prob_train_aligned(t_eff, SCR_STEPS, MIN_MASK_PCT, MAX_MASK_PCT, SCHEDULE)

        if DEBUG_PRINT:
            print(f"\n=== [Step {step}] mask≈{p_nominal*100:.1f}% (t_eff={t_eff}) ===")
            print(f"  Current(head): {current_answer.replace(chr(10),'⏎')[:DEBUG_TRUNC]}{'…' if len(current_answer) > DEBUG_TRUNC else ''}")

        # Attempt 1 (nominal noise)
        cand_ans, cand_grid, status, raw1 = _gen_once(step, t_eff, p_nominal, tag_note="")
        if status != "accept":
            # Retry once at lower noise
            p_retry = max(RETRY_P_FLOOR, p_nominal * RETRY_P_FACTOR)
            if DEBUG_PRINT: print(f"    [retry] malformed decode → retrying with lower noise p={p_retry:.3f}")
            cand_ans, cand_grid, status, raw2 = _gen_once(step, t_eff, p_retry, tag_note="(retry)")
            if SHOW_RAW_GENERATIONS and status != "accept":
                # Print a short diff-y hint so you can quickly see both attempts
                print("    Retry also MALFORMED. (First/Second raw generations were shown above.)")

        if status != "accept":
            # Revert: keep current state, do not update
            if DEBUG_PRINT: print(f"    [revert] still malformed after retry — keeping previous grid/text.")
            yield step, None, None, "revert"
            continue

        # Pixel-wise momentum (only if shapes match)
        header_hint, _, _ = split_header_and_body(cand_ans)
        accepted_grid = cand_grid
        if ENABLE_STICKY_MOMENTUM and have_grid and np.asarray(cand_grid).shape == np.asarray(current_grid).shape:
            accepted_grid = sticky.propose(cand_grid)

        # Accept: update chain text/state
        current_grid = accepted_grid
        have_grid = True
        current_answer = build_answer_from_grid(current_grid, header_hint)
        dyn_max_new = max(MAX_GEN_TOKENS_DEFAULT, int(np.prod(np.asarray(current_grid).shape) + 64))

        # Early stop if identical to previous accepted grid
        if IDENTICAL_EARLY_STOP:
            h = hashlib.md5(np.asarray(current_grid, dtype=np.uint8).tobytes()).hexdigest()
            if prev_hash is not None and h == prev_hash:
                print(f"Early stop: grid stabilized at step {step}.")
                yield step, current_answer, current_grid, "accept"
                break
            prev_hash = h

        yield step, current_answer, current_grid, "accept"

# ==============================================================================
# MAIN (single cell usage)
# ==============================================================================
print(f"Loading model from: {MODEL_FOLDER} on {DEVICE}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_FOLDER)

try:
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_FOLDER)
except Exception:
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_FOLDER, from_flax=True)
model.to(DEVICE).eval()
try:
    model.tie_weights()
except Exception:
    pass

# ---- Require ARC prompt ----
if 'prompt' not in globals():
    raise RuntimeError("Please define `prompt` with the ARC prompt text before running this cell.")

# ---- Optional: gold answer for scoring/plots (ignored at test-time if absent) ----
HAS_GOLD = False
correct_answer_grid = None
if 'answer_str' in globals() and isinstance(answer_str, str) and answer_str.strip():
    gold_text_for_parse = extract_answer_segment_strict(answer_str)
    gold_grid_try = output_to_grid(gold_text_for_parse)
    if is_grid(gold_grid_try):
        HAS_GOLD = True
        correct_answer_grid = gold_grid_try
        if DEBUG_PRINT:
            print(f"\n=== GOLD PROVIDED === • shape: {len(correct_answer_grid)}x{len(correct_answer_grid[0])}")

# ---- Baseline zero-shot (Step 00) ----
enc_base = tokenizer(prompt, return_tensors="pt", truncation=True)
enc_base = {k: v.to(DEVICE) for k, v in enc_base.items()}
base_gen_kwargs = dict(max_new_tokens=MAX_GEN_TOKENS_DEFAULT, num_beams=1, early_stopping=False, repetition_penalty=1.0)
if DO_SAMPLE:
    base_gen_kwargs.update(dict(do_sample=True, top_k=50, top_p=0.95))
with torch.no_grad():
    base_out = model.generate(**enc_base, **base_gen_kwargs)
baseline_full = tokenizer.decode(base_out[0], skip_special_tokens=True)

baseline_candidate = extract_answer_segment_strict(baseline_full).strip()
baseline_grid = output_to_grid(baseline_candidate)

base_acc = None
if HAS_GOLD and is_grid(baseline_grid):
    base_acc, _ = rowwise_pixel_accuracy(baseline_grid, correct_answer_grid)

print("\n=== Baseline (Step 00) ===")
if SHOW_RAW_GENERATIONS:
    print(f"  Raw Baseline Generation: {baseline_full[:DEBUG_TRUNC]}{'…' if len(baseline_full) > DEBUG_TRUNC else ''}")
if DEBUG_PRINT:
    print("  Baseline answer segment:", baseline_candidate[:DEBUG_TRUNC] + ('…' if len(baseline_candidate) > DEBUG_TRUNC else ''))
if is_grid(baseline_grid):
    print(f"  Baseline parse: OK | grid shape={len(baseline_grid)}x{len(baseline_grid[0])}")
else:
    print("  Baseline parse: MALFORMED → visualization will show only later accepted steps.")
print(f"Step 00 (Baseline) • RowAcc={('{:.2%}'.format(base_acc) if base_acc is not None else 'N/A (no gold)')}")

# ---- Start SCR from baseline text directly (no shape inference) ----
start_answer_text = baseline_candidate.strip()
if DEBUG_PRINT:
    print("\n=== SCR CONFIG ===")
    print(f"  steps={SCR_STEPS} schedule={SCHEDULE} p:[{MIN_MASK_PCT}→{MAX_MASK_PCT}] mean_span={MEAN_SPAN_LEN}")
    print("  Momentum:", "on" if ENABLE_STICKY_MOMENTUM else "off")
    print("  Retry/Revert on malformed:", "on")

# ---- Run SCR ----
print("\n=== SCR Denoise ===")
titled: List[Tuple[str, List[List[int]]]] = []
if is_grid(baseline_grid):
    titled.append(("Baseline", baseline_grid))

best_pair = ("Baseline", baseline_grid)
best_acc = base_acc if (HAS_GOLD and base_acc is not None) else None

iterator = SCR_denoise_iter(tokenizer, model, prompt, start_answer_text)

for (t, answer_t, grid_t, status) in iterator:
    if status == "accept" and is_grid(grid_t):
        title = f"SCR {t}"
        titled.append((title, grid_t))
        if HAS_GOLD:
            acc_t, _ = rowwise_pixel_accuracy(grid_t, correct_answer_grid)
            print(f"Step {t:02d} • RowAcc={acc_t:.2%}")
            if best_acc is None or acc_t > best_acc:
                best_acc, best_pair = acc_t, (title, grid_t)
    else:
        if DEBUG_PRINT:
            print(f"Step {t:02d} • reverted (no parse)")

# ---- Visualization ----
fig = plot_prediction_strip(correct_answer_grid if HAS_GOLD else None, titled if titled else [("Baseline", [[0]])])
output_plot_path = "refine_test_output.png"
plt.savefig(output_plot_path, dpi=150, bbox_inches='tight')
print(f"\n[Plot saved to: {output_plot_path}]")
plt.close(fig)

if HAS_GOLD and base_acc is not None and best_acc is not None:
    print("="*60)
    print(f"Baseline Acc: {base_acc:.2%}")
    print(f"Best SCR Step: {best_pair[0]} | Best SCR Acc: {best_acc:.2%}")
    print("="*60)
