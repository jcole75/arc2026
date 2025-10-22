#!/usr/bin/env python3
"""Batch refinement evaluation over an ARC dataset."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.modules import config
from src.modules.grid_utils import makeprompt, output_to_grid, is_grid
from src.modules.refine_utils import ensure_general_prompt_prefix

# Use non-interactive backend for headless environments
plt.switch_backend("Agg")

# ==============================================================================
# CONFIG (matches refine_test defaults where possible)
# ==============================================================================
# MODEL_FOLDER = "/mnt/models/jack-arc/arc-codet5-large-ar-refine"
MODEL_FOLDER = "./model_fine_tuned"
DEVICE_DEFAULT = "cuda" if torch.cuda.is_available() else "cpu"

SCR_STEPS = 8
TIMESTEP_PREFIX = "diff_t="
SCHEDULE = "cosine"
MIN_MASK_PCT = 60.0
MAX_MASK_PCT = 60.0
MEAN_SPAN_LEN = 1
USE_TIME_TAG = True
ANSWER_ONLY = True
PLACE_TAG_AFTER_PREFIX = True
PROTECT_HEADER = True
DO_SAMPLE = False
MAX_GEN_TOKENS_DEFAULT = 600

RETRY_P_FACTOR = 0.95
RETRY_P_FLOOR = 0.08

ENABLE_STICKY_MOMENTUM = False
MOMENTUM_PATIENCE = 3

DEBUG_TRUNC = 200

_CMAP = ListedColormap(
    ["#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00", "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870C25"]
)
_NORM = Normalize(vmin=0, vmax=9)


# ==============================================================================
# Helpers replicated from refine_test (kept minimal and import-safe)
# ==============================================================================
def rowwise_pixel_accuracy(predicted_grid: List[List[int]], correct_grid: List[List[int]]) -> Tuple[float, Optional[np.ndarray]]:
    if not (is_grid(correct_grid) and is_grid(predicted_grid)):
        return 0.0, None
    corr = np.asarray(correct_grid, dtype=int)
    pred = np.asarray(predicted_grid, dtype=int)
    h_corr, w_corr = corr.shape

    diff_map = np.ones((h_corr, w_corr), dtype=int)
    row_accs: List[float] = []
    for r in range(h_corr):
        if r >= pred.shape[0]:
            row_accs.append(0.0)
            continue
        comp_len = min(w_corr, pred.shape[1])
        eq = (pred[r, :comp_len] == corr[r, :comp_len]).astype(int)
        diff_map[r, :comp_len] = 1 - eq
        wrong = int((1 - eq).sum()) + max(0, w_corr - pred.shape[1])
        row_accs.append((w_corr - wrong) / float(w_corr))
    return (float(np.mean(row_accs)) if row_accs else 0.0), diff_map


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


def span_corrupt_text_tokenlevel(text: str, tokenizer, mean_len: int, prob: float) -> str:
    tokens = tokenizer.tokenize(text)
    if not tokens:
        return text
    n = len(tokens)
    target = int(n * prob)
    if target <= 0:
        return text

    mask = np.zeros(n, dtype=bool)
    spans: List[Tuple[int, int]] = []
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


def extract_answer_segment_strict(full_text: str) -> str:
    if not isinstance(full_text, str):
        return ""
    match = None
    try:
        match = next(
            (m for m in re.finditer(r"\btoutput1\s+((?:\d+\s+\d+\s+\d+\s+\d+\s+)?[0-9\s]+)", full_text, flags=re.I)),
            None,
        )
    except Exception:
        match = None
    if match:
        return match.group(1).strip()
    m2 = re.search(r"(?:^|[^a-zA-Z0-9])toutput1\s+(.+)", full_text, flags=re.S)
    return (m2.group(1).split(".")[0].strip() if m2 else full_text.strip())


def split_header_and_body(text: str, num_header_ints: int = 4) -> Tuple[str, str, bool]:
    if not isinstance(text, str):
        return "", "", False
    toks = text.strip().split()
    ints = []
    i = 0
    while i < len(toks) and len(ints) < num_header_ints:
        try:
            int(toks[i])
            ints.append(toks[i])
            i += 1
        except Exception:
            break
    if len(ints) == num_header_ints:
        return " ".join(ints), " ".join(toks[i:]), True
    return "", text.strip(), False


def _parse_model_output(raw_text: str) -> Tuple[str, Optional[List[List[int]]], bool]:
    if not isinstance(raw_text, str):
        raw_text = str(raw_text)
    candidates: List[str] = []
    strict = extract_answer_segment_strict(raw_text).strip()
    if strict:
        candidates.append(strict)

    lower = raw_text.lower()
    if "toutput1" in lower:
        split_idx = lower.find("toutput1")
        after = raw_text[split_idx + len("toutput1") :].strip()
        if after:
            candidates.append(after)
            candidates.append(after.split(".", 1)[0].strip())
    flattened = raw_text.replace("\n", " ")
    if flattened.strip():
        candidates.append(flattened.strip())
    if raw_text.strip():
        candidates.append(raw_text.strip())

    seen: set[str] = set()
    for cand in candidates:
        cand = cand.strip()
        if not cand or cand in seen:
            continue
        seen.add(cand)
        grid = output_to_grid(cand)
        if is_grid(grid):
            return cand, grid, True

    fallback = strict if strict else raw_text.strip()
    grid = output_to_grid(fallback) if fallback else None
    return fallback, grid if is_grid(grid) else None, bool(is_grid(grid))


def plot_prediction_strip(correct_grid: Optional[List[List[int]]], titled_grids: List[Tuple[str, List[List[int]]]]):
    if correct_grid is None:
        n = len(titled_grids)
        fig, axs = plt.subplots(1, n, figsize=(n * 2.1, 2.8), squeeze=False)
        for j, (title, grid) in enumerate(titled_grids):
            _plot_grid(axs[0, j], grid, title)
        fig.suptitle("Prediction Strip (no gold)", fontsize=14)
        plt.subplots_adjust(top=0.85, wspace=0.4, hspace=0.35)
        return fig

    items = [("Correct", correct_grid)] + titled_grids
    n = len(items)
    fig, axs = plt.subplots(2, n, figsize=(n * 2.1, 5.0), squeeze=False)
    err_cmap = ListedColormap(["#111111", "#FF4136"])

    for j, (title, grid) in enumerate(items):
        if j == 0:
            acc = 1.0
            diff_map = np.zeros_like(np.asarray(correct_grid), dtype=int)
        else:
            acc, diff_map = rowwise_pixel_accuracy(grid, correct_grid)
        _plot_grid(axs[0, j], grid, f"{title}\nRowAcc={acc:.1%}")
        axs[1, j].imshow(diff_map, cmap=err_cmap, norm=Normalize(vmin=0, vmax=1), origin="upper")
        axs[1, j].set_title("Errors", fontsize=10)
        axs[1, j].set_xticks([])
        axs[1, j].set_yticks([])
    fig.suptitle("Final Comparison Strip", fontsize=14)
    plt.subplots_adjust(top=0.88, wspace=0.4, hspace=0.35)
    return fig


def _plot_grid(ax, grid: List[List[int]], title: str = "") -> None:
    g = np.asarray(grid, dtype=int)
    ax.imshow(g, cmap=_CMAP, norm=_NORM, origin="upper")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    if g.size:
        ax.hlines(np.arange(g.shape[0]) + 0.5, -0.5, g.shape[1] - 0.5, linewidth=0.5, color="gray", alpha=0.5)
        ax.vlines(np.arange(g.shape[1]) + 0.5, -0.5, g.shape[0] - 0.5, linewidth=0.5, color="gray", alpha=0.5)
    ax.set_aspect("equal", adjustable="box")


# ==============================================================================
# Data structures
# ==============================================================================
@dataclass
class StepResult:
    step: int
    answer_text: str
    grid: Optional[List[List[int]]]
    parsed_ok: bool
    row_acc: Optional[float]
    raw_generation: str
    status: str


@dataclass
class EvalItem:
    task_id: str
    prompt: str
    prompt_clean: str
    gold_grid: Optional[List[List[int]]]
    current_answer: str = ""
    current_grid: Optional[List[List[int]]] = None
    history: List[StepResult] = field(default_factory=list)
    dyn_max_new: int = MAX_GEN_TOKENS_DEFAULT


# ==============================================================================
# Core utilities
# ==============================================================================
def _chunked(iterable: Iterable[Any], n: int) -> Iterable[List[Any]]:
    chunk: List[Any] = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == n:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _load_dataset(data_path: str, limit: Optional[int], seed: Optional[int]) -> List[Tuple[str, Dict[str, Any]]]:
    with open(data_path, "r") as f:
        payload = json.load(f)
    items = list(payload.items())
    if seed is not None:
        random.Random(seed).shuffle(items)
    if limit is not None:
        items = items[:limit]
    return items


def _load_solutions(solutions_path: Optional[str]) -> Dict[str, Any]:
    if not solutions_path:
        return {}
    if not Path(solutions_path).exists():
        raise FileNotFoundError(f"Solutions file not found: {solutions_path}")
    with open(solutions_path, "r") as f:
        payload = json.load(f)
    return payload


def _get_prompt_prefixes(model_path: str) -> Tuple[str, str]:
    settings = getattr(config, "MODEL_SETTINGS", {}).get(model_path, {}) or {}
    general_settings = settings.get("general", {}) or {}
    prompt_settings = general_settings.get("prompt_settings") or {}
    general_prefix = str(prompt_settings.get("general_prefix") or "")
    refine_prefix = str(prompt_settings.get("refine_prefix") or general_prefix)
    return general_prefix, refine_prefix


def build_eval_items(
    data_path: str,
    solutions_path: Optional[str],
    limit: Optional[int],
    seed: Optional[int],
    model_path: Optional[str] = None,
) -> List[EvalItem]:
    dataset = _load_dataset(data_path, limit, seed)
    solutions = _load_solutions(solutions_path)
    items: List[EvalItem] = []

    prefix_model_path = model_path or MODEL_FOLDER
    general_prefix, refine_prefix = _get_prompt_prefixes(prefix_model_path)

    for task_id, task in dataset:
        prompt_raw = makeprompt(task)
        prompt = ensure_general_prompt_prefix(prompt_raw, general_prefix, refine_prefix).rstrip() + " "
        prompt_clean = prompt.strip()
        gold_grid = None

        if task_id in solutions:
            sol_entry = solutions[task_id]
            if isinstance(sol_entry, list) and sol_entry:
                first_output = sol_entry[0]
                gold_grid = first_output if is_grid(first_output) else None

        items.append(EvalItem(task_id=task_id, prompt=prompt, prompt_clean=prompt_clean, gold_grid=gold_grid))
    return items


def _prepare_generation_kwargs() -> Dict[str, Any]:
    kwargs: Dict[str, Any] = dict(
        max_new_tokens=MAX_GEN_TOKENS_DEFAULT,
        num_beams=1 if not DO_SAMPLE else 1,
        early_stopping=False,
        repetition_penalty=1.0,
    )
    if DO_SAMPLE:
        kwargs.update(dict(do_sample=True, top_k=50, top_p=0.95))
    return kwargs


def generate_texts(
    tokenizer,
    model,
    prompts: List[str],
    batch_size: int,
    device: torch.device,
    gen_kwargs: Dict[str, Any],
) -> List[str]:
    outputs: List[str] = []
    for batch_prompts in _chunked(prompts, batch_size):
        enc = tokenizer(list(batch_prompts), max_length=2048, padding=True, truncation=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
        outputs.extend(text.strip() for text in decoded)
    return outputs


def run_baseline(
    items: List[EvalItem],
    tokenizer,
    model,
    batch_size: int,
    device: torch.device,
    gen_kwargs: Dict[str, Any],
) -> None:
    prompts = [item.prompt for item in items]
    raw_outputs = generate_texts(tokenizer, model, prompts, batch_size, device, gen_kwargs)

    for item, raw in zip(items, raw_outputs):
        answer_text, grid, parsed = _parse_model_output(raw)
        row_acc = None
        if parsed and item.gold_grid is not None and is_grid(item.gold_grid):
            row_acc, _ = rowwise_pixel_accuracy(grid, item.gold_grid)
        item.current_answer = answer_text
        item.current_grid = grid if parsed else None
        if parsed and item.current_grid is not None:
            dims = np.asarray(item.current_grid).shape
            cell_budget = int(np.prod(dims)) if dims else 0
            item.dyn_max_new = max(MAX_GEN_TOKENS_DEFAULT, cell_budget + 64)
        item.history.append(
            StepResult(
                step=0,
                answer_text=answer_text,
                grid=item.current_grid,
                parsed_ok=parsed,
                row_acc=row_acc,
                raw_generation=raw,
                status="baseline",
            )
        )


def _build_denoise_prompt(
    item: EvalItem,
    tokenizer,
    corruption_p: float,
    t_eff: int,
    tag_note: str,
) -> str:
    current_answer = item.current_answer.strip()
    hdr, body, has_hdr = split_header_and_body(current_answer)
    body_to_corrupt = body if PROTECT_HEADER else current_answer
    corrupted_body = span_corrupt_text_tokenlevel(body_to_corrupt, tokenizer, MEAN_SPAN_LEN, corruption_p)
    if PROTECT_HEADER and has_hdr:
        corrupted = f"{hdr} {corrupted_body}".strip()
    else:
        corrupted = corrupted_body

    base_prompt = item.prompt_clean
    if USE_TIME_TAG:
        tag = f"{TIMESTEP_PREFIX}{t_eff:03d} p={corruption_p:.3f}:"
        if tag_note:
            tag += f" {tag_note}"
        return f"{tag} {base_prompt} {corrupted}".strip()
    return f"{base_prompt} {corrupted}".strip()


def _decode_attempt(
    items: List[EvalItem],
    tokenizer,
    model,
    batch_size: int,
    device: torch.device,
    gen_kwargs: Dict[str, Any],
    corruption_p: float,
    t_eff: int,
    tag_note: str,
) -> List[StepResult]:
    prompts = [_build_denoise_prompt(item, tokenizer, corruption_p, t_eff, tag_note) for item in items]
    raw_outputs = generate_texts(tokenizer, model, prompts, batch_size, device, gen_kwargs)

    attempt_results: List[StepResult] = []
    for item, raw in zip(items, raw_outputs):
        answer_text, grid, parsed = _parse_model_output(raw)
        row_acc = None
        if parsed and item.gold_grid is not None and is_grid(item.gold_grid):
            row_acc, _ = rowwise_pixel_accuracy(grid, item.gold_grid)
        attempt_results.append(
            StepResult(
                step=-1,  # placeholder; caller sets true step
                answer_text=answer_text,
                grid=grid if parsed else None,
                parsed_ok=parsed,
                row_acc=row_acc,
                raw_generation=raw,
                status="accept" if parsed else "reject_malformed",
            )
        )
    return attempt_results


def run_refinement_steps(
    items: List[EvalItem],
    tokenizer,
    model,
    batch_size: int,
    device: torch.device,
    gen_kwargs: Dict[str, Any],
) -> Dict[int, List[StepResult]]:
    per_step_records: Dict[int, List[StepResult]] = {0: [res for item in items for res in item.history if res.step == 0]}

    for step in range(1, SCR_STEPS + 1):
        t_eff = SCR_STEPS - step + 1
        p_nominal = _SCR_mask_prob_train_aligned(t_eff, SCR_STEPS, MIN_MASK_PCT, MAX_MASK_PCT, SCHEDULE)

        primary = _decode_attempt(items, tokenizer, model, batch_size, device, gen_kwargs, p_nominal, t_eff, "")
        needs_retry: List[int] = [idx for idx, res in enumerate(primary) if not res.parsed_ok]

        retry_results: Dict[int, StepResult] = {}
        if needs_retry:
            p_retry = max(RETRY_P_FLOOR, p_nominal * RETRY_P_FACTOR)
            subset_items = [items[idx] for idx in needs_retry]
            retry = _decode_attempt(
                subset_items, tokenizer, model, batch_size, device, gen_kwargs, p_retry, t_eff, "(retry)"
            )
            for local_idx, res in enumerate(retry):
                original_idx = needs_retry[local_idx]
                retry_results[original_idx] = res

        step_outputs: List[StepResult] = []
        for idx, item in enumerate(items):
            candidate = primary[idx]
            final = candidate
            if not candidate.parsed_ok and idx in retry_results:
                final = retry_results[idx]

            parsed = final.parsed_ok
            if parsed and final.grid is not None:
                item.current_answer = final.answer_text
                item.current_grid = final.grid
                dims = np.asarray(item.current_grid).shape
                cell_budget = int(np.prod(dims)) if dims else 0
                item.dyn_max_new = max(MAX_GEN_TOKENS_DEFAULT, cell_budget + 64)
                item.history.append(
                    StepResult(
                        step=step,
                        answer_text=final.answer_text,
                        grid=final.grid,
                        parsed_ok=True,
                        row_acc=final.row_acc,
                        raw_generation=final.raw_generation,
                        status="accept",
                    )
                )
                step_outputs.append(item.history[-1])
            else:
                # Revert: keep previous answer/grid
                revert_result = StepResult(
                    step=step,
                    answer_text=item.current_answer,
                    grid=item.current_grid,
                    parsed_ok=False,
                    row_acc=None,
                    raw_generation=final.raw_generation,
                    status="revert",
                )
                item.history.append(revert_result)
                step_outputs.append(revert_result)

        per_step_records[step] = step_outputs

    return per_step_records


def summarize_step(records: List[StepResult], items: List[EvalItem]) -> Dict[str, Any]:
    total = len(records)
    parsed = sum(1 for r in records if r.parsed_ok)
    acc_values = [r.row_acc for r in records if r.row_acc is not None]
    mean_acc = float(np.mean(acc_values)) if acc_values else None
    median_acc = float(np.median(acc_values)) if acc_values else None
    gold_total = sum(1 for item in items if item.gold_grid is not None and is_grid(item.gold_grid))
    exact = 0
    for res, item in zip(records, items):
        if (
            res.parsed_ok
            and res.grid is not None
            and item.gold_grid is not None
            and is_grid(item.gold_grid)
            and res.grid == item.gold_grid
        ):
            exact += 1
    return {
        "total": total,
        "parsed": parsed,
        "parse_rate": parsed / total if total else 0.0,
        "mean_row_acc": mean_acc,
        "median_row_acc": median_acc,
        "gold_total": gold_total,
        "exact_match": exact,
        "exact_rate": (exact / gold_total) if gold_total else None,
    }


def summarize_best_histories(items: List[EvalItem]) -> Dict[str, Any]:
    best_accs: List[float] = []
    ever_parsed = 0
    exact_any = 0
    for item in items:
        best = None
        matched_exact = False
        for res in item.history:
            if res.parsed_ok and res.row_acc is not None:
                if best is None or res.row_acc > best:
                    best = res.row_acc
            if (
                res.parsed_ok
                and res.grid is not None
                and item.gold_grid is not None
                and is_grid(item.gold_grid)
                and res.grid == item.gold_grid
            ):
                matched_exact = True
        if best is not None:
            best_accs.append(best)
            ever_parsed += 1
        if matched_exact:
            exact_any += 1
    summary: Dict[str, Any] = {
        "ever_parsed": ever_parsed,
        "best_mean_acc": float(np.mean(best_accs)) if best_accs else None,
        "best_median_acc": float(np.median(best_accs)) if best_accs else None,
        "exact_any": exact_any,
    }
    return summary


def render_visualizations(
    items: List[EvalItem],
    vis_count: int,
    output_dir: Path,
) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = items[:vis_count]
    saved_paths: List[Path] = []

    for idx, item in enumerate(selected):
        titled: List[Tuple[str, List[List[int]]]] = []
        for res in item.history:
            if res.step == 0 and res.parsed_ok and res.grid is not None:
                titled.append(("Baseline", res.grid))
            elif res.step > 0 and res.parsed_ok and res.grid is not None:
                titled.append((f"Step {res.step}", res.grid))

        fig = plot_prediction_strip(item.gold_grid, titled if titled else [])
        fig_path = output_dir / f"{item.task_id}_strip.png"
        fig.savefig(fig_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(fig_path)
    return saved_paths


# ==============================================================================
# CLI
# ==============================================================================
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Batch refinement evaluation on an ARC dataset")
    ap.add_argument("--data-path", default=os.environ.get("DATA_PATH"), help="Path to ARC challenge JSON.")
    ap.add_argument(
        "--solutions-path",
        default=os.environ.get("SOLUTIONS_PATH"),
        help="Optional path to ARC solutions JSON for scoring.",
    )
    ap.add_argument("--model-folder", default=os.environ.get("MODEL_FOLDER", MODEL_FOLDER), help="Model identifier or path.")
    ap.add_argument("--batch-size", type=int, default=2, help="Generation batch size.")
    ap.add_argument("--device", default=os.environ.get("DEVICE", DEVICE_DEFAULT), help="Computation device.")
    ap.add_argument("--limit", type=int, default=None, help="Optional limit on number of tasks.")
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for sampling tasks (also used for corruption noise).",
    )
    ap.add_argument("--vis-count", type=int, default=4, help="Number of examples to visualize.")
    ap.add_argument(
        "--vis-dir",
        default="refine_eval_examples",
        help="Directory where visualization PNGs will be saved.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data_path:
        raise ValueError("Data path must be provided via --data-path or DATA_PATH environment variable.")

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_folder)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_folder)
    model.to(device).eval()
    try:
        model.tie_weights()
    except Exception:
        pass

    items = build_eval_items(args.data_path, args.solutions_path, args.limit, args.seed, args.model_folder)
    gen_kwargs = _prepare_generation_kwargs()

    print(f"Loaded {len(items)} evaluation tasks from {args.data_path}")
    if args.solutions_path:
        print(f"Using solutions from {args.solutions_path}")

    print("\n=== Baseline pass ===")
    run_baseline(items, tokenizer, model, args.batch_size, device, gen_kwargs)
    per_step_records = run_refinement_steps(items, tokenizer, model, args.batch_size, device, gen_kwargs)

    print("\n=== Step statistics ===")
    gold_total = sum(1 for item in items if item.gold_grid is not None and is_grid(item.gold_grid))

    for step in range(0, SCR_STEPS + 1):
        summary = summarize_step(per_step_records[step], items)
        parse_rate = summary["parse_rate"] * 100.0
        mean_acc = summary["mean_row_acc"]
        median_acc = summary["median_row_acc"]
        acc_str = (
            f"mean={mean_acc:.2%} median={median_acc:.2%}" if mean_acc is not None else "mean=N/A median=N/A"
        )
        if summary["exact_rate"] is not None:
            exact_pct = summary["exact_rate"] * 100.0
            exact_str = f" exact={summary['exact_match']}/{summary['gold_total']} ({exact_pct:.1f}%)"
        else:
            exact_str = ""
        print(
            f"Step {step:02d}: parsed {summary['parsed']}/{summary['total']} "
            f"({parse_rate:.1f}%), {acc_str}{exact_str}"
        )

    best_summary = summarize_best_histories(items)
    if best_summary["best_mean_acc"] is not None:
        print(
            f"\nBest per-task row accuracy (among {best_summary['ever_parsed']} tasks with gold): "
            f"mean={best_summary['best_mean_acc']:.2%}, median={best_summary['best_median_acc']:.2%}"
        )
    if gold_total:
        print(f"Exact match achieved for {best_summary['exact_any']}/{gold_total} tasks across all steps.")

    vis_paths = render_visualizations(items, args.vis_count, Path(args.vis_dir))
    if vis_paths:
        print("\nVisualization files:")
        for path in vis_paths:
            print(f"  - {path}")


if __name__ == "__main__":
    main()
