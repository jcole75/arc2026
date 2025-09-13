#!/usr/bin/env python3
"""torch_beam_search_inference.py

PyTorch beam-search candidate generation for TTRL and creation of DPO pairs.
Outputs CSV with columns: prompt, correct_answer, incorrect_answer, original_task_id
"""
from __future__ import annotations
import argparse, logging, os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset as TorchDataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from .grid_utils import output_to_grid

# Fix T5GemmaConfig compatibility with newer transformers versions
try:
    from transformers.models.t5gemma.configuration_t5gemma import T5GemmaConfig
    # Monkey patch to add num_hidden_layers to T5GemmaConfig
    def t5gemma_getattribute(self, key):
        if key == 'num_hidden_layers' and hasattr(self, 'decoder') and hasattr(self.decoder, 'num_hidden_layers'):
            return self.decoder.num_hidden_layers
        return object.__getattribute__(self, key)
    T5GemmaConfig.__getattribute__ = t5gemma_getattribute
    print("Applied T5GemmaConfig compatibility fix for num_hidden_layers in torch_beam_search_inference")
except ImportError:
    print("T5GemmaConfig not found, skipping compatibility fix")

logger = logging.getLogger(__name__)


# ------------------------- Utilities -------------------------

def rowwise_char_diff(a: str, b: str) -> float:
    """Row-wise normalized character difference (0=identical, 1=different)."""
    if not a or not b: return 1.0
    ra, rb = a.strip().split(), b.strip().split()
    if len(ra) != len(rb): return 1.0
    total = diff = 0
    for x, y in zip(ra, rb):
        m = max(len(x), len(y)); total += m
        for i in range(m):
            cx = x[i] if i < len(x) else ""
            cy = y[i] if i < len(y) else ""
            diff += (cx != cy)
    return (diff / total) if total else 1.0


def _ensure_return_sequences_ok(num_beams: int, num_return_sequences: int):
    if num_return_sequences > num_beams:
        raise ValueError(f"num_return_sequences ({num_return_sequences}) cannot exceed num_beams ({num_beams}) for deterministic beam search.")


# ------------------------- Sampling helpers -------------------------

def sample_per_task(df: pd.DataFrame, samples_per_task) -> pd.DataFrame:
    """Take first N per task_id (or multiple Ns if list). Graceful fallback if no task_id."""
    if "task_id" not in df.columns:
        logger.warning("No 'task_id' column present; falling back to head().")
        return df.head((max(samples_per_task) if isinstance(samples_per_task, list) else samples_per_task) * 10)
    frames = []
    for _, tdf in df.groupby("task_id"):
        if isinstance(samples_per_task, list):
            for n in samples_per_task: frames.append(tdf.head(n))
        else:
            frames.append(tdf.head(samples_per_task))
    out = pd.concat(frames, ignore_index=True)
    logger.info("Per-task sampling -> %d rows across %d tasks", len(out), out["task_id"].nunique())
    return out


# ------------------------- Dataset -------------------------

@dataclass
class _Item:
    prompt: str; correct_answer: str; task_id: Optional[str]

class _PromptDataset(TorchDataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self): return len(self.df)

    def __getitem__(self, i) -> _Item:
        r = self.df.iloc[i]
        return _Item(str(r["prompt"]), str(r["correct_answer"]), r.get("task_id") if "task_id" in self.df.columns else None)


def _collate(batch: List[_Item], tokenizer, max_input_length: int):
    prompts = [b.prompt for b in batch]
    tok = tokenizer(prompts, max_length=max_input_length, truncation=True, padding=True, return_tensors="pt")
    return tok, {"prompts": prompts, "correct": [b.correct_answer for b in batch], "task_ids": [b.task_id for b in batch]}


# ------------------------- Generation -------------------------

def generate_beam_search_candidates(
    model: AutoModelForSeq2SeqLM,
    tokenizer: AutoTokenizer,
    dataset_file: str,
    batch_size: int = 4,
    num_beams: int = 8,
    num_return_sequences: int = 6,
    temperature: float = 1.2,
    max_input_length: int = 3000,
    max_output_length: int = 600,
    diversity_penalty: float = 1.0,
    num_beam_groups: int = 2,
    samples_per_task: Optional[int] = None,
    device: Optional[str] = None,
) -> pd.DataFrame:
    _ensure_return_sequences_ok(num_beams, num_return_sequences)

    df = pd.read_csv(dataset_file)
    logger.info("Loaded %d rows for torch beam search", len(df))
    if samples_per_task is not None: df = sample_per_task(df, samples_per_task)

    dataset = _PromptDataset(df)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=lambda b: _collate(b, tokenizer, max_input_length),
                        pin_memory=(device == "cuda"))

    preds = []
    with torch.inference_mode():
        from tqdm import tqdm
        for tokenized, meta in tqdm(loader, desc="Torch Beam Search"):
            gen_kwargs = dict(
                max_length=max_output_length,
                num_beams=num_beams,
                num_return_sequences=num_return_sequences,
                num_beam_groups=num_beam_groups,
                diversity_penalty=diversity_penalty,
                early_stopping=True,
                do_sample=False,
            )
            if num_beams == 1 and temperature and temperature > 0:
                gen_kwargs.update(dict(temperature=temperature, do_sample=True))

            seqs = model.generate(
                input_ids=tokenized["input_ids"].to(device),
                attention_mask=tokenized["attention_mask"].to(device),
                **gen_kwargs,
            )
            decoded = tokenizer.batch_decode(seqs, skip_special_tokens=True)
            for i in range(0, len(decoded), num_return_sequences):
                preds.append(decoded[i:i + num_return_sequences])

    pred_cols = [f"candidate_{i+1}" for i in range(num_return_sequences)]
    return pd.concat([df.iloc[:len(preds)].reset_index(drop=True), pd.DataFrame(preds, columns=pred_cols)], axis=1)


# ------------------------- Candidate filtering -> DPO pairs -------------------------

def _normalize_k(k: Optional[object], max_len: int) -> Optional[int]:
    """Normalize k to a safe integer within [0, max_len]. Returns None for unlimited."""
    if k is None:
        return None
    try:
        if isinstance(k, (list, tuple)):
            k_ints = [int(x) for x in k if x is not None]
            k = max(k_ints) if k_ints else None
        else:
            k = int(k)
    except Exception:
        k = None
    if k is None:
        return None
    if k < 0:
        k = 0
    return min(k, max_len)


def _select_incorrects(cands: List[str], correct: str, k: Optional[object], strategy: str, diff_method: str) -> List[str]:
    cands = [c for c in cands if c and c != correct]
    k_norm = _normalize_k(k, len(cands))
    if not k_norm:
        return cands
    if diff_method == "rowwise_char":
        scored = [(rowwise_char_diff(correct, c), c) for c in cands]
    else:
        # minimal "wordwise": difference by whitespace-equality
        scored = [(0.0 if (correct.strip() == c.strip()) else 1.0, c) for c in cands]

    if strategy == "max_diff":
        scored.sort(key=lambda x: x[0], reverse=True); return [c for _, c in scored[:k_norm]]
    if strategy == "min_diff":
        scored.sort(key=lambda x: x[0]); return [c for _, c in scored[:k_norm]]
    if strategy == "min_max_diff":
        scored.sort(key=lambda x: x[0]); half = k_norm // 2
        low = [c for _, c in scored[:half]]
        high = [c for _, c in scored[-(k_norm - half):]] if k_norm > half else []
        return low + high
    return cands[:k_norm]


def filter_incorrect_candidates(
    df_with_candidates: pd.DataFrame,
    correct_answer_col: str = "correct_answer",
    candidate_cols: Optional[List[str]] = None,
    samples_per_task: Optional[int] = None,
    selection_strategy: str = "max_diff",
    diff_method: str = "rowwise_char",
    exclude_when_first_correct: bool = True,
    prefer_unparsable_as_negative: bool = False,
) -> pd.DataFrame:
    candidate_cols = candidate_cols or [c for c in df_with_candidates.columns if c.startswith("candidate_")]
    rows = []
    excluded_first = 0

    for idx, r in df_with_candidates.iterrows():
        correct = str(r[correct_answer_col]).strip()
        prompt = str(r["prompt"])
        if not correct or correct.lower() == "nan": continue

        if exclude_when_first_correct and candidate_cols:
            first = str(r[candidate_cols[0]]).strip()
            if first == correct:
                excluded_first += 1
                continue

        cands = []
        for c in candidate_cols:
            val = r[c]
            if pd.isna(val) or val is None:
                continue
            val_str = str(val).strip()
            if not val_str or val_str.lower() == 'nan':
                continue
            cands.append(val_str)

        # Optionally prioritize unparsable generations as negatives
        chosen: List[str] = []
        k_norm = _normalize_k(samples_per_task, len(cands))
        if prefer_unparsable_as_negative and cands:
            unparsable = [c for c in cands if output_to_grid(c) is None]
            parsable = [c for c in cands if c not in unparsable]
            if k_norm is None:
                # Unlimited negatives: take all unparsable first, then all parsable
                chosen = list(unparsable) + _select_incorrects(parsable, correct, None, selection_strategy, diff_method)
            else:
                take_u = min(k_norm, len(unparsable))
                chosen = list(unparsable[:take_u])
                rem = k_norm - take_u
                if rem > 0 and parsable:
                    chosen.extend(_select_incorrects(parsable, correct, rem, selection_strategy, diff_method))
        else:
            chosen = _select_incorrects(cands, correct, k_norm, selection_strategy, diff_method)

        for cand in chosen:
            rows.append({
                "prompt": prompt,
                "correct_answer": correct,
                "incorrect_answer": cand,
                "original_task_id": r.get("task_id", idx)
            })

    out = pd.DataFrame(rows)
    if len(out):
        before = len(out)
        out = out[out.correct_answer != out.incorrect_answer].drop_duplicates(subset=["prompt", "correct_answer", "incorrect_answer"])
        logger.info("Deduped DPO pairs: %d -> %d", before, len(out))
    if exclude_when_first_correct and excluded_first:
        logger.info("Excluded %d rows where first candidate already matched correct answer", excluded_first)
    logger.info("Created %d DPO training pairs", len(out))
    return out


def run_beam_search_for_ttrl(
    model: AutoModelForSeq2SeqLM,
    tokenizer: AutoTokenizer,
    dataset_file: str,
    output_file: str,
    batch_size: int = 4,
    num_beams: int = 8,
    num_return_sequences: int = 6,
    diversity_penalty: float = 1.0,
    num_beam_groups: int = 2,
    max_input_length: int = 3000,
    max_output_length: int = 600,
    temperature: float = 1.2,
    samples_per_task: Optional[int] = None,
    selection_strategy: str = "max_diff",
    diff_method: str = "rowwise_char",
    exclude_when_first_correct: bool = True,
    prefer_unparsable_as_negative: bool = False,
) -> str:
    logging.basicConfig(level=logging.INFO)
    logger.info("[Torch] Starting beam search candidate generation for TTRL")

    cdf = generate_beam_search_candidates(
        model, tokenizer, dataset_file, batch_size, num_beams, num_return_sequences,
        temperature, max_input_length, max_output_length, diversity_penalty, num_beam_groups,
        samples_per_task=samples_per_task,
    )
    dpo_df = filter_incorrect_candidates(
        cdf, samples_per_task=samples_per_task, selection_strategy=selection_strategy,
        diff_method=diff_method, exclude_when_first_correct=exclude_when_first_correct,
        prefer_unparsable_as_negative=prefer_unparsable_as_negative,
    )
    dpo_df.to_csv(output_file, index=False)
    logger.info("[Torch] Saved %d DPO training pairs to %s", len(dpo_df), output_file)

    try:
        if os.getenv("TTRL_GENERATE_LOCAL_HTML", "").lower() in ("1", "true", "yes"):
            from generate_ttrl_inspection import create_ttrl_inspection_report
            html_out = output_file.replace(".csv", "_inspection.html")
            model_name = os.path.basename(output_file).replace("ttrl_dpo_", "").replace(".csv", "")
            create_ttrl_inspection_report(dpo_df, html_out, model_name)
            logger.info("[Torch] Inspection report: %s", html_out)
    except Exception as e:
        logger.warning("[Torch] Failed to generate inspection report: %s", e)
    return output_file


# ------------------------- CLI -------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_beams", type=int, default=8)
    ap.add_argument("--num_return_sequences", type=int, default=6)
    ap.add_argument("--diversity_penalty", type=float, default=1.0)
    ap.add_argument("--num_beam_groups", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=1.2)
    ap.add_argument("--max_input_length", type=int, default=3000)
    ap.add_argument("--max_output_length", type=int, default=600)
    ap.add_argument("--samples_per_task", type=int)
    ap.add_argument("--selection_strategy", default="max_diff", choices=["max_diff", "min_diff", "min_max_diff"])
    ap.add_argument("--diff_method", default="rowwise_char", choices=["rowwise_char", "wordwise"])
    ap.add_argument("--exclude_when_first_correct", action="store_true")
    ap.add_argument("--prefer_unparsable_as_negative", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_path)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(args.model_path)
    run_beam_search_for_ttrl(
        mdl, tok,
        dataset_file=args.input_file, output_file=args.output_file,
        batch_size=args.batch_size, num_beams=args.num_beams, num_return_sequences=args.num_return_sequences,
        diversity_penalty=args.diversity_penalty, num_beam_groups=args.num_beam_groups,
        max_input_length=args.max_input_length, max_output_length=args.max_output_length,
        temperature=args.temperature, samples_per_task=args.samples_per_task,
        selection_strategy=args.selection_strategy, diff_method=args.diff_method,
        exclude_when_first_correct=args.exclude_when_first_correct,
        prefer_unparsable_as_negative=args.prefer_unparsable_as_negative,
    )
