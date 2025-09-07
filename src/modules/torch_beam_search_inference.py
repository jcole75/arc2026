#!/usr/bin/env python3
"""torch_beam_search_inference.py

PyTorch implementation of the beam-search based candidate generation and filtering
pipeline used for TTRL (Test-Time Reinforcement Learning) when running on GPU/CPU
(`USE_TPU == False`). Mirrors the Flax implementation in `flax_beam_search_inference.py`
but uses standard HF `AutoModelForSeq2SeqLM` generation.

Outputs a DPO training dataset (CSV) with columns:
  prompt, correct_answer, incorrect_answer, original_task_id
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset as TorchDataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

logger = logging.getLogger(__name__)


def calculate_rowwise_char_difference_from_strings(str1: str, str2: str) -> float:
    """Row-wise char difference ratio (0 identical, 1 completely different)."""
    if not str1 or not str2:
        return 1.0
    rows1 = str1.strip().split()
    rows2 = str2.strip().split()
    if len(rows1) != len(rows2):
        return 1.0
    total = 0
    diff = 0
    for a, b in zip(rows1, rows2):
        m = max(len(a), len(b))
        total += m
        for i in range(m):
            ca = a[i] if i < len(a) else ''
            cb = b[i] if i < len(b) else ''
            if ca != cb:
                diff += 1
    return diff / total if total else 1.0


def sample_tasks_for_per_task_strategy(df: pd.DataFrame, samples_per_task) -> pd.DataFrame:
    """
    Sample a specified number of rows per task. If samples_per_task is a list, sample for each value and concatenate.
    """
    if 'task_id' not in df.columns:
        logger.warning("No 'task_id' column present; using head() heuristic for sampling")
        if isinstance(samples_per_task, list):
            # If list, just take max for fallback
            return df.head(max(samples_per_task) * 10)
        return df.head(samples_per_task * 10)
    sampled = []
    for task_id, task_df in df.groupby('task_id'):
        if isinstance(samples_per_task, list):
            for n in samples_per_task:
                sampled.append(task_df.head(n))
        else:
            sampled.append(task_df.head(samples_per_task))
    out = pd.concat(sampled, ignore_index=True)
    logger.info("Per-task sampling: %d tasks x %s samples = %d rows", out['task_id'].nunique(), samples_per_task, len(out))
    return out


@dataclass
class _Item:
    prompt: str
    correct_answer: str
    task_id: Optional[str]


class _PromptDataset(TorchDataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return _Item(
            prompt=str(row['prompt']),
            correct_answer=str(row['correct_answer']),
            task_id=row.get('task_id') if 'task_id' in self.df.columns else None,
        )


def _collate(batch, tokenizer, max_input_length: int):
    prompts = [b.prompt for b in batch]
    tokenized = tokenizer(
        prompts,
        max_length=max_input_length,
        truncation=True,
        padding=True,
        return_tensors='pt'
    )
    meta = {
        'correct_answers': [b.correct_answer for b in batch],
        'task_ids': [b.task_id for b in batch],
        'prompts': prompts,
    }
    return tokenized, meta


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
    """Generate beam search candidates (PyTorch)."""
    df = pd.read_csv(dataset_file)
    logger.info("Loaded dataset with %d rows for torch beam search", len(df))
    if samples_per_task is not None:
        df = sample_tasks_for_per_task_strategy(df, samples_per_task)

    dataset = _PromptDataset(df)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=lambda b: _collate(b, tokenizer, max_input_length))

    all_predictions = []
    from tqdm import tqdm
    for tokenized, meta in tqdm(loader, desc="Torch Beam Search"):
        input_ids = tokenized['input_ids'].to(device)
        attention_mask = tokenized['attention_mask'].to(device)
        gen_kwargs = dict(
            max_length=max_output_length,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
            num_beam_groups=num_beam_groups,
            diversity_penalty=diversity_penalty,
            early_stopping=True,
            do_sample=False,
        )
        # Temperature only matters for sampling (num_beams==1 + do_sample). Keep parity with Flax path.
        if num_beams == 1 and temperature and temperature > 0:
            gen_kwargs['temperature'] = temperature
            gen_kwargs['do_sample'] = True

        with torch.no_grad():
            sequences = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
        # Group sequences per input
        decoded = tokenizer.batch_decode(sequences, skip_special_tokens=True)
        for i in range(0, len(decoded), num_return_sequences):
            all_predictions.append(decoded[i:i+num_return_sequences])

    pred_cols = [f"candidate_{i+1}" for i in range(num_return_sequences)]
    pred_df = pd.DataFrame(all_predictions, columns=pred_cols)
    final_df = pd.concat([df.iloc[:len(pred_df)].reset_index(drop=True), pred_df], axis=1)
    logger.info("Generated %d rows with %d candidates each", len(final_df), num_return_sequences)
    return final_df


def filter_incorrect_candidates(
    df_with_candidates: pd.DataFrame,
    correct_answer_col: str = "correct_answer",
    candidate_cols: Optional[List[str]] = None,
    samples_per_task: Optional[int] = None,
    selection_strategy: str = "max_diff",
    diff_method: str = "rowwise_char",
    exclude_when_first_correct: bool = True,
) -> pd.DataFrame:
    if candidate_cols is None:
        candidate_cols = [c for c in df_with_candidates.columns if c.startswith('candidate_')]
    pairs = []
    excluded_first = 0
    for idx, row in df_with_candidates.iterrows():
        correct = str(row[correct_answer_col]).strip()
        prompt = str(row['prompt'])
        if not correct or correct.lower() == 'nan':
            continue
        if exclude_when_first_correct and candidate_cols:
            first = str(row[candidate_cols[0]]).strip()
            if first == correct:
                excluded_first += 1
                continue
        candidates = [str(row[c]).strip() for c in candidate_cols if str(row[c]).strip() and str(row[c]).strip() != correct]
        if not candidates:
            continue
        if samples_per_task is not None and samples_per_task > 0:
            diffs = []
            for cand in candidates:
                if diff_method == 'rowwise_char':
                    d = calculate_rowwise_char_difference_from_strings(correct, cand)
                else:
                    d = 1.0 if cand != correct else 0.0
                diffs.append((d, cand))
            if selection_strategy == 'max_diff':
                diffs.sort(key=lambda x: x[0], reverse=True)
                selected = [c for _, c in diffs[:samples_per_task]]
            elif selection_strategy == 'min_diff':
                diffs.sort(key=lambda x: x[0])
                selected = [c for _, c in diffs[:samples_per_task]]
            elif selection_strategy == 'min_max_diff':
                diffs.sort(key=lambda x: x[0])
                half = samples_per_task // 2
                selected = [c for _, c in diffs[:half]]
                if samples_per_task > half:
                    selected.extend([c for _, c in diffs[-(samples_per_task - half):]])
            else:
                selected = candidates[:samples_per_task]
        else:
            selected = candidates
        for cand in selected:
            pairs.append({
                'prompt': prompt,
                'correct_answer': correct,
                'incorrect_answer': cand,
                'original_task_id': row.get('task_id', idx)
            })
    dpo_df = pd.DataFrame(pairs)
    if exclude_when_first_correct and excluded_first:
        logger.info("Excluded %d rows where first candidate already correct", excluded_first)
    logger.info("Created %d DPO pairs", len(dpo_df))
    if len(dpo_df):
        dpo_df = dpo_df[dpo_df.correct_answer != dpo_df.incorrect_answer]
        dpo_df = dpo_df.drop_duplicates(subset=['prompt','correct_answer','incorrect_answer'])
    return dpo_df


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
    selection_strategy: str = 'max_diff',
    diff_method: str = 'rowwise_char',
    exclude_when_first_correct: bool = True,
) -> str:
    logger.info("[Torch] Starting beam search candidate generation for TTRL")
    candidates_df = generate_beam_search_candidates(
        model=model,
        tokenizer=tokenizer,
        dataset_file=dataset_file,
        batch_size=batch_size,
        num_beams=num_beams,
        num_return_sequences=num_return_sequences,
        temperature=temperature,
        max_input_length=max_input_length,
        max_output_length=max_output_length,
        diversity_penalty=diversity_penalty,
        num_beam_groups=num_beam_groups,
        samples_per_task=samples_per_task,
    )
    dpo_df = filter_incorrect_candidates(
        candidates_df,
        samples_per_task=samples_per_task,
        selection_strategy=selection_strategy,
        diff_method=diff_method,
        exclude_when_first_correct=exclude_when_first_correct,
    )
    dpo_df.to_csv(output_file, index=False)
    logger.info("[Torch] Saved %d DPO training pairs to %s", len(dpo_df), output_file)

    # Optional work-dir HTML report (disabled by default to reduce clutter).
    # Set TTRL_GENERATE_LOCAL_HTML=1 to re-enable.
    try:
        import os as _os
        if _os.getenv('TTRL_GENERATE_LOCAL_HTML', '').lower() in ('1', 'true', 'yes'):
            from generate_ttrl_inspection import create_ttrl_inspection_report
            html_output = output_file.replace('.csv', '_inspection.html')
            model_name = os.path.basename(output_file).replace('ttrl_dpo_', '').replace('.csv', '')
            create_ttrl_inspection_report(dpo_df, html_output, model_name)
            logger.info("[Torch] Inspection report: %s", html_output)
    except Exception as e:
        logger.warning("[Torch] Failed to generate inspection report: %s", e)
    return output_file


if __name__ == "__main__":  # Simple manual CLI (optional)
    import argparse
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--input_file', required=True)
    ap.add_argument('--output_file', required=True)
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--num_beams', type=int, default=8)
    ap.add_argument('--num_return_sequences', type=int, default=6)
    ap.add_argument('--diversity_penalty', type=float, default=1.0)
    ap.add_argument('--num_beam_groups', type=int, default=2)
    ap.add_argument('--temperature', type=float, default=1.2)
    ap.add_argument('--max_input_length', type=int, default=3000)
    ap.add_argument('--max_output_length', type=int, default=600)
    ap.add_argument('--samples_per_task', type=int)
    ap.add_argument('--selection_strategy', default='max_diff', choices=['max_diff','min_diff','min_max_diff'])
    ap.add_argument('--diff_method', default='rowwise_char', choices=['rowwise_char','wordwise'])
    ap.add_argument('--exclude_when_first_correct', action='store_true')
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path)
    run_beam_search_for_ttrl(
        model, tokenizer,
        dataset_file=args.input_file,
        output_file=args.output_file,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        num_return_sequences=args.num_return_sequences,
        diversity_penalty=args.diversity_penalty,
        num_beam_groups=args.num_beam_groups,
        temperature=args.temperature,
        max_input_length=args.max_input_length,
        max_output_length=args.max_output_length,
        samples_per_task=args.samples_per_task,
        selection_strategy=args.selection_strategy,
        diff_method=args.diff_method,
        exclude_when_first_correct=args.exclude_when_first_correct,
    )
