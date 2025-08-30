#!/usr/bin/env python3
"""torch_dpo_trainer.py

Lightweight PyTorch implementation of Direct Preference Optimization (DPO) for
seq2seq models, used in TTRL when running on GPU/CPU (non-TPU). Mirrors the
configuration JSON consumed by `flax_dpo_trainer.py` for drop‐in executor usage.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoConfig, get_linear_schedule_with_warmup
from tqdm import tqdm

logger = logging.getLogger(__name__)


@dataclass
class DPOTrainingArgs:
    output_dir: str
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-6
    weight_decay: float = 0.0
    num_train_epochs: float = 1.0
    warmup_steps: int = 0
    logging_steps: int = 50
    beta: float = 0.1
    reference_free: bool = False


@dataclass
class DPOModelArgs:
    model_name_or_path: str
    dtype: str = 'float32'


@dataclass
class DPODataArgs:
    train_file: str
    max_source_length: int = 1024
    max_target_length: int = 128


class DpoPairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer, data_args: DPODataArgs):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.da = data_args

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        batch = self.tok(
            row['prompt'],
            max_length=self.da.max_source_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        correct = self.tok(
            row['correct_answer'],
            max_length=self.da.max_target_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        incorrect = self.tok(
            row['incorrect_answer'],
            max_length=self.da.max_target_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        return {
            'input_ids': batch['input_ids'].squeeze(0),
            'attention_mask': batch['attention_mask'].squeeze(0),
            'correct_labels': correct['input_ids'].squeeze(0),
            'incorrect_labels': incorrect['input_ids'].squeeze(0),
        }


def collate(batch, pad_token_id: int):
    keys = batch[0].keys()
    out = {}
    for k in keys:
        out[k] = torch.stack([b[k] for b in batch])
    # decoder inputs (shift right)
    def shift_right(labels):
        decoder_input = labels.clone()
        decoder_input[:, 1:] = labels[:, :-1]
        decoder_input[:, 0] = pad_token_id
        return decoder_input
    out['correct_decoder_input_ids'] = shift_right(out['correct_labels'])
    out['incorrect_decoder_input_ids'] = shift_right(out['incorrect_labels'])
    return out


def sequence_log_probs(model, input_ids, attention_mask, decoder_input_ids, labels):
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        decoder_input_ids=decoder_input_ids,
    )
    logits = outputs.logits  # [B, T, V]
    log_probs = nn.functional.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    mask = (labels != -100) & (labels != model.config.pad_token_id)
    token_lp = token_lp * mask
    seq_lp = token_lp.sum(-1) / mask.sum(-1).clamp_min(1)
    return seq_lp


def dpo_loss(correct_lp, incorrect_lp, beta: float, reference_free: bool):
    if reference_free:
        diff = correct_lp - incorrect_lp
    else:
        diff = beta * (correct_lp - incorrect_lp)
    return -torch.log(torch.sigmoid(diff)).mean()


def train(model_args: DPOModelArgs, data_args: DPODataArgs, train_args: DPOTrainingArgs):
    logging.basicConfig(level=logging.INFO)
    df = pd.read_csv(data_args.train_file)
    required = {'prompt','correct_answer','incorrect_answer'}
    if not required.issubset(df.columns):
        raise ValueError(f"DPO dataset missing columns: {required - set(df.columns)}")
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_args.model_name_or_path)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    ds = DpoPairDataset(df, tokenizer, data_args)
    if len(ds) == 0:
        logger.warning("Empty DPO dataset; skipping training and copying model")
        os.makedirs(train_args.output_dir, exist_ok=True)
        model.save_pretrained(train_args.output_dir)
        tokenizer.save_pretrained(train_args.output_dir)
        return
    loader = DataLoader(
        ds,
        batch_size=train_args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id)
    )
    total_steps = math.ceil(len(loader) * train_args.num_train_epochs / train_args.gradient_accumulation_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_args.learning_rate, weight_decay=train_args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, train_args.warmup_steps, total_steps)
    global_step = 0
    model.train()
    for epoch in range(int(train_args.num_train_epochs)):
        pbar = tqdm(loader, desc=f"DPO Epoch {epoch+1}")
        optimizer.zero_grad()
        for step, batch in enumerate(pbar):
            batch = {k: v.to(device) for k, v in batch.items()}
            correct_lp = sequence_log_probs(
                model,
                batch['input_ids'], batch['attention_mask'], batch['correct_decoder_input_ids'], batch['correct_labels']
            )
            incorrect_lp = sequence_log_probs(
                model,
                batch['input_ids'], batch['attention_mask'], batch['incorrect_decoder_input_ids'], batch['incorrect_labels']
            )
            loss = dpo_loss(correct_lp, incorrect_lp, beta=train_args.beta, reference_free=train_args.reference_free)
            (loss / train_args.gradient_accumulation_steps).backward()
            if (step + 1) % train_args.gradient_accumulation_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
            if global_step % train_args.logging_steps == 0:
                pbar.set_postfix(dpo_loss=f"{loss.item():.4f}")
                logger.info(f"Step {global_step} DPO Loss {loss.item():.4f}")
    os.makedirs(train_args.output_dir, exist_ok=True)
    model.save_pretrained(train_args.output_dir)
    tokenizer.save_pretrained(train_args.output_dir)
    logger.info("✅ PyTorch DPO training complete; model saved to %s", train_args.output_dir)


def main():
    config_file = sys.argv[1]
    with open(config_file, 'r') as f:
        cfg = json.load(f)
    model_args = DPOModelArgs(**cfg.get('model_args', {}))
    data_args = DPODataArgs(**cfg.get('data_args', {}))
    train_args = DPOTrainingArgs(**cfg.get('training_args', {}))
    train(model_args, data_args, train_args)


if __name__ == '__main__':
    main()