#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main training script (refactored + refine-loop improvements + prompt masking + multi-dataset eval + host-0 aggregator)

Key additions in this version:
- Multi-dataset eval (zero-shot, Refine-A masked-draft, Refine-B grid-state) with sharded execution across hosts.
- Eval-only mode (skip training and just evaluate checkpoints).
- Host-0 aggregator that waits for all hosts' summaries, merges them, and writes an aggregated JSON + CSV
  (and optionally concatenates predictions into a single CSV).
- Prompt masking is independent from draft masking.
- Mode-B ("grid-state repair") refinement option with separate markers.

This script assumes a shared filesystem across TPU workers when using --worker=all for aggregating results.
"""
import csv, gzip, json, logging, math, os, random, time, gc, glob, hashlib, re, copy, itertools
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

# Better matmul precision for bf16 stability
from jax import config as jax_config
jax_config.update("jax_default_matmul_precision", "highest")

import hydra, jax
import jax.numpy as jnp
import numpy as np
import optax, pandas as pd, transformers
from flax import jax_utils, traverse_util
from flax.jax_utils import unreplicate
from flax.training import train_state
from flax.training.common_utils import onehot, shard, shard_prng_key
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer, FlaxAutoModelForSeq2SeqLM
from hydra.utils import to_absolute_path as abspath
from transformers.models.t5.modeling_flax_t5 import shift_tokens_right

# JAX 0.6+: use tree_util
from jax import tree_util as jtu

from src.augmentations import AugmentationManager
from src.vis_utils import _MATPLOTLIB_AVAILABLE, get_arc_arrays, plot_riddle_two_rows

# --------------------------------------------------------------------------------------
# Phase/timing + memory logging
# --------------------------------------------------------------------------------------
try:
    import psutil  # optional
except Exception:
    psutil = None

_T0 = time.time()
_TLAST = _T0

def _rss_gb() -> float:
    try:
        if psutil:
            return psutil.Process().memory_info().rss / (1024 ** 3)
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return (rss if rss > 1e9 else rss * 1024) / (1024 ** 3)
    except Exception:
        return float("nan")

def log_phase(msg: str):
    global _TLAST
    now = time.time()
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg} | +{now - _TLAST:.2f}s since last, +{now - _T0:.2f}s total | RSS≈{_rss_gb():.2f} GB")
    _TLAST = now

# --------------------------------------------------------------------------------------
# Refiner markers (plain text; NO special tokens / NO vocab surgery)
# --------------------------------------------------------------------------------------
SEP = " ||| "
REFINE_PREFIX = "refine:"
DRAFT_START = "<<<DRAFT>>>"
DRAFT_END = "<<<END_DRAFT>>>"
MASK_TOKEN = "<mask>"
FINAL_PREFIX = "final:"

# Mode-B (grid-state repair) markers
REFINE_GRID_PREFIX = "refine-grid:"
STATE_START = "<<STATE>>"
STATE_END = "<<END_STATE>>"

# --------------------------------------------------------------------------------------
# Dataclass used internally to flatten the nested Hydra config into one object
# --------------------------------------------------------------------------------------
@dataclass
class FlatConfig:
    # data
    train_file_prefix: str
    max_prompt_tokens: int
    max_answer_tokens: int
    samples_per_epoch: Optional[int]
    is_tokenized: bool
    extra_datasets: List[Dict]

    # model / tokenizer
    model_name_or_path: str
    use_fast_tokenizer: bool
    bfloat16: bool
    gradient_checkpointing: bool
    tokenizer_dropout_enabled: bool
    tokenizer_dropout_rate: float
    use_auth_token: bool
    cache_dir: Optional[str]

    # training
    output_dir: str
    learning_rate: float
    weight_decay: float
    label_smoothing_factor: float
    train_batch_size_per_device: int
    train_epochs: int
    corpus_repeats: int
    warmup_steps: int
    logging_steps: int
    save_steps: int
    reset_lr_each_epoch: bool
    shuffle_training_data: bool
    random_dataset_order: bool
    current_epoch: int
    seed: int

    # ARC / non-ARC mix
    non_arc_data_percentage: float

    # augmentations (general)
    apply_span_masking: bool
    span_masking_apply_percentage: float
    span_masking_augmentation_count: int
    span_masking_min_percent: float
    span_masking_max_percent: float
    span_masking_include_answer_percent: float
    span_masking_preprompt_length: int
    sequential_parts_split: int
    prompt_reversal_percentage: float
    answer_reversal_percentage: float
    both_reversal_percentage: float
    apply_answer_reversal: bool
    answer_reversal_percent: float
    span_corruption_probability: float
    span_corruption_mean_length: int
    span_corruption_augmentation_probability: float

    # ARC-specific augmentations
    use_arc_augmentations: bool
    arc_aug_apply_percentage: float
    arc_augs_per_item: int
    geometric_color: Dict[str, Any]
    order: Dict[str, Any]
    mixup: Dict[str, Any]
    input_output_swap: Dict[str, Any]
    combine: Dict[str, Any]
    mixup_combine: Dict[str, Any]

    # ARC augmentation logging
    arc_aug_log_count: int
    arc_aug_log_dir: str
    arc_aug_log_html: bool

    # NEW: budget-aware augmentation controls
    target_aug_fraction: Optional[float]
    budget_slack_fraction: float

    # ------ refine (Draft-then-Refine), existing ------
    refine_enabled: bool
    refine_train_prob: float
    refine_iterative_steps: int
    refine_mask_frac_start: float
    refine_mask_frac_end: float
    refine_arc_only: bool
    refine_no_mask_percent: float
    refine_add_confidence_masks: bool

    # ------ refine (new knobs) ------
    refine_mask_mode: str
    refine_paired_enable: bool
    refine_paired_fraction: float
    refine_paired_decay: str
    infer_min_steps: int
    infer_max_steps: int
    stop_if_stable_for: int

    # Mode-B (grid-state) controls
    mode_b_enable: bool
    mode_b_fraction: float
    mode_b_init: str
    mode_b_random_corrupt_min: float
    mode_b_random_corrupt_max: float
    mode_b_zero_start_prob: float

    # Prompt masking (independent from draft)
    prompt_mask_enable: bool
    prompt_mask_mode: str
    prompt_mask_frac_start: float
    prompt_mask_frac_end: float
    prompt_mask_guard_digits: bool
    prompt_mask_marker_guard: str

    # -------- EVAL --------
    eval_enabled: bool
    eval_only: bool
    eval_datasets: List[Dict[str, str]]  # [{name, path}]
    eval_batch_size_per_device: int
    eval_limit_per_dataset: Optional[int]
    eval_every_n_epochs: int
    eval_start_epoch: int
    eval_output_dir: str
    eval_write_predictions: bool
    eval_shard_across_hosts: bool

    # generation
    eval_max_new_tokens: int
    eval_num_beams: int
    eval_do_sample: bool
    eval_temperature: float
    eval_top_p: float
    eval_top_k: int
    eval_repetition_penalty: float

    # refine controls reused for eval
    eval_refine_min_steps: int
    eval_refine_max_steps: int
    eval_refine_stable_for: int

    # Mode-B init strategy at eval time
    eval_mode_b_init: str

# --------------------------------------------------------------------------------------
# ARC helpers
# --------------------------------------------------------------------------------------
MAX_GRID_SIZE = 100
MAX_SYMBOLS = 10

def shape(grid: List[List[int]]) -> Tuple[int, int]:
    return (len(grid), len(grid[0]) if grid else 0)

def is_grid(grid: Any) -> bool:
    try:
        if not isinstance(grid, list) or not grid: return False
        if not (0 < len(grid) <= MAX_GRID_SIZE): return False
        if not all(isinstance(row, list) and row for row in grid): return False
        first_row_len = len(grid[0])
        if not (0 < first_row_len <= MAX_GRID_SIZE): return False
        if not all(len(row) == first_row_len for row in grid): return False
        if not all(all(isinstance(x, int) and 0 <= x < MAX_SYMBOLS for x in row) for row in grid): return False
        return True
    except Exception:
        return False

def grid_to_string(grid):
    return ' '.join(''.join(str(e) for e in r) for r in grid)

def output_prefix(grid):
    outputnums, seen = [], set()
    for r in grid:
        for sym in r:
            if sym not in seen:
                seen.add(sym); outputnums.append(sym)
    outputnums = ''.join(str(sym) for sym in outputnums)
    h, w = shape(grid)
    totsiz = w * h + h - 1
    return f'{totsiz} {h} {w} {outputnums} '

def makeprompt(task):
    prompt = 'solve: train'
    for idx, ex in enumerate(task['train']):
        prompt += f' input{idx+1} ' + grid_to_string(ex['input']) + f' output{idx+1} ' + output_prefix(ex['output']) + grid_to_string(ex['output']) + '.'
    prompt += ' test tinput1 ' + grid_to_string(task['test'][0]['input']) + ' toutput1 '
    return prompt

def output_to_string(x): return ' '.join(x.strip().split('.')[0].split(' ')[4:])

def output_to_grid(x):
    try:
        grid_str = output_to_string(x)
        y = [[int(e) for e in r] for r in grid_str.split(' ')]
        assert is_grid(y)
        return y
    except Exception:
        return [[0]]

def _plain_grid_to_grid(grid_str: str) -> Optional[List[List[int]]]:
    if not grid_str or not isinstance(grid_str, str): return None
    try:
        rows = [[int(ch) for ch in row] for row in grid_str.strip().split(' ') if row]
        return rows if is_grid(rows) else None
    except Exception:
        return None

def package_augmented_task_for_dataset(task: dict, *, answer_with_prefix: bool = False) -> Optional[dict]:
    if not task or 'test' not in task or not task['test'] or 'output' not in task['test'][0]: return None
    if not (is_grid(task['test'][0]['input']) and is_grid(task['test'][0]['output'])): return None
    prompt = makeprompt(task)
    ans = (output_prefix(task['test'][0]['output']) + grid_to_string(task['test'][0]['output'])) if answer_with_prefix else grid_to_string(task['test'][0]['output'])
    return {"prompt": prompt, "correct_answer": ans}

def prompt_to_arc_task(prompt: str, correct_answer: str) -> Optional[Dict]:
    try:
        if not isinstance(prompt, str) or not prompt.startswith("solve:"): return None
        p = re.sub(r'([.,])', r' \1 ', prompt)
        p = re.sub(r'\s+', ' ', p).strip()
        m = re.search(r'\btest\b', p)
        if not m: return None
        train_part = p[:m.start()].replace('solve: train', '').strip()
        test_part = p[m.end():].strip()

        train = []; k = 1
        while True:
            m_in = re.search(rf'\binput{k}\b (.*?) \boutput{k}\b', train_part)
            if not m_in: break
            tail = train_part[m_in.end():]
            m_end = re.search(rf'\binput{k+1}\b|\s\.\s| \.\s*$', tail)
            outseg = tail[:m_end.start()] if m_end else tail
            gi = _plain_grid_to_grid(m_in.group(1))
            go = output_to_grid(outseg)
            if not (gi and go): break
            train.append({"input": gi, "output": go})
            k += 1
        if not train: return None

        tm = re.search(r'\btinput1\b (.*?) \btoutput1\b', test_part) or re.search(r'\btinput1\b (.*?) \btoutput1\b[.,]?', test_part)
        if not tm: return None
        test_input = _plain_grid_to_grid(tm.group(1))
        if test_input is None: return None

        test_output = _plain_grid_to_grid(correct_answer) or output_to_grid(correct_answer)
        if test_output is None or not is_grid(test_output): return None

        return {"train": train, "test": [{"input": test_input, "output": test_output}]}
    except Exception:
        return None

# --------------------------------------------------------------------------------------
# Utils
# --------------------------------------------------------------------------------------

def set_seed(seed: int):
    new_seed = int(time.time()) + jax.process_index()
    random.seed(new_seed); np.random.seed(new_seed)
    return new_seed

def _compute_run_seed() -> int:
    env = os.environ.get("DATA_ORDER_SEED")
    if env is not None:
        try: return int(env)
        except ValueError: pass
    t = time.time_ns(); pid = jax.process_index()
    h = hashlib.sha256(f"{t}-{pid}".encode()).digest()
    return int.from_bytes(h[:8], "little", signed=False)

def _coprime_stride(n: int, base: int) -> int:
    if n <= 1: return 1
    s = max(1, base % n)
    if s == 0: s = 1
    while math.gcd(s, n) != 1:
        s += 1
        if s >= n: s = 1
    return s

def normalize_string(s: str) -> str:
    if not isinstance(s, str): s = str(s)
    try:
        s = s.replace("\\N", "\\\\N").replace("\\U", "\\\\U")
        rep = {"\n":"\\n","\r":"\\r","\t":"\\t","\v":"\\v","\f":"\\f","\b":"\\b","\a":"\\a","\\\\n":"\\n","\\\\r":"\\r","\\\\t":"\\t","\0":"","\x00":""}
        for k, v in rep.items(): s = s.replace(k, v)
        s = "".join(ch for ch in s if ord(ch) >= 32 or ch in "\n\r\t")
        return "\n".join(" ".join(line.split()) for line in s.splitlines())
    except Exception:
        return s

def read_csv_robust(path: str, chunksize: Optional[int] = None) -> pd.DataFrame:
    comp = "gzip" if path.endswith(".gz") else None
    try:
        if chunksize:
            chunks = pd.read_csv(path, compression=comp, chunksize=chunksize, encoding="utf-8")
            return pd.concat([c for c in chunks], ignore_index=True)
        return pd.read_csv(path, compression=comp, encoding="utf-8")
    except Exception as e:
        logging.error(f"Failed to read {path}: {e}")
        try:
            opener = gzip.open if comp == "gzip" else open
            with opener(path, "rt", encoding="utf-8") as f:
                print("Sample lines:\n", "".join([next(f) for _ in range(5)]))
        except Exception:
            pass
        raise

def filter_max_tokens(df: pd.DataFrame, tokenizer, max_src: int, max_tgt: int, skip_tokenization: bool) -> pd.DataFrame:
    if skip_tokenization or df.empty: return df
    try:
        enc = tokenizer(df["prompt"].tolist(), padding=False, truncation=False, return_length=True, add_special_tokens=True)
        dec = tokenizer(text_target=df["correct_answer"].tolist(), padding=False, truncation=False, return_length=True, add_special_tokens=True)
        src_ok = np.asarray(enc["length"]) <= int(max_src)
        tgt_ok = np.asarray(dec["length"]) <= int(max_tgt)
        keep = np.nonzero(src_ok & tgt_ok)[0]
        return df.iloc[keep].reset_index(drop=True)
    except Exception:
        return df

# --------------------------------------------------------------------------------------
# mask_span (multi-variant, no 'solve:' exclusion)
# --------------------------------------------------------------------------------------

def mask_span(
    row: Dict,
    include_answer_p: float,
    min_p: float, max_p: float,
    preprompt_len: int,
    sequential_parts_split: int,
    num_variants: int = 1,
) -> Optional[List[Dict[str, str]]]:
    prompt = row["prompt"]
    if any(t in prompt for t in ("<answer>", "select best:", "candidate answers", "reversed:", "<<<DRAFT>>>", "|||", "final:")):
        return None

    def build_once(include_answer_flag: Optional[bool] = None):
        include_answer = (random.random() < include_answer_p) if include_answer_flag is None else include_answer_flag
        text = f"{row['prompt']} {row['correct_answer']}" if include_answer else row["prompt"]
        words = text[preprompt_len:].split()
        maskable = words if include_answer else words[:-1]
        if not maskable: return None

        def make_example(start: int, end: int) -> Optional[Dict[str, str]]:
            masked = " ".join(maskable[start:end]).strip()
            if not masked: return None
            new_words = words.copy(); new_words[start:end] = ["<answer>"]
            new_text = f"{text[:preprompt_len]} {' '.join(new_words)}"
            return {"prompt": f"{new_text} What is <answer>?", "correct_answer": masked}

        if sequential_parts_split <= 1:
            n = len(maskable)
            min_span = max(1, int(n * min_p)); max_span = max(min_span, int(n * max_p))
            if max_span <= 0: return None
            L = random.randint(min_span, max_span)
            start = random.randint(0, max(0, n - L))
            return make_example(start, start + L)
        else:
            part_len = max(1, len(maskable) // sequential_parts_split)
            out = []
            for i in range(sequential_parts_split):
                start = i * part_len
                end = len(maskable) if i == sequential_parts_split - 1 else min((i + 1) * part_len, len(maskable))
                ex = make_example(start, end)
                if ex: out.append(ex)
            return out or None

    results, seen, attempts = [], set(), 0
    max_attempts = max(20, num_variants * 10)
    while len(results) < num_variants and attempts < max_attempts:
        attempts += 1
        ex = build_once()
        if not ex: continue
        if isinstance(ex, list):
            random.shuffle(ex)
            for e in ex:
                key = (e["prompt"], e["correct_answer"])
                if key not in seen:
                    seen.add(key); results.append(e)
                if len(results) >= num_variants: break
        else:
            key = (ex["prompt"], ex["correct_answer"])
            if key not in seen:
                seen.add(key); results.append(ex)
    return results or None

def valid_t5_target(s: str) -> bool:
    ids = [int(x) for x in re.findall(r"<extra_id_(\d+)>", (s or ""))]
    return bool(ids) and ids == list(range(ids[-1] + 1))

def span_corrupt_text(text: str, tokenizer, mean_len: int, prob: float) -> Tuple[str, str]:
    tokens = tokenizer.tokenize(text)
    if not tokens: return text, text
    n = len(tokens); target = int(n * prob)
    if target == 0: return text, text

    mask = np.zeros(n, dtype=bool); spans = []; attempts = 0
    while mask.sum() < target and attempts < n * 4:
        attempts += 1
        span_len = max(1, min(np.random.poisson(mean_len), max(1, n // 2)))
        conv = np.convolve((~mask).astype(int), np.ones(span_len, dtype=int), mode="valid")
        starts = np.where(conv == span_len)[0]
        if starts.size == 0: break
        s = int(np.random.choice(starts)); e = s + span_len
        mask[s:e] = True; spans.append((s, e))
    if not spans: return text, text

    spans.sort()
    corrupted, target_tokens, last = [], [], 0
    for i, (s, e) in enumerate(spans):
        corrupted.extend(tokens[last:s]); corrupted.append(f"<extra_id_{i}>")
        target_tokens.append(f"<extra_id_{i}>"); target_tokens.extend(tokens[s:e]); last = e
    corrupted.extend(tokens[last:]); target_tokens.append(f"<extra_id_{len(spans)}>")  # final sentinel
    return tokenizer.convert_tokens_to_string(corrupted), tokenizer.convert_tokens_to_string(target_tokens)

def arc_filter_mask(df: pd.DataFrame) -> pd.Series:
    return df["prompt"].str.startswith("solve: ").map(lambda b: bool(b)) | ~df["prompt"].str.startswith("solve: ")

def sample_non_arc(df: pd.DataFrame, non_arc_pct: float) -> pd.DataFrame:
    arc = df[df["prompt"].str.startswith("solve: ")]
    non_arc = df[~df["prompt"].str.startswith("solve: ")]
    if len(arc) == 0: return non_arc
    if len(non_arc) == 0 or non_arc_pct <= 0: return arc
    if non_arc_pct >= 1.0: return pd.concat([arc, non_arc], ignore_index=True)
    ideal = math.ceil((len(arc) * non_arc_pct) / (1.0 - non_arc_pct))
    take = min(ideal, len(non_arc))
    non_arc = non_arc.sample(n=take, random_state=42) if take > 0 else non_arc.iloc[0:0]
    return pd.concat([arc, non_arc], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

# --- Build TWO tokenizers: input (maybe dropout) and output (no dropout) ---

def build_tokenizers(
    model_name_or_path: str,
    cache_dir: Optional[str],
    fast: bool,
    use_auth_token: bool,
    enable_dropout: bool,
    dropout_rate: float,
):
    """
    Returns (tokenizer_inp, tokenizer_out).
      - tokenizer_inp: may have BPE dropout enabled (inputs only)
      - tokenizer_out: no dropout (targets/labels + everything else)
    """
    tok_out = AutoTokenizer.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
        use_fast=fast,
        use_auth_token=use_auth_token or None,
    )

    if enable_dropout and dropout_rate > 0.0:
        tok_inp = AutoTokenizer.from_pretrained(
            model_name_or_path,
            cache_dir=cache_dir,
            use_fast=fast,
            use_auth_token=use_auth_token or None,
            enable_sampling=True,  # BPE dropout
            alpha=dropout_rate,
        )
        logging.info(f"Tokenizer BPE dropout ENABLED on inputs only (alpha={dropout_rate}).")
    else:
        tok_inp = tok_out
        logging.info("Tokenizer BPE dropout DISABLED.")

    return tok_inp, tok_out

# --- Streaming, on-the-fly tokenizing loader ---

def streaming_loader(
    df: pd.DataFrame,
    tokenizer_inp,
    tokenizer_out,
    config: FlatConfig,
    decoder_start_id: int,
    pad_id: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
):
    idx = np.arange(len(df))
    if shuffle and len(idx) > 1: np.random.default_rng(seed & 0xFFFFFFFF).shuffle(idx)
    steps = len(idx) // batch_size
    if steps == 0: return
    idx = idx[: steps * batch_size].reshape(steps, batch_size)

    for ids in idx:
        if config.is_tokenized and {"input_ids","attention_mask","labels"}.issubset(df.columns):
            enc_input_ids = np.stack(df.iloc[ids]["input_ids"].to_list())
            enc_attn_mask = np.stack(df.iloc[ids]["attention_mask"].to_list())
            labels = np.stack(df.iloc[ids]["labels"].to_list())
            labels = np.where(labels == -100, pad_id, labels) if (labels == -100).any() else labels
            decoder_input_ids = shift_tokens_right(labels, pad_id, decoder_start_id)
            decoder_attention_mask = (labels != pad_id).astype(enc_attn_mask.dtype)
            batch_is_ref = df.iloc[ids]["is_refine"].to_numpy(dtype=np.int32) if "is_refine" in df.columns else np.zeros(labels.shape[0], dtype=np.int32)
            yield {"input_ids": enc_input_ids,"attention_mask": enc_attn_mask,"labels": labels,"decoder_input_ids": decoder_input_ids,"decoder_attention_mask": decoder_attention_mask,"is_refine": batch_is_ref}
        else:
            batch_prompts = df.iloc[ids]["prompt"].tolist()
            batch_answers = df.iloc[ids]["correct_answer"].tolist()
            batch_is_ref = df.iloc[ids]["is_refine"].to_numpy(dtype=np.int32) if "is_refine" in df.columns else np.zeros(len(ids), dtype=np.int32)
            # INPUTS: use tokenizer_inp (may have dropout)
            enc = tokenizer_inp(batch_prompts, max_length=config.max_prompt_tokens, padding="max_length", truncation=True, return_tensors="np")
            # TARGETS: use tokenizer_out (NO dropout)
            lab = tokenizer_out(text_target=batch_answers, max_length=config.max_answer_tokens, padding="max_length", truncation=True, return_tensors="np")
            labels = lab["input_ids"]
            decoder_input_ids = shift_tokens_right(labels, pad_id, decoder_start_id)
            yield {"input_ids": enc["input_ids"],"attention_mask": enc["attention_mask"],"labels": labels,"decoder_input_ids": decoder_input_ids,"decoder_attention_mask": lab["attention_mask"],"is_refine": batch_is_ref}

def weight_decay_mask(params):
    flat = traverse_util.flatten_dict(params)
    flat_mask = {p: (p[-1] not in ("bias", "scale")) for p in flat}
    return traverse_util.unflatten_dict(flat_mask)

def loss_fn(logits, labels, padding_mask, label_smoothing: float):
    logits = jnp.where(jnp.isfinite(logits.astype(jnp.float32)), logits.astype(jnp.float32), 0.0)
    logits = jnp.clip(logits, -60.0, 60.0)
    vocab = logits.shape[-1]
    conf = jnp.asarray(1.0 - label_smoothing, dtype=jnp.float32)
    lowc = (1.0 - conf) / jnp.maximum(1.0, jnp.asarray(vocab - 1, dtype=jnp.float32))
    soft = onehot(labels, vocab, on_value=conf, off_value=lowc).astype(jnp.float32)
    ce = jnp.where(jnp.isfinite(optax.softmax_cross_entropy(logits, soft)), optax.softmax_cross_entropy(logits, soft), 0.0)
    ce *= (padding_mask > 0).astype(jnp.float32)
    return ce.sum(), jnp.maximum(1.0, (padding_mask > 0).astype(jnp.float32).sum())

def eval_step(state, batch, label_smoothing):
    inputs = {k: batch[k] for k in ("input_ids","attention_mask","decoder_input_ids","decoder_attention_mask")}
    labels = batch["labels"]; padmask = batch["decoder_attention_mask"].astype(jnp.float32)
    logits = state.apply_fn(**inputs, params=state.params, train=False)[0]
    vocab = logits.shape[-1]; conf = 1.0 - label_smoothing; lowc = (1.0 - conf) / jnp.maximum(1, vocab - 1)
    normalizer = -(conf * jnp.log(conf + 1e-20) + (vocab - 1) * lowc * jnp.log(lowc + 1e-20))
    soft = onehot(labels, vocab, on_value=conf, off_value=lowc)
    per_tok = (optax.softmax_cross_entropy(logits, soft) - normalizer) * padmask
    per_ex_loss = per_tok.sum(-1); per_ex_tok = padmask.sum(-1)
    pred = jnp.argmax(logits, axis=-1)
    correct_per_ex = ((pred == labels) * padmask).sum(-1)
    is_refine = batch.get("is_refine", jnp.zeros_like(per_ex_tok)).astype(jnp.float32)
    if is_refine.ndim < per_ex_tok.ndim: is_refine = is_refine.reshape(per_ex_tok.shape)
    rf, bf = is_refine, 1.0 - is_refine
    s = lambda x: jax.lax.psum(x, "batch")
    g_loss_sum, g_tok_sum, g_cor_sum = s(per_ex_loss.sum()), s(per_ex_tok.sum()), s(correct_per_ex.sum())
    g_ref_loss, g_ref_tok, g_ref_cor = s((per_ex_loss*rf).sum()), s((per_ex_tok*rf).sum()), s((correct_per_ex*rf).sum())
    g_base_loss, g_base_tok, g_base_cor = s((per_ex_loss*bf).sum()), s((per_ex_tok*bf).sum()), s((correct_per_ex*bf).sum())
    g_ref_ex, g_all_ex = s(rf.sum()), s(jnp.asarray(per_ex_tok.shape[0], dtype=jnp.float32))
    return {
        "loss": (g_loss_sum / jnp.maximum(1.0, g_tok_sum)).astype(jnp.float32),
        "acc": (g_cor_sum / jnp.maximum(1.0, g_tok_sum)).astype(jnp.float32),
        "refine_loss": (g_ref_loss / jnp.maximum(1.0, g_ref_tok)).astype(jnp.float32),
        "base_loss": (g_base_loss / jnp.maximum(1.0, g_base_tok)).astype(jnp.float32),
        "refine_acc": (g_ref_cor / jnp.maximum(1.0, g_ref_tok)).astype(jnp.float32),
        "base_acc": (g_base_cor / jnp.maximum(1.0, g_base_tok)).astype(jnp.float32),
        "refine_frac": (g_ref_ex / jnp.maximum(1.0, g_all_ex)).astype(jnp.float32),
        "tokens": g_tok_sum.astype(jnp.float32),
    }

def train_step(state, batch, label_smoothing):
    drp, new_drp = jax.random.split(state.dropout_rng)
    inputs = {k: batch[k] for k in ("input_ids","attention_mask","decoder_input_ids","decoder_attention_mask")}
    labels = batch["labels"]; padmask = batch["decoder_attention_mask"].astype(jnp.float32)
    def loss_only(params):
        logits = state.apply_fn(**inputs, params=params, dropout_rng=drp, train=True)[0]
        loss_sum, _ = loss_fn(logits, labels, padmask, label_smoothing)
        return loss_sum
    loss_sum, grad = jax.value_and_grad(loss_only)(state.params)
    g_loss_sum = jax.lax.psum(loss_sum, "batch")
    g_tok_sum = jax.lax.psum(padmask.sum(), "batch")
    grad = jtu.tree_map(lambda x: x / jnp.maximum(1.0, g_tok_sum), jax.lax.psum(grad, "batch"))
    new_state = state.apply_gradients(grads=grad, dropout_rng=new_drp)
    loss_avg = g_loss_sum / jnp.maximum(1.0, g_tok_sum)
    return new_state, loss_avg

# --------------------------------------------------------------------------------------
# Budget-aware augmentation helpers
# --------------------------------------------------------------------------------------

def estimate_general_aug_per_row(flat: FlatConfig, _n_rows: int) -> float:
    e_span = (flat.span_masking_apply_percentage * flat.span_masking_augmentation_count) if flat.apply_span_masking else 0.0
    e_word_rev = (flat.prompt_reversal_percentage + flat.answer_reversal_percentage + flat.both_reversal_percentage)
    e_char_rev = float(flat.apply_answer_reversal) * float(flat.answer_reversal_percent)
    e_span_corr = (flat.span_corruption_augmentation_probability * 1.0) if flat.span_corruption_probability > 0.0 else 0.0
    return e_span + e_word_rev + e_char_rev + e_span_corr

@dataclass
class AugBudgets:
    target_total: int
    base_budget: int
    base_soft_cap: int
    arc_aug_budget: int
    gen_aug_budget: int

def compute_aug_budgets(flat: FlatConfig, total_rows_raw: int, arc_rows_raw: int) -> AugBudgets:
    K = int(flat.samples_per_epoch or 0)
    if K <= 0: return AugBudgets(0, total_rows_raw, total_rows_raw, 0, 0)
    e_per_row = estimate_general_aug_per_row(flat, total_rows_raw)
    arc_ratio = (arc_rows_raw / max(1, total_rows_raw))
    expected_arc_selected = arc_ratio * (K / (1.0 + max(0.0, e_per_row))) * flat.arc_aug_apply_percentage
    expected_arc_aug = int(round(expected_arc_selected * max(0, flat.arc_augs_per_item)))
    target_aug_total = int(K * float(flat.target_aug_fraction)) if flat.target_aug_fraction is not None else int(min(0.6 * K, max(expected_arc_aug, K * min(0.5, 0.25 + 0.15 * e_per_row))))
    arc_aug_budget = int(min(target_aug_total, max(0, expected_arc_aug)))
    gen_aug_budget = int(max(0, target_aug_total - arc_aug_budget))
    base_budget = int(max(1, K - (gen_aug_budget + arc_aug_budget)))
    base_soft_cap = int(min(total_rows_raw, math.ceil(base_budget * (1.0 + max(0.0, float(flat.budget_slack_fraction))))))
    return AugBudgets(K, base_budget, base_soft_cap, arc_aug_budget, gen_aug_budget)

# --------------------------------------------------------------------------------------
# Hydra config flattener
# --------------------------------------------------------------------------------------

def flatten_cfg(cfg: DictConfig) -> FlatConfig:
    train_prefix = abspath(cfg.data.train_file_prefix)
    cache_dir = abspath(cfg.model.cache_dir) if cfg.model.cache_dir else None
    output_dir = abspath(cfg.train.output_dir)
    arc_aug_log_dir = abspath(cfg.aug.arc_aug_log_dir) if cfg.aug.arc_aug_log_dir else "./"
    extras = []
    for ed in (cfg.data.extra_datasets or []):
        e = dict(ed)
        if "filename" in e and e["filename"]:
            e["filename"] = abspath(e["filename"])
        extras.append(e)

    # --- EVAL block normalize ---
    ev = cfg.get("eval", {})
    eval_dsets = []
    for d in (ev.get("datasets") or []):
        if isinstance(d, dict):
            name, path = d.get("name"), d.get("path")
        else:
            name, path = None, str(d)
        if not name:
            base = os.path.basename(path)
            name = os.path.splitext(os.path.splitext(base)[0])[0]
        eval_dsets.append({"name": name, "path": abspath(path)})

    return FlatConfig(
        # data
        train_file_prefix=train_prefix, max_prompt_tokens=cfg.data.max_prompt_tokens, max_answer_tokens=cfg.data.max_answer_tokens,
        samples_per_epoch=cfg.data.samples_per_epoch, is_tokenized=cfg.data.is_tokenized, extra_datasets=extras,
        # model
        model_name_or_path=cfg.model.model_name_or_path, use_fast_tokenizer=cfg.model.use_fast_tokenizer,
        bfloat16=cfg.model.bfloat16, gradient_checkpointing=cfg.model.gradient_checkpointing,
        tokenizer_dropout_enabled=cfg.model.tokenizer_dropout_enabled, tokenizer_dropout_rate=cfg.model.tokenizer_dropout_rate,
        use_auth_token=cfg.model.use_auth_token, cache_dir=cache_dir,
        # training
        output_dir=output_dir, learning_rate=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay,
        label_smoothing_factor=cfg.train.label_smoothing_factor, train_batch_size_per_device=cfg.train.train_batch_size_per_device,
        train_epochs=cfg.train.train_epochs, corpus_repeats=cfg.train.corpus_repeats, warmup_steps=cfg.train.warmup_steps,
        logging_steps=cfg.train.logging_steps, save_steps=cfg.train.save_steps, reset_lr_each_epoch=cfg.train.reset_lr_each_epoch,
        shuffle_training_data=cfg.train.shuffle_training_data, random_dataset_order=cfg.train.random_dataset_order,
        current_epoch=cfg.train.current_epoch, seed=cfg.train.seed,
        # mix
        non_arc_data_percentage=cfg.mix.non_arc_data_percentage,
        # augmentations
        apply_span_masking=cfg.aug.apply_span_masking, span_masking_apply_percentage=cfg.aug.span_masking_apply_percentage,
        span_masking_augmentation_count=cfg.aug.span_masking_augmentation_count, span_masking_min_percent=cfg.aug.span_masking_min_percent,
        span_masking_max_percent=cfg.aug.span_masking_max_percent, span_masking_include_answer_percent=cfg.aug.span_masking_include_answer_percent,
        span_masking_preprompt_length=cfg.aug.span_masking_preprompt_length, sequential_parts_split=cfg.aug.sequential_parts_split,
        prompt_reversal_percentage=cfg.aug.prompt_reversal_percentage, answer_reversal_percentage=cfg.aug.answer_reversal_percentage,
        both_reversal_percentage=cfg.aug.both_reversal_percentage, apply_answer_reversal=cfg.aug.apply_answer_reversal,
        answer_reversal_percent=cfg.aug.answer_reversal_percent, span_corruption_probability=cfg.aug.span_corruption_probability,
        span_corruption_mean_length=cfg.aug.span_corruption_mean_length, span_corruption_augmentation_probability=cfg.aug.span_corruption_augmentation_probability,
        # arc augmentations
        use_arc_augmentations=cfg.aug.use_arc_augmentations, arc_aug_apply_percentage=cfg.aug.arc_aug_apply_percentage,
        arc_augs_per_item=cfg.aug.arc_augs_per_item, geometric_color=dict(cfg.aug.geometric_color), order=dict(cfg.aug.order),
        mixup=dict(cfg.aug.mixup), input_output_swap=dict(cfg.aug.input_output_swap), combine=dict(cfg.aug.combine),
        mixup_combine=dict(cfg.aug.get('mixup_combine', {})),
        # arc logging
        arc_aug_log_count=cfg.aug.arc_aug_log_count, arc_aug_log_dir=arc_aug_log_dir, arc_aug_log_html=cfg.aug.arc_aug_log_html,
        # budgets
        target_aug_fraction=cfg.aug.get("target_aug_fraction"), budget_slack_fraction=cfg.aug.get("budget_slack_fraction", 0.15),
        # refine (existing)
        refine_enabled=bool(cfg.refine.enabled),
        refine_train_prob=float(cfg.refine.train_prob),
        refine_iterative_steps=int(cfg.refine.iterative_steps),
        refine_mask_frac_start=float(cfg.refine.mask_frac_start),
        refine_mask_frac_end=float(cfg.refine.mask_frac_end),
        refine_arc_only=bool(cfg.refine.arc_only),
        refine_no_mask_percent=float(cfg.refine.no_mask_percent),
        refine_add_confidence_masks=bool(cfg.refine.add_confidence_masks),
        # refine (new)
        refine_mask_mode=str(cfg.refine.get("mask_mode", "random_uniform")),
        refine_paired_enable=bool(cfg.refine.get("paired_enable", False)),
        refine_paired_fraction=float(cfg.refine.get("paired_fraction", 0.20)),
        refine_paired_decay=str(cfg.refine.get("paired_decay", "linear")),
        infer_min_steps=int(cfg.refine.get("infer_min_steps", 2)),
        infer_max_steps=int(cfg.refine.get("infer_max_steps", 5)),
        stop_if_stable_for=int(cfg.refine.get("stop_if_stable_for", 2)),
        # Mode-B
        mode_b_enable=bool(cfg.refine.get("mode_b_enable", False)),
        mode_b_fraction=float(cfg.refine.get("mode_b_fraction", 0.40)),
        mode_b_init=str(cfg.refine.get("mode_b_init", "mixed")),
        mode_b_random_corrupt_min=float(cfg.refine.get("mode_b_random_corrupt_min", 0.30)),
        mode_b_random_corrupt_max=float(cfg.refine.get("mode_b_random_corrupt_max", 0.60)),
        mode_b_zero_start_prob=float(cfg.refine.get("mode_b_zero_start_prob", 0.05)),
        # Prompt masking
        prompt_mask_enable=bool(cfg.refine.get("prompt_mask_enable", False)),
        prompt_mask_mode=str(cfg.refine.get("prompt_mask_mode", "random_uniform")),
        prompt_mask_frac_start=float(cfg.refine.get("prompt_mask_frac_start", 0.0)),
        prompt_mask_frac_end=float(cfg.refine.get("prompt_mask_frac_end", 0.0)),
        prompt_mask_guard_digits=bool(cfg.refine.get("prompt_mask_guard_digits", False)),
        prompt_mask_marker_guard=str(cfg.refine.get("prompt_mask_marker_guard", r"^(solve:|train|test|input\d+|output\d+|tinput\d+|toutput\d+|[.,])$")),
        # EVAL
        eval_enabled=bool(ev.get("enabled", False)),
        eval_only=bool(ev.get("only", False)),
        eval_datasets=eval_dsets,
        eval_batch_size_per_device=int(ev.get("batch_size_per_device", 4)),
        eval_limit_per_dataset=ev.get("limit_per_dataset"),
        eval_every_n_epochs=int(ev.get("every_n_epochs", 1)),
        eval_start_epoch=int(ev.get("start_epoch", 0)),
        eval_output_dir=abspath(ev.get("output_dir", os.path.join(output_dir, "eval"))),
        eval_write_predictions=bool(ev.get("write_predictions", True)),
        eval_shard_across_hosts=bool(ev.get("shard_across_hosts", True)),
        eval_max_new_tokens=int(ev.get("max_new_tokens", 1024)),
        eval_num_beams=int(ev.get("num_beams", 1)),
        eval_do_sample=bool(ev.get("do_sample", False)),
        eval_temperature=float(ev.get("temperature", 1.0)),
        eval_top_p=float(ev.get("top_p", 1.0)),
        eval_top_k=int(ev.get("top_k", 0)),
        eval_repetition_penalty=float(ev.get("repetition_penalty", 1.0)),
        eval_refine_min_steps=int(ev.get("refine_min_steps", cfg.refine.get("infer_min_steps", 2))),
        eval_refine_max_steps=int(ev.get("refine_max_steps", cfg.refine.get("infer_max_steps", 5))),
        eval_refine_stable_for=int(ev.get("refine_stable_for", cfg.refine.get("stop_if_stable_for", 2))),
        eval_mode_b_init=str(ev.get("mode_b_init", "zero_shot")),
    )

# --------------------------------------------------------------------------------------
# File picking logic
# --------------------------------------------------------------------------------------

def count_files(prefix: str) -> int:
    return len(glob.glob(f"{prefix}*.csv.gz")) or len(glob.glob(f"{prefix}*.csv"))

def pick_file(prefix: str, epoch: int, use_random_order: bool, run_seed: Optional[int] = None) -> Tuple[str, int, int]:
    n = count_files(prefix)
    if n == 0: raise FileNotFoundError(f"No dataset files match {prefix}*.csv.gz (or .csv)")
    pid = jax.process_index(); pcnt = jax.process_count()
    run_seed = _compute_run_seed() if run_seed is None else run_seed
    start_offset = (run_seed + 97 * pid) % n
    if use_random_order:
        rnd = random.Random(run_seed ^ (pid * 0x9E3779B1))
        order = list(range(n)); rnd.shuffle(order)
        stride = _coprime_stride(n, 2 * pcnt + 1 + (pid % 5))
        idx = (start_offset + epoch * stride + pid) % n
        pick = order[idx]
    else:
        stride = _coprime_stride(n, pcnt + 1 + (pid % 3))
        pick = (start_offset + epoch * stride + pid) % n
    path_gz = f"{prefix}{pick+1}.csv.gz"; path_csv = f"{prefix}{pick+1}.csv"
    data_path = path_gz if os.path.exists(path_gz) else path_csv
    return data_path, pick + 1, n

# --------------------------------------------------------------------------------------
# Schedules
# --------------------------------------------------------------------------------------

def create_lr_schedule(train_size: int, global_batch: int, epochs: int, warmup: int, lr: float, reset_each_epoch: bool):
    steps_per_epoch = max(1, train_size // max(1, global_batch))
    if reset_each_epoch:
        sp = steps_per_epoch; w = max(0, min(int(warmup), sp - 1))
        lr_f = float(lr); sp_f = float(sp); w_f = float(w)
        def schedule(step):
            s = jnp.asarray(step); s = jnp.mod(s, sp).astype(jnp.float32)
            w32 = jnp.asarray(w_f, dtype=jnp.float32); lr32 = jnp.asarray(lr_f, dtype=jnp.float32); sp32 = jnp.asarray(sp_f, dtype=jnp.float32)
            warm = jnp.where(w32 > 0.0, lr32 * (s / jnp.maximum(1.0, w32)), 0.0)
            after = lr32 * jnp.maximum(0.0, 1.0 - ((s - w32) / jnp.maximum(1.0, (sp32 - w32))))
            return jnp.where(s < w32, warm, after)
        return schedule
    total_steps = steps_per_epoch * max(1, int(epochs))
    if total_steps <= 1: return optax.constant_schedule(lr)
    w = max(0, min(int(warmup), total_steps - 1))
    warmup_fn = optax.linear_schedule(0.0, lr, w) if w > 0 else None
    decay_fn = optax.linear_schedule(lr, 0.0, max(1, total_steps - w))
    return decay_fn if warmup_fn is None else optax.join_schedules([warmup_fn, decay_fn], [w])

# ---------- Generic mask fraction samplers ----------

def _interp_mask_frac(mode: str, a: float, b: float, progress: float) -> float:
    """Return a fraction in [min(a,b), max(a,b)] by schedule and progress."""
    lo, hi = (min(a, b), max(a, b))
    mode = (mode or "random_uniform").lower()
    if mode == "random_uniform":
        return random.uniform(lo, hi)
    elif mode == "cosine":
        t = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, progress))))
        return a * (1.0 - t) + b * t
    else:  # "anneal" (linear)
        return a * (1.0 - progress) + b * progress

def _sample_mask_frac(flat: FlatConfig, progress: float) -> float:
    """Draft mask fraction using refine.* schedule."""
    return _interp_mask_frac(flat.refine_mask_mode, flat.refine_mask_frac_start, flat.refine_mask_frac_end, progress)

def _sample_prompt_mask_frac(flat: FlatConfig, progress: float) -> float:
    """Prompt mask fraction using refine.prompt_* schedule."""
    return _interp_mask_frac(flat.prompt_mask_mode, flat.prompt_mask_frac_start, flat.prompt_mask_frac_end, progress)

# ---------- Prompt masking (word-level) ----------

def _should_guard_token(tok: str, guard_digits: bool, marker_guard_re: re.Pattern) -> bool:
    if marker_guard_re.match(tok):  # always guard recognized markers/punctuation
        return True
    if guard_digits:
        return tok.isdigit()
    return False

def mask_prompt_text(prompt_text: str, *, frac: float, guard_digits: bool, marker_guard_regex: str) -> str:
    """
    Mask ~frac of eligible tokens in prompt_text with MASK_TOKEN.
    Eligible tokens are whitespace-split tokens that are not guarded by regex or (optionally) digit guard.
    """
    if not prompt_text or frac <= 0.0: return prompt_text
    toks = prompt_text.split()
    if not toks: return prompt_text
    marker_guard_re = re.compile(marker_guard_regex)
    maskable_idx = [i for i, t in enumerate(toks) if not _should_guard_token(t, guard_digits, marker_guard_re)]
    if not maskable_idx: return prompt_text
    k = max(1, int(round(min(1.0, max(0.0, frac)) * len(maskable_idx))))
    choose = set(random.sample(maskable_idx, k=min(k, len(maskable_idx))))
    for i in choose:
        toks[i] = MASK_TOKEN
    return " ".join(toks)

# ---------- Draft building + refine example builders ----------

def _build_draft_from_answer(ans: str, tokenizer, mask_frac: float, cap_tokens: int, mask_token: str = MASK_TOKEN) -> str:
    ans = normalize_string(ans)
    a_tokens = tokenizer.tokenize(ans)
    if not a_tokens:
        draft_tokens = []
    else:
        n = len(a_tokens)
        k = max(1, int(round(n * max(0.0, min(1.0, mask_frac)))))
        idx = np.arange(n); np.random.shuffle(idx)
        mset = set(idx[:k]) if k < n else set(range(n))
        draft_tokens = [(mask_token if i in mset else t) for i, t in enumerate(a_tokens)]
    if len(draft_tokens) > cap_tokens:
        draft_tokens = draft_tokens[:cap_tokens]
    return tokenizer.convert_tokens_to_string(draft_tokens) if draft_tokens else ans

def build_refine_example(row: Dict[str, str], tokenizer, *, draft: Optional[str], mask_frac: Optional[float], flat: FlatConfig, prompt_text: Optional[str] = None) -> Dict[str, str]:
    """
    Build a single refine training example (Mode-A masked-draft).
    - If draft is provided, use it (truncated).
    - Else build masked draft from true answer using mask_frac.
    - Optionally override the base prompt text with prompt_text (for prompt masking).
    """
    ans = normalize_string(row["correct_answer"])
    cap = int(0.5 * flat.max_prompt_tokens)
    if draft is None:
        mf = 0.0 if (mask_frac is None) else float(mask_frac)
        draft = _build_draft_from_answer(ans, tokenizer, mf, cap)
    else:
        d_tokens = tokenizer.tokenize(draft)
        if len(d_tokens) > cap:
            draft = tokenizer.convert_tokens_to_string(d_tokens[:cap])

    base_prompt = row['prompt'] if prompt_text is None else prompt_text
    refine_prompt = f"{base_prompt} {SEP} {REFINE_PREFIX} {DRAFT_START} {draft} {DRAFT_END} {FINAL_PREFIX}"
    return {"prompt": refine_prompt, "correct_answer": ans, "is_refine": 1}

# ---------- Mode-B (grid-state) helper ----------

def resize_grid(input_grid: List[List[int]], target_rows: int, target_cols: int) -> List[List[int]]:
    input_rows = len(input_grid)
    input_cols = len(input_grid[0]) if input_rows > 0 else 0
    down_r = target_rows < input_rows
    down_c = target_cols < input_cols
    out = []
    for r in range(target_rows):
        row_out = []
        for c in range(target_cols):
            if down_r:
                r0 = int(r * input_rows / target_rows); r1 = int((r + 1) * input_rows / target_rows)
            else:
                frac_r = r * (input_rows - 1) / (target_rows - 1) if target_rows > 1 else 0
                r0 = r1 = min(round(frac_r), input_rows - 1)
            if down_c:
                c0 = int(c * input_cols / target_cols); c1 = int((c + 1) * input_cols / target_cols)
            else:
                frac_c = c * (input_cols - 1) / (target_cols - 1) if target_cols > 1 else 0
                c0 = c1 = min(round(frac_c), input_cols - 1)
            if down_r or down_c:
                patch = [input_grid[i][j]
                         for i in range(r0, max(r1, r0 + 1))
                         for j in range(c0, max(c1, c0 + 1))]
                cnt = Counter(patch)
                val = max(cnt.items(), key=lambda x: (x[1], x[0]))[0]
            else:
                val = input_grid[r0][c0]
            row_out.append(int(val))
        out.append(row_out)
    return out

def _scramble_grid_cells(grid: List[List[int]], frac: float, num_syms: int = 10) -> List[List[int]]:
    H = len(grid); W = len(grid[0]) if H else 0
    out = [row[:] for row in grid]
    n = H * W
    k = max(1, int(round(max(0.0, min(1.0, float(frac))) * n)))
    if k <= 0: return out
    idxs = np.random.choice(n, size=min(k, n), replace=False)
    for idx in idxs:
        r = idx // W; c = idx % W
        out[r][c] = int(np.random.randint(0, num_syms))
    return out

def build_gridstate_example(row: Dict[str, str], flat: FlatConfig, *, base_prompt_text: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Build a Mode-B (grid-state) refine example from an ARC row.
    Prompt gets:  ... ||| refine-grid: rows=H cols=W <<STATE>> <grid> <<END_STATE>> final:
    Target: final correct grid (same format you already use).
    """
    task = prompt_to_arc_task(row["prompt"], row["correct_answer"])
    if not task:
        return None
    g_true = task["test"][0]["output"]
    g_in   = task["test"][0]["input"]
    H, W = shape(g_true)

    if random.random() < float(flat.mode_b_zero_start_prob):
        cand = [[0] * W for _ in range(H)]
    else:
        init_mode = (flat.mode_b_init or "mixed").lower()
        if init_mode == "from_test_input":
            cand = resize_grid(g_in, H, W)
        elif init_mode == "random":
            p = random.uniform(float(flat.mode_b_random_corrupt_min), float(flat.mode_b_random_corrupt_max))
            cand = _scramble_grid_cells(g_true, p)
        else:  # mixed
            if random.random() < 0.5:
                cand = resize_grid(g_in, H, W)
            else:
                p = random.uniform(float(flat.mode_b_random_corrupt_min), float(flat.mode_b_random_corrupt_max))
                cand = _scramble_grid_cells(g_true, p)

    state_str = grid_to_string(cand)
    base_prompt = row['prompt'] if base_prompt_text is None else base_prompt_text
    new_prompt = (
        f"{base_prompt} {SEP} {REFINE_GRID_PREFIX} "
        f"rows={H} cols={W} {STATE_START} {state_str} {STATE_END} {FINAL_PREFIX}"
    )
    return {"prompt": new_prompt, "correct_answer": grid_to_string(g_true), "is_refine": 1}


# ---------- Inference helper: iterative refine with stability stop ----------

def refine_predict(model, tokenizer, prompt_text: str, initial_answer: str, *, min_steps: int = 2, max_steps: int = 5, stop_if_stable_for: int = 2, max_new_tokens: int = 2048, params=None, **gen_kwargs) -> str:
    draft = initial_answer
    last_decoded = initial_answer
    stable_count = 1
    for step in range(max(1, int(max_steps))):
        ref_prompt = f"{prompt_text} {SEP} {REFINE_PREFIX} {DRAFT_START} {draft} {DRAFT_END} {FINAL_PREFIX}"
        enc = tokenizer(ref_prompt, max_length=4096, truncation=True, return_tensors="np")
        out = model.generate(**enc, params=params, max_new_tokens=max_new_tokens, **gen_kwargs)
        decoded = tokenizer.decode(out.sequences[0], skip_special_tokens=True).strip()

        if decoded == last_decoded:
            stable_count += 1
        else:
            stable_count = 1
        
        last_decoded = decoded
        draft = decoded

        if (step + 1) >= min_steps and stable_count >= stop_if_stable_for:
            break
    return draft

# ======================================================================================
# EVAL HELPERS (zero-shot, Refine-A masked-draft, Refine-B grid-state with iterations)
# ======================================================================================

def _gen_kwargs_from_flat(flat: FlatConfig) -> Dict[str, Any]:
    # NOTE: leave OUT max_new_tokens to avoid collisions when callers pass it explicitly.
    kw = {
        "num_beams": int(flat.eval_num_beams),
        "do_sample": bool(flat.eval_do_sample),
        "repetition_penalty": float(flat.eval_repetition_penalty),
    }
    if flat.eval_do_sample:
        kw.update(dict(
            temperature=float(flat.eval_temperature),
            top_p=float(flat.eval_top_p),
            top_k=int(flat.eval_top_k),
        ))
    return kw

def _decode_text(model, tokenizer, text: str, params, gen_kwargs) -> str:
    enc = tokenizer(text, max_length=4096, truncation=True, return_tensors="np")
    out = model.generate(**enc, params=params, **gen_kwargs)
    return tokenizer.decode(out.sequences[0], skip_special_tokens=True).strip()

def _decode_to_grid_str(s: str) -> Optional[str]:
    # Try ARC-style with prefix, then plain, then best-effort cleanup.
    g = _plain_grid_to_grid(output_to_string(s)) or _plain_grid_to_grid(s)
    if g is None:
        ss = re.sub(r"[^0-9 ]+", " ", s)
        ss = re.sub(r"\s+", " ", ss).strip()
        g = _plain_grid_to_grid(ss)
    return grid_to_string(g) if g and is_grid(g) else None

def _arc_metrics(gt_grid_str: str, pred_grid_str: Optional[str]) -> Tuple[float, float]:
    """Returns (grid_exact, pixel_acc). If parse fails, returns (0.0, 0.0)."""
    try:
        gT = _plain_grid_to_grid(gt_grid_str) or output_to_grid(gt_grid_str)
        gP = _plain_grid_to_grid(pred_grid_str) if pred_grid_str else None
        if not (gT and gP and is_grid(gT) and is_grid(gP)): return 0.0, 0.0
        if shape(gT) != shape(gP): return 0.0, 0.0
        H, W = shape(gT); tot = H * W
        eq = sum(1 for r in range(H) for c in range(W) if gT[r][c] == gP[r][c])
        return (1.0 if eq == tot else 0.0, eq / max(1, tot))
    except Exception:
        return 0.0, 0.0

def refine_grid_predict(model, tokenizer, prompt_text: str, initial_grid_str: str, *,
                        min_steps: int, max_steps: int, stable_for: int, params, gen_kwargs) -> str:
    """Iterative Mode-B: feed last state as new <<STATE>> until stable."""
    last = initial_grid_str
    last_stable = 1
    for step in range(max(1, max_steps)):
        g = _plain_grid_to_grid(last)
        if not g:  # invalid -> bail out with whatever we have
            return last
        H, W = shape(g)
        ref_prompt = (
            f"{prompt_text} {SEP} {REFINE_GRID_PREFIX} "
            f"rows={H} cols={W} {STATE_START} {grid_to_string(g)} {STATE_END} {FINAL_PREFIX}"
        )
        decoded = _decode_text(model, tokenizer, ref_prompt, params, gen_kwargs)
        nxt = _decode_to_grid_str(decoded) or last  # keep last if decode fails
        if nxt == last:
            last_stable += 1
        else:
            last_stable = 1
        last = nxt
        if (step + 1) >= min_steps and last_stable >= stable_for:
            break
    return last

def _fix_rows_exact(df: pd.DataFrame, *, target_rows: int, seed: int) -> pd.DataFrame:
    """Return exactly target_rows rows (deterministic); truncate or sample with replacement."""
    if target_rows <= 0:
        return df.iloc[0:0].copy()
    n = len(df)
    if n == target_rows:
        return df.reset_index(drop=True)
    replace = n < target_rows
    return df.sample(n=target_rows, replace=replace, random_state=seed).reset_index(drop=True)

def _pick_modeb_seed_grid(row: Dict[str, str], zero_shot_pred: Optional[str], *, init: str) -> Optional[str]:
    """Choose starting grid; cascade to safe fallbacks so Refine-B always runs."""
    init = (init or "zero_shot").lower()
    t = prompt_to_arc_task(row["prompt"], row["correct_answer"])

    def _zeros_from_task(tt):
        H, W = shape(tt["test"][0]["input"]) if tt else (1, 1)
        return grid_to_string([[0]*W for _ in range(H)])

    # Try requested policy
    if init == "zero_shot" and zero_shot_pred:
        g = _decode_to_grid_str(zero_shot_pred)
        if g:
            return g
        init = "from_test_input"

    if t and init == "from_test_input":
        return grid_to_string(t["test"][0]["input"])

    if t and init == "zeros":
        return _zeros_from_task(t)

    if t and init == "random":
        H, W = shape(t["test"][0]["input"])
        return grid_to_string([[random.randint(0, 9) for _ in range(W)] for _ in range(H)])

    # Ultimate fallbacks
    if t:
        return grid_to_string(t["test"][0]["input"])
    return "0"

def _ensure_dir(p: str):
    try: os.makedirs(p, exist_ok=True)
    except Exception: pass

def _chunk(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def _eval_one_dataset(model, params, tokenizer, tokenizer_inp, flat: FlatConfig, dname: str, dpath: str, *, rep: int, epoch: int):
    """Sharded across hosts if requested. Writes CSVs per host and prints summary."""
    pid, pcnt = jax.process_index(), jax.process_count()
    _ensure_dir(flat.eval_output_dir)

    df = read_csv_robust(dpath)
    df = df[["prompt","correct_answer"]].dropna().reset_index(drop=True)
    if flat.eval_limit_per_dataset:
        df = df.iloc[: int(flat.eval_limit_per_dataset)].copy()

    # shard across hosts
    if flat.eval_shard_across_hosts and pcnt > 1:
        df = df.iloc[np.arange(len(df)) % pcnt == pid].reset_index(drop=True)

    n = len(df)
    if n == 0:
        if pid == 0: print(f"[EVAL:{dname}] No rows to evaluate on this host.")
        return

    gen_kwargs = _gen_kwargs_from_flat(flat)
    gen_kwargs_with_max = {**gen_kwargs, "max_new_tokens": int(flat.eval_max_new_tokens)}
    per_host_bs = max(1, int(flat.eval_batch_size_per_device) * jax.local_device_count())

    # outputs
    rows_out = []
    zs_em = zs_grid = zs_pix = 0.0
    ra_em = ra_grid = ra_pix = 0.0
    rb_em = rb_grid = rb_pix = 0.0

    for batch in tqdm(_chunk(df.to_dict("records"), per_host_bs), total=math.ceil(n/per_host_bs),
                      desc=f"[EVAL:{dname}] host {pid}", disable=(pid != 0)):
        for row in batch:
            prompt_text = row["prompt"]
            gold = row["correct_answer"].strip()

            # 0-shot
            pred0 = _decode_text(model, tokenizer, prompt_text, params, gen_kwargs_with_max)

            em0 = 1.0 if normalize_string(pred0) == normalize_string(gold) else 0.0
            gex0, pax0 = (0.0, 0.0)
            if prompt_text.startswith("solve: "):
                gex0, pax0 = _arc_metrics(gold, _decode_to_grid_str(pred0))

            # Refine-A
            ra = refine_predict(
                model, tokenizer, prompt_text, pred0,
                min_steps=flat.eval_refine_min_steps,
                max_steps=flat.eval_refine_max_steps,
                stop_if_stable_for=flat.eval_refine_stable_for,
                max_new_tokens=flat.eval_max_new_tokens,  # explicit here
                params=params, **gen_kwargs                 # NO max in this dict
            )

            emA = 1.0 if normalize_string(ra) == normalize_string(gold) else 0.0
            gexA, paxA = (0.0, 0.0)
            if prompt_text.startswith("solve: "):
                gexA, paxA = _arc_metrics(gold, _decode_to_grid_str(ra))

            # Refine-B (grid-state)
            seed_grid = _pick_modeb_seed_grid(row, pred0, init=flat.eval_mode_b_init)
            if seed_grid:
                rb = refine_grid_predict(
                    model, tokenizer, prompt_text, seed_grid,
                    min_steps=flat.eval_refine_min_steps,
                    max_steps=flat.eval_refine_max_steps,
                    stable_for=flat.eval_refine_stable_for,
                    params=params, gen_kwargs=gen_kwargs_with_max
                )
            else:
                rb = pred0

            emB = 1.0 if normalize_string(rb) == normalize_string(gold) else 0.0
            gexB, paxB = (0.0, 0.0)
            if prompt_text.startswith("solve: "):
                gexB, paxB = _arc_metrics(gold, _decode_to_grid_str(rb))

            zs_em += em0; zs_grid += gex0; zs_pix += pax0
            ra_em += emA; ra_grid += gexA; ra_pix += paxA
            rb_em += emB; rb_grid += gexB; rb_pix += paxB

            if flat.eval_write_predictions:
                rows_out.append({
                    "prompt": prompt_text,
                    "gold": gold,
                    "pred_zero_shot": pred0,
                    "pred_refine_A": ra,
                    "pred_refine_B": rb,
                    "em_0": em0, "grid_0": gex0, "pix_0": pax0,
                    "em_A": emA, "grid_A": gexA, "pix_A": paxA,
                    "em_B": emB, "grid_B": gexB, "pix_B": paxB,
                })

    # summarize
    denom = float(max(1, n))
    summary = {
        "dataset": dname,
        "host": pid,
        "n": n,
        "zero_shot": {"em": zs_em/denom, "grid_exact": zs_grid/denom, "pixel_acc": zs_pix/denom},
        "refine_A":  {"em": ra_em/denom, "grid_exact": ra_grid/denom, "pixel_acc": ra_pix/denom},
        "refine_B":  {"em": rb_em/denom, "grid_exact": rb_grid/denom, "pixel_acc": rb_pix/denom},
    }

    # write files
    stamp = f"rep{rep}_epoch{epoch}_host{pid}"
    if flat.eval_write_predictions and rows_out:
        csv_path = os.path.join(flat.eval_output_dir, f"{dname}_{stamp}.csv")
        pd.DataFrame(rows_out).to_csv(csv_path, index=False, quoting=csv.QUOTE_ALL)
        if pid == 0: print(f"[EVAL:{dname}] wrote predictions → {csv_path}")
    sum_path = os.path.join(flat.eval_output_dir, f"{dname}_{stamp}.summary.json")
    with open(sum_path, "w", encoding="utf-8") as f: json.dump(summary, f, indent=2)
    if pid == 0:
        print(f"[EVAL:{dname}] summary: {json.dumps(summary, indent=2)}")

def run_eval(model, state_or_params, tokenizer, tokenizer_inp, flat: FlatConfig, *, rep: int, epoch: int):
    """Entry point. Accepts replicated state or single-host params; extracts params for generate."""
    # de-replicate if needed
    params = state_or_params
    try:
        # detect TrainState-like
        _ = state_or_params.params
        params = jax.device_get(jtu.tree_map(lambda x: x[0], state_or_params.params))
    except Exception:
        # it's already raw params
        pass

    for ds in flat.eval_datasets:
        _eval_one_dataset(model, params, tokenizer, tokenizer_inp, flat, ds["name"], ds["path"], rep=rep, epoch=epoch)

# --------------------------------------------------------------------------------------
# Host-0 AGGREGATOR
# --------------------------------------------------------------------------------------

def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def _try_concat_csv(paths: List[str]) -> Optional[pd.DataFrame]:
    frames = []
    for p in paths:
        if os.path.exists(p):
            try:
                frames.append(pd.read_csv(p))
            except Exception as e:
                print(f"[AGG] skip CSV {p}: {e}")
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)

def aggregate_eval_summaries(flat: FlatConfig, rep: int, epoch: int, *, wait_for_hosts: bool = True, timeout_s: int = 600, poll_s: float = 2.0):
    """Host-0: merge per-host JSON summaries (and optionally prediction CSVs) into single files."""
    if jax.process_index() != 0:
        return
    pcnt = max(1, jax.process_count())
    _ensure_dir(flat.eval_output_dir)

    for ds in flat.eval_datasets:
        dname = ds["name"]
        expected_summ = [os.path.join(flat.eval_output_dir, f"{dname}_rep{rep}_epoch{epoch}_host{h}.summary.json") for h in range(pcnt)]
        expected_pred = [os.path.join(flat.eval_output_dir, f"{dname}_rep{rep}_epoch{epoch}_host{h}.csv") for h in range(pcnt)]

        # wait loop
        print(f"[AGG:{dname}] Waiting for {pcnt} hosts to finish evaluation...")
        start = time.time()
        while True:
            have = [p for p in expected_summ if os.path.exists(p)]
            if len(have) == pcnt or not wait_for_hosts or (time.time() - start) > timeout_s:
                if len(have) < pcnt:
                    print(f"[AGG:{dname}] WARNING: Timeout reached. Found {len(have)}/{pcnt} summaries.")
                break
            time.sleep(poll_s)

        # read what we have
        summaries = []
        for p in expected_summ:
            j = _read_json(p)
            if j is not None:
                summaries.append(j)
        if not summaries:
            print(f"[AGG:{dname}] No summaries found to aggregate.")
            continue

        # weighted average by n
        N = sum(s["n"] for s in summaries)
        def wavgs(key):
            num_em = sum(s[key]["em"] * s["n"] for s in summaries)
            num_ge = sum(s[key]["grid_exact"] * s["n"] for s in summaries)
            num_px = sum(s[key]["pixel_acc"] * s["n"] for s in summaries)
            return {
                "em": (num_em / max(1, N)),
                "grid_exact": (num_ge / max(1, N)),
                "pixel_acc": (num_px / max(1, N)),
            }

        agg = {
            "dataset": dname,
            "rep": rep,
            "epoch": epoch,
            "hosts_expected": pcnt,
            "hosts_received": sorted([s["host"] for s in summaries]),
            "n_total": N,
            "zero_shot": wavgs("zero_shot"),
            "refine_A": wavgs("refine_A"),
            "refine_B": wavgs("refine_B"),
        }

        agg_json_path = os.path.join(flat.eval_output_dir, f"{dname}_rep{rep}_epoch{epoch}_AGG.summary.json")
        with open(agg_json_path, "w", encoding="utf-8") as f:
            json.dump(agg, f, indent=2)
        print(f"[AGG:{dname}] Wrote aggregated summary -> {agg_json_path}")
        print(json.dumps(agg, indent=2))

        # also a CSV row summary (one line per method)
        rows = []
        for method in ("zero_shot", "refine_A", "refine_B"):
            rows.append({
                "dataset": dname, "rep": rep, "epoch": epoch, "method": method,
                "n_total": N,
                "em": agg[method]["em"],
                "grid_exact": agg[method]["grid_exact"],
                "pixel_acc": agg[method]["pixel_acc"],
            })
        agg_csv_path = os.path.join(flat.eval_output_dir, f"{dname}_rep{rep}_epoch{epoch}_AGG.summary.csv")
        pd.DataFrame(rows).to_csv(agg_csv_path, index=False)
        print(f"[AGG:{dname}] Wrote aggregated summary table -> {agg_csv_path}")

        # concatenate predictions (optional)
        if flat.eval_write_predictions:
            preds = _try_concat_csv([p for p in expected_pred if os.path.exists(p)])
            if preds is not None:
                outp = os.path.join(flat.eval_output_dir, f"{dname}_rep{rep}_epoch{epoch}_ALL_HOSTS.csv.gz")
                preds.to_csv(outp, index=False, quoting=csv.QUOTE_ALL, compression="gzip")
                print(f"[AGG:{dname}] Wrote concatenated predictions -> {outp}")
            else:
                print(f"[AGG:{dname}] No predictions to concatenate (or read errors).")


# --------------------------------------------------------------------------------------
# Main (Hydra)
# --------------------------------------------------------------------------------------

@hydra.main(config_path=".", config_name="config", version_base=None)
def main(cfg: DictConfig):
    if jax.process_index() == 0:
        print(OmegaConf.to_yaml(cfg, resolve=True))
    flat = flatten_cfg(cfg)

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
    # Tame HF generation logger noise on each generate()
    try:
        from transformers.generation.utils import logger as _gen_logger
        _gen_logger.setLevel(logging.ERROR)
    except Exception:
        pass
    transformers.utils.logging.set_verbosity_info() if jax.process_index() == 0 else transformers.utils.logging.set_verbosity_error()
    print(f"WD (Hydra job dir): {os.getcwd()}")
    print("Local devices:", jax.local_device_count(), "| Process index:", jax.process_index())
    log_phase("Start")

    flat.seed = set_seed(flat.seed)

    hf_cfg = AutoConfig.from_pretrained(flat.model_name_or_path, cache_dir=flat.cache_dir, use_auth_token=flat.use_auth_token or None)
    tokenizer_inp, tokenizer = build_tokenizers(
        flat.model_name_or_path,
        flat.cache_dir,
        flat.use_fast_tokenizer,
        flat.use_auth_token,
        flat.tokenizer_dropout_enabled,
        flat.tokenizer_dropout_rate,
    )
    log_phase("Loaded tokenizers")

    model = FlaxAutoModelForSeq2SeqLM.from_pretrained(
        flat.model_name_or_path, config=hf_cfg, seed=flat.seed,
        dtype=jnp.bfloat16 if flat.bfloat16 else jnp.float32, use_auth_token=flat.use_auth_token or None,
    )
    if flat.gradient_checkpointing:
        try: model.enable_gradient_checkpointing()
        except AttributeError: pass
    if model.config.decoder_start_token_id is None:
        raise ValueError("config.decoder_start_token_id must be set")

    def _find_vocab_size_from_params(params):
        try: return int(params["shared"]["embedding"].shape[0])
        except Exception: pass
        flatp = traverse_util.flatten_dict(params)
        for path, value in flatp.items():
            if path[-1] in ("embedding","embed_tokens","token_embed","token_embeddings") and getattr(value, "ndim", 0) == 2:
                return int(value.shape[0])
        raise KeyError("Could not locate embedding matrix in params for vocab-size check.")

    tok_vs = len(tokenizer); mod_vs = _find_vocab_size_from_params(model.params)
    assert tok_vs == mod_vs, f"[VOCAB] mismatch: tokenizer={tok_vs} model={mod_vs}"
    if jax.process_index() == 0:
        W = model.params["shared"]["embedding"]; mean = float(jnp.mean(W)); rms = float(jnp.sqrt(jnp.mean(W * W)))
        print(f"[CKPT] shared/embedding mean={mean:.6f} rms={rms:.6f} (V={mod_vs})")

    # --- EVAL-ONLY fast path ---
    if flat.eval_enabled and flat.eval_only:
        print("[EVAL] Running eval-only mode...")
        run_eval(model, model.params, tokenizer, tokenizer_inp, flat, rep=0, epoch=flat.current_epoch)
        if flat.eval_shard_across_hosts and jax.process_count() > 1:
            aggregate_eval_summaries(flat, rep=0, epoch=flat.current_epoch, wait_for_hosts=True)
        return

    # optimizer/state
    def build_optimizer(train_size: int, global_batch: int):
        lr_sched = create_lr_schedule(train_size, global_batch, flat.train_epochs, flat.warmup_steps, flat.learning_rate, flat.reset_lr_each_epoch)
        tx = optax.adamw(lr_sched, b1=0.9, b2=0.999, eps=1e-8, weight_decay=flat.weight_decay, mask=weight_decay_mask)
        return lr_sched, tx

    class TrainState(train_state.TrainState):
        dropout_rng: jnp.ndarray
        def replicate(self): return jax_utils.replicate(self).replace(dropout_rng=shard_prng_key(self.dropout_rng))

    lr_sched, tx = build_optimizer(train_size=flat.samples_per_epoch if flat.samples_per_epoch is not None else 1, global_batch=flat.train_batch_size_per_device * max(1, jax.local_device_count()))
    log_phase("Built optimizer & LR schedule")

    rng = jax.random.PRNGKey(flat.seed); rng, dropout_rng = jax.random.split(rng)
    state = TrainState.create(apply_fn=model.__call__, params=model.params, tx=tx, dropout_rng=dropout_rng)
    log_phase("Created TrainState")
    state = state.replicate()
    log_phase("Replicated TrainState to devices")

    p_train_step = jax.pmap(lambda st, b: train_step(st, b, flat.label_smoothing_factor), axis_name="batch", donate_argnums=(0,))
    p_eval_step = jax.pmap(lambda st, b: eval_step(st, b, flat.label_smoothing_factor), axis_name="batch")

    def _dummy_batch(src_len, tgt_len, dec_start, pad_id):
        ldc = jax.local_device_count(); per_dev = flat.train_batch_size_per_device
        def Z(*shp): return np.zeros(shp, dtype=np.int32)
        def O(*shp): return np.ones(shp, dtype=np.int32)
        input_ids = Z(ldc, per_dev, src_len); attention_mask = O(ldc, per_dev, src_len)
        labels = Z(ldc, per_dev, tgt_len)
        decoder_input_ids = np.pad(Z(ldc, per_dev, tgt_len - 1), ((0,0),(0,0),(1,0)), constant_values=dec_start)
        decoder_attention_mask = O(ldc, per_dev, tgt_len); is_refine = Z(ldc, per_dev)
        return {"input_ids": input_ids,"attention_mask": attention_mask,"labels": labels,"decoder_input_ids": decoder_input_ids,"decoder_attention_mask": decoder_attention_mask,"is_refine": is_refine}
    log_phase("Compiling JITs (no update)")
    _dummy = _dummy_batch(flat.max_prompt_tokens, flat.max_answer_tokens, model.config.decoder_start_token_id, model.config.pad_token_id)
    _ = p_eval_step(state, _dummy); jax.block_until_ready(_)
    log_phase("Warm-up compile done")

    run_seed = _compute_run_seed()
    if jax.process_index() == 0:
        print(f"[data-order] run_seed={run_seed} (override with env DATA_ORDER_SEED=<int>)")
    rng, data_rng = jax.random.split(rng)

    def load_df(path: str) -> pd.DataFrame:
        df = read_csv_robust(path, chunksize=10_000)
        raw_cols = {"prompt", "correct_answer"}; tok_cols = {"input_ids", "attention_mask", "labels"}
        if raw_cols.issubset(df.columns):
            df = df[["prompt", "correct_answer"]].copy().dropna()
            df["prompt"] = df["prompt"].astype(str).apply(normalize_string)
            df["correct_answer"] = df["correct_answer"].astype(str).apply(normalize_string)
            return df.dropna()
        if flat.is_tokenized and tok_cols.issubset(df.columns):
            return df[list(tok_cols)].copy()
        raise ValueError(f"{path} missing required columns (need {raw_cols} or pre-tokenized {tok_cols})")

    def maybe_add_extra(df_main: pd.DataFrame) -> pd.DataFrame:
        if not flat.extra_datasets: return df_main
        out = [df_main]; base_n = len(df_main)
        for ed in flat.extra_datasets:
            filename = ed.get("filename"); pct = float(ed.get("percentage", 0.0)); skip_tok = bool(ed.get("skip_tokenization", False))
            if not filename or pct <= 0.0: continue
            take = int(base_n * pct); edf = read_csv_robust(filename)
            if {"prompt","correct_answer"}.issubset(edf.columns):
                edf = edf[["prompt", "correct_answer"]].dropna()
                edf["prompt"] = edf["prompt"].astype(str).apply(normalize_string)
                edf["correct_answer"] = edf["correct_answer"].astype(str).apply(normalize_string)
                edf = filter_max_tokens(edf, tokenizer, flat.max_prompt_tokens, flat.max_answer_tokens, skip_tok)
            else:
                keep = [c for c in ["input_ids","attention_mask","labels"] if c in edf.columns]
                edf = edf[keep]
            if len(edf) > take: edf = edf.sample(n=take, random_state=42)
            out.append(edf)
        return pd.concat(out, ignore_index=True)

    per_host_batch = flat.train_batch_size_per_device * jax.local_device_count()
    print("Per-host batch size:", per_host_batch)
    if flat.samples_per_epoch is None:
        raise ValueError("data.samples_per_epoch must be set to a fixed value to build a stable learning rate schedule.")

    def _pair_decay_split(flat: FlatConfig) -> Tuple[float, float]:
        a, b = float(flat.refine_mask_frac_start), float(flat.refine_mask_frac_end)
        hi, lo = (max(a, b), min(a, b))
        if flat.refine_paired_decay.lower() == "cosine":
            t = random.random()
            m1 = lo + (hi - lo) * (0.5 * (1.0 + math.cos(math.pi * (1.0 - t))))
        else:
            m1 = random.uniform(lo, hi)
        m2 = random.uniform(lo, m1)
        return (m1, m2)

    # ----------------------------
    # Metrics CSV schema handling
    # ----------------------------
    CSV_SCHEMA_VERSION = 2  # increment when changing columns
    CSV_HEADER_V2 = [
        "time_iso","rep","epoch","data_file_idx","data_file_total","host","global_step","step_in_epoch","steps_per_epoch","lr","tokens","loss","acc","refine_loss","base_loss","refine_acc","base_acc","refine_frac","refine_gain_pp"
    ]
    KNOWN_HEADERS = {
        1: ["time_iso","rep","epoch","data_file_idx","data_file_total","host","global_step","step_in_epoch","steps_per_epoch","lr","tokens","loss","acc","refine_loss","base_loss","refine_acc","base_acc","refine_frac"],
        2: CSV_HEADER_V2,
    }

    # Start training
    for rep in range(flat.corpus_repeats):
        for epoch in range(flat.current_epoch, flat.train_epochs):
            data_path, file_no, n_files = pick_file(flat.train_file_prefix, epoch, flat.random_dataset_order, run_seed=run_seed)
            print(f"\n[rep={rep}] epoch {epoch} • host {jax.process_index()} • file {file_no}/{n_files}: {data_path}")

            metrics_dir = os.path.join(flat.output_dir, "metrics")
            _ensure_dir(metrics_dir)
            csv_path = os.path.join(metrics_dir, f"train_metrics_host{jax.process_index()}.csv")
            need_header = not os.path.exists(csv_path)
            if not need_header:
                # Validate existing header; rotate file if schema differs.
                try:
                    with open(csv_path, "r") as _fh_check:
                        first_line = _fh_check.readline().strip()
                        existing_header = [h.strip() for h in first_line.split(",") if h.strip()]
                        expected_header = KNOWN_HEADERS[CSV_SCHEMA_VERSION]
                        if existing_header != expected_header:
                            # If it's one of the known older headers, rotate to preserve; else also rotate.
                            rotated_path = csv_path + f".v{CSV_SCHEMA_VERSION}_upgrade_{int(time.time())}.bak"
                            import shutil as _shutil
                            _shutil.move(csv_path, rotated_path)
                            if jax.process_index() == 0:
                                print(f"[CSV SCHEMA] Header mismatch. Rotated old metrics file to {rotated_path}")
                            need_header = True
                except Exception as e:
                    if jax.process_index() == 0:
                        print(f"[CSV SCHEMA] Could not inspect existing metrics CSV ({e}); will write new header.")
                    need_header = True

            # Schema manifest (best-effort)
            manifest_path = os.path.join(metrics_dir, "metrics_schema.json")
            if need_header and jax.process_index() == 0:
                try:
                    manifest = {
                        "schema_version": CSV_SCHEMA_VERSION,
                        "header": CSV_HEADER_V2,
                        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                    with open(manifest_path, "w") as _mfh:
                        json.dump(manifest, _mfh, indent=2)
                except Exception as e:
                    print(f"[CSV SCHEMA] Failed to write schema manifest: {e}")
            elif not need_header and jax.process_index() == 0 and os.path.exists(manifest_path):
                try:
                    with open(manifest_path, "r") as _mfh:
                        manifest_existing = json.load(_mfh)
                    if manifest_existing.get("schema_version") != CSV_SCHEMA_VERSION:
                        print(f"[CSV SCHEMA] Manifest version {manifest_existing.get('schema_version')} differs from code {CSV_SCHEMA_VERSION}.")
                except Exception as e:
                    print(f"[CSV SCHEMA] Could not read existing manifest: {e}")
            csv_fh = None; csv_writer = None
            try:
                csv_fh = open(csv_path, "a", newline="")
                csv_writer = csv.writer(csv_fh)
                if need_header:
                    csv_writer.writerow(CSV_HEADER_V2)
                csv_fh.flush()
            except Exception as e:
                if jax.process_index() == 0: print(f"[CSV LOG] Could not open metrics CSV: {e}")

            df_full = maybe_add_extra(load_df(data_path))
            if {"prompt","correct_answer"}.issubset(df_full.columns):
                df_full = df_full[df_full["prompt"].notna() & df_full["correct_answer"].notna()].reset_index(drop=True)
                df_full = sample_non_arc(df_full, flat.non_arc_data_percentage)

                arc_raw_count = int((df_full["prompt"].str.startswith("solve: ")).sum())
                budgets = compute_aug_budgets(flat, total_rows_raw=len(df_full), arc_rows_raw=arc_raw_count)

                if jax.process_index() == 0:
                    print(f"[BUDGETS] target_total={budgets.target_total} | base_budget={budgets.base_budget} (soft_cap={budgets.base_soft_cap}) | arc_aug_budget={budgets.arc_aug_budget} | gen_aug_budget={budgets.gen_aug_budget}")

                base_df = (df_full.sample(n=budgets.base_soft_cap, random_state=42).reset_index(drop=True)
                           if len(df_full) > budgets.base_soft_cap else df_full.copy())
                arc_base_df = base_df[base_df["prompt"].str.startswith("solve: ")].copy()

                new_arc_rows: List[Dict[str, str]] = []
                if flat.use_arc_augmentations and flat.arc_aug_apply_percentage > 0 and budgets.arc_aug_budget > 0 and not arc_base_df.empty:
                    _ensure_dir(flat.arc_aug_log_dir)
                    rng_arc = np.random.default_rng((run_seed ^ epoch ^ 0xA11CE) & 0xFFFFFFFF)
                    cand_idx = rng_arc.choice(len(arc_base_df), size=min(budgets.arc_aug_budget * 4, len(arc_base_df)), replace=True)
                    # collect method weights
                    methods, weights = [], []
                    if flat.geometric_color.get("enabled", False): methods.append("recolor");  weights.append(float(flat.geometric_color.get("weight", 1.0)))
                    if flat.order.get("enabled", False):           methods.append("order");    weights.append(float(flat.order.get("weight", 0.5)))
                    if flat.input_output_swap.get("enabled", False): methods.append("swap");  weights.append(float(flat.input_output_swap.get("weight", 0.2)))
                    if flat.combine.get("enabled", False):         methods.append("combine");  weights.append(float(flat.combine.get("weight", 0.3)))
                    if flat.mixup.get("enabled", False):           methods.append("mixup");    weights.append(float(flat.mixup.get("weight", 0.5)))
                    if flat.mixup_combine.get("enabled", False):   methods.append("mixup_combine"); weights.append(float(flat.mixup_combine.get("weight", 0.4)))
                    weights = np.array(weights, dtype=float); weights = weights / weights.sum() if weights.sum() > 0 else None

                    # ----------------------------- ARC augmentation logic -----------------------------
                    def _recolor_grid(g, shift):
                        return [[(int(v) + shift) % 10 for v in row] for row in g]

                    def _concat_h(g1, g2, sep_color=None):
                        H = max(len(g1), len(g2))
                        W1 = len(g1[0]) if g1 else 0
                        W2 = len(g2[0]) if g2 else 0
                        g1r = resize_grid(g1, H, W1) if len(g1) != H else g1
                        g2r = resize_grid(g2, H, W2) if len(g2) != H else g2
                        if sep_color is None:
                            return [r1 + r2 for r1, r2 in zip(g1r, g2r)]
                        else:
                            return [r1 + [sep_color] + r2 for r1, r2 in zip(g1r, g2r)]

                    def _concat_v(g1, g2, sep_color=None):
                        W = max(len(g1[0]) if g1 else 0, len(g2[0]) if g2 else 0)
                        H1 = len(g1); H2 = len(g2)
                        g1r = resize_grid(g1, H1, W) if (g1 and len(g1[0]) != W) else g1
                        g2r = resize_grid(g2, H2, W) if (g2 and len(g2[0]) != W) else g2
                        if sep_color is None:
                            return g1r + g2r
                        else:
                            return g1r + [[sep_color]*W] + g2r

                    def _overlay(g1, g2, mode="bernoulli", mix_ratio=0.8):
                        H = max(len(g1), len(g2))
                        W = max(len(g1[0]) if g1 else 0, len(g2[0]) if g2 else 0)
                        A = resize_grid(g1, H, W) if (len(g1)!=H or len(g1[0])!=W) else g1
                        B = resize_grid(g2, H, W) if (len(g2)!=H or len(g2[0])!=W) else g2
                        out = []
                        for r in range(H):
                            row = []
                            for c in range(W):
                                if mode == "max":
                                    row.append(max(A[r][c], B[r][c]))
                                else:
                                    row.append(A[r][c] if random.random() < mix_ratio else B[r][c])
                            out.append(row)
                        return out

                    def _shuffle_train_order(task):
                        task = copy.deepcopy(task)
                        random.shuffle(task["train"])
                        return task

                    def _swap_train_pairs_io(task, p=0.3):
                        task = copy.deepcopy(task)
                        for ex in task["train"]:
                            if random.random() < p:
                                ex["input"], ex["output"] = ex["output"], ex["input"]
                        return task

                    def _apply_color_shift_task(task, inc=1):
                        task = copy.deepcopy(task)
                        for ex in task["train"]:
                            ex["input"]  = _recolor_grid(ex["input"], inc)
                            ex["output"] = _recolor_grid(ex["output"], inc)
                        task["test"][0]["input"]  = _recolor_grid(task["test"][0]["input"], inc)
                        task["test"][0]["output"] = _recolor_grid(task["test"][0]["output"], inc)
                        return task

                    def _combine_two_tasks(t1, t2, method="horizontal", sep_color=None, augment_train_pairs=True):
                        t1 = copy.deepcopy(t1); t2 = copy.deepcopy(t2)
                        out = {"train": [], "test": [ {"input": None, "output": None} ]}
                        # combine train pairs (zip to min length)
                        T = min(len(t1["train"]), len(t2["train"])) if augment_train_pairs else 0
                        for i in range(T):
                            a, b = t1["train"][i], t2["train"][i]
                            if method in ("horizontal", "color_separator_horizontal"):
                                ic = _concat_h(a["input"], b["input"], sep_color if "separator" in method else None)
                                oc = _concat_h(a["output"], b["output"], sep_color if "separator" in method else None)
                            else:
                                ic = _concat_v(a["input"], b["input"], sep_color if "separator" in method else None)
                                oc = _concat_v(a["output"], b["output"], sep_color if "separator" in method else None)
                            out["train"].append({"input": ic, "output": oc})
                        # if no train pairs combined, keep t1's train as-is to preserve prompt structure
                        if not out["train"]:
                            out["train"] = copy.deepcopy(t1["train"])
                        # combine test
                        a, b = t1["test"][0], t2["test"][0]
                        if method in ("horizontal", "color_separator_horizontal"):
                            out["test"][0]["input"]  = _concat_h(a["input"],  b["input"],  sep_color if "separator" in method else None)
                            out["test"][0]["output"] = _concat_h(a["output"], b["output"], sep_color if "separator" in method else None)
                        else:
                            out["test"][0]["input"]  = _concat_v(a["input"],  b["input"],  sep_color if "separator" in method else None)
                            out["test"][0]["output"] = _concat_v(a["output"], b["output"], sep_color if "separator" in method else None)
                        return out

                    def _mixup_two_tasks(t1, t2, overlay_mode="bernoulli", mix_ratio=0.8, color_shift_increment=1):
                        t1 = copy.deepcopy(t1); t2 = _apply_color_shift_task(copy.deepcopy(t2), color_shift_increment)
                        out = {"train": [], "test": [ {"input": None, "output": None} ]}
                        T = min(len(t1["train"]), len(t2["train"]))
                        for i in range(T):
                            a, b = t1["train"][i], t2["train"][i]
                            ic = _overlay(a["input"],  b["input"],  mode=overlay_mode, mix_ratio=mix_ratio)
                            oc = _overlay(a["output"], b["output"], mode=overlay_mode, mix_ratio=mix_ratio)
                            out["train"].append({"input": ic, "output": oc})
                        if not out["train"]:
                            out["train"] = copy.deepcopy(t1["train"])
                        a, b = t1["test"][0], t2["test"][0]
                        out["test"][0]["input"]  = _overlay(a["input"],  b["input"],  mode=overlay_mode, mix_ratio=mix_ratio)
                        out["test"][0]["output"] = _overlay(a["output"], b["output"], mode=overlay_mode, mix_ratio=mix_ratio)
                        return out

                    for i in cand_idx:
                        if len(new_arc_rows) >= budgets.arc_aug_budget:
                            break
                        base_row = arc_base_df.iloc[int(i)]
                        task = prompt_to_arc_task(base_row["prompt"], base_row["correct_answer"])
                        if not task:
                            continue

                        method = rng_arc.choice(methods, p=weights) if weights is not None else random.choice(methods)
                        aug_task = None

                        try:
                            if method == "recolor":
                                inc = int(flat.mixup.get("color_shift_increment", 1))
                                aug_task = _apply_color_shift_task(task, inc=max(1, inc))
                            elif method == "order":
                                aug_task = _shuffle_train_order(task)
                            elif method == "swap":
                                p = float(flat.input_output_swap.get("swap_probability", 0.3))
                                aug_task = _swap_train_pairs_io(task, p=max(0.0, min(1.0, p)))
                            elif method in ("combine", "mixup", "mixup_combine"):
                                # pick a partner task
                                j = int(rng_arc.integers(0, len(arc_base_df)))
                                if j == int(i) and len(arc_base_df) > 1:
                                    j = (j + 1) % len(arc_base_df)
                                partner = prompt_to_arc_task(arc_base_df.iloc[j]["prompt"], arc_base_df.iloc[j]["correct_answer"])
                                if not partner:
                                    continue
                                if method == "combine":
                                    meths = ["horizontal", "vertical", "color_separator_horizontal", "color_separator_vertical"]
                                    m = random.choice(meths)
                                    sep = int(flat.combine.get("separator_color", 9)) if "color_separator" in m else None
                                    aug_task = _combine_two_tasks(task, partner, method=m, sep_color=sep,
                                                                  augment_train_pairs=bool(flat.combine.get("augment_train_pairs", True)))
                                else:
                                    # mixup & mixup_combine behave the same here
                                    aug_task = _mixup_two_tasks(task, partner,
                                                                overlay_mode=str(flat.mixup.get("overlay_mode","bernoulli")),
                                                                mix_ratio=float(flat.mixup.get("mix_ratio",0.8)),
                                                                color_shift_increment=int(flat.mixup.get("color_shift_increment",1)))
                            else:
                                continue

                            packed = package_augmented_task_for_dataset(aug_task, answer_with_prefix=False) if aug_task else None
                            if packed:
                                new_arc_rows.append(packed)
                        except Exception:
                            # skip on any failure; keep going
                            continue
                    # -------------------------------------------------------------------------------
                
                all_gen_aug_rows: List[Dict[str, str]] = []
                # ------------------------ General (non-ARC-specific) augmentations ------------------------
                gen_budget = int(budgets.gen_aug_budget)

                def _rev_words(s: str) -> str:
                    toks = s.split()
                    toks.reverse()
                    return " ".join(toks)

                def _rev_chars(s: str) -> str:
                    return s[::-1]

                if gen_budget > 0 and not base_df.empty:
                    rng_gen = np.random.default_rng((run_seed ^ epoch ^ 0xBADA55) & 0xFFFFFFFF)
                    order = rng_gen.permutation(len(base_df))
                    for idx in order:
                        if len(all_gen_aug_rows) >= gen_budget:
                            break
                        row = base_df.iloc[int(idx)]
                        prompt = str(row["prompt"]); answer = str(row["correct_answer"])

                        # 1) Span masking (Q&A style) -> multiple variants per item
                        if flat.apply_span_masking and random.random() < float(flat.span_masking_apply_percentage):
                            m = mask_span(
                                {"prompt": prompt, "correct_answer": answer},
                                include_answer_p=float(flat.span_masking_include_answer_percent),
                                min_p=float(flat.span_masking_min_percent),
                                max_p=float(flat.span_masking_max_percent),
                                preprompt_len=int(flat.span_masking_preprompt_length),
                                sequential_parts_split=int(flat.sequential_parts_split or 0),
                                num_variants=int(max(1, flat.span_masking_augmentation_count)),
                            ) or []
                            for ex in m:
                                if len(all_gen_aug_rows) >= gen_budget: break
                                ex["is_refine"] = 0
                                all_gen_aug_rows.append(ex)

                        if len(all_gen_aug_rows) >= gen_budget:
                            break

                        # 2) Prompt/answer/both reversal
                        if random.random() < float(flat.prompt_reversal_percentage):
                            ex = {"prompt": _rev_words(prompt), "correct_answer": answer, "is_refine": 0}
                            all_gen_aug_rows.append(ex)
                        if len(all_gen_aug_rows) >= gen_budget: break

                        if bool(flat.apply_answer_reversal) and random.random() < float(flat.answer_reversal_percentage):
                            ex = {"prompt": prompt, "correct_answer": _rev_chars(answer), "is_refine": 0}
                            all_gen_aug_rows.append(ex)
                        if len(all_gen_aug_rows) >= gen_budget: break

                        if random.random() < float(flat.both_reversal_percentage):
                            ex = {"prompt": _rev_words(prompt), "correct_answer": _rev_chars(answer), "is_refine": 0}
                            all_gen_aug_rows.append(ex)
                        if len(all_gen_aug_rows) >= gen_budget: break

                        # 3) T5-style span corruption (only if configured)
                        if float(flat.span_corruption_probability) > 0.0 and random.random() < float(flat.span_corruption_augmentation_probability):
                            corrupted, target = span_corrupt_text(prompt, tokenizer, int(flat.span_corruption_mean_length), float(flat.span_corruption_probability))
                            if valid_t5_target(target):
                                ex = {"prompt": corrupted, "correct_answer": target, "is_refine": 0}
                                all_gen_aug_rows.append(ex)

                # --- Build refine training rows (Mode-A masked-draft & Mode-B grid-state) ---
                # These are appended into the general augmentation pool (do NOT retro-adjust budgets here; lightweight approach).
                refine_rows: List[Dict[str, str]] = []
                if flat.refine_enabled and flat.refine_train_prob > 0.0:
                    cand_df = arc_base_df if flat.refine_arc_only else base_df
                    if not cand_df.empty:
                        target_ref = int(round(len(base_df) * float(flat.refine_train_prob)))
                        # Epoch progress (0..1) for mask / prompt schedules
                        total_epochs = max(1, flat.train_epochs)
                        progress = (epoch % total_epochs) / float(max(1, total_epochs - 1))
                        # Seed separate from shuffle_seed (which is defined after df composition); derive from run_seed/epoch/pid
                        refine_seed = (run_seed ^ (epoch * 0xABCDEF) ^ jax.process_index()) & 0xFFFFFFFF
                        rng_np = np.random.default_rng(refine_seed)
                        pick_size = max(1, min(target_ref * 2, len(cand_df)))  # oversample a bit; early break will cap
                        pick_idx = rng_np.choice(len(cand_df), size=pick_size, replace=True)
                        for i in pick_idx:
                            row = cand_df.iloc[int(i)]
                            raw_prompt = str(row["prompt"])
                            ans = str(row["correct_answer"])

                            # Optional prompt masking (independent from draft masking)
                            pm_frac = _sample_prompt_mask_frac(flat, progress) if flat.prompt_mask_enable else 0.0
                            masked_prompt = (
                                mask_prompt_text(
                                    raw_prompt,
                                    frac=pm_frac,
                                    guard_digits=flat.prompt_mask_guard_digits,
                                    marker_guard_regex=flat.prompt_mask_marker_guard,
                                ) if pm_frac > 0.0 else raw_prompt
                            )

                            # Decide Mode-B vs Mode-A
                            use_mode_b = (
                                flat.mode_b_enable and
                                raw_prompt.startswith("solve: ") and
                                (random.random() < float(flat.mode_b_fraction))
                            )

                            if use_mode_b:
                                ex = build_gridstate_example({"prompt": raw_prompt, "correct_answer": ans}, flat,
                                                             base_prompt_text=masked_prompt)
                                if ex:
                                    refine_rows.append(ex)
                            else:
                                mfrac = _sample_mask_frac(flat, progress)
                                ex = build_refine_example({"prompt": raw_prompt, "correct_answer": ans},
                                                          tokenizer, draft=None, mask_frac=mfrac,
                                                          flat=flat, prompt_text=masked_prompt)
                                refine_rows.append(ex)

                            if len(refine_rows) >= target_ref:
                                break

                if refine_rows:
                    all_gen_aug_rows.extend(refine_rows)
                
                # Compose dataset by budgets
                base_take = min(len(base_df), budgets.base_budget)
                if len(base_df) > base_take: base_df = base_df.sample(n=base_take, random_state=42).reset_index(drop=True)
                arc_aug_df = pd.DataFrame(new_arc_rows) if new_arc_rows else base_df.iloc[0:0]
                gen_aug_df = pd.DataFrame(all_gen_aug_rows) if all_gen_aug_rows else base_df.iloc[0:0]
                df = pd.concat([base_df, gen_aug_df, arc_aug_df], ignore_index=True)
                df["is_refine"] = df.get("is_refine", 0)
                df["is_refine"] = df["is_refine"].fillna(0).astype(int)
                
                if jax.process_index() == 0:
                    refine_frac_final = float(df["is_refine"].mean()) if len(df) else 0.0
                    print(f"[AUG SUMMARY] Final dataset: {len(df)} rows. Refine fraction: {refine_frac_final:.3f}")
                
                df = filter_max_tokens(df, tokenizer, flat.max_prompt_tokens, flat.max_answer_tokens, skip_tokenization=flat.is_tokenized)
                if flat.samples_per_epoch is not None and len(df) > flat.samples_per_epoch:
                    df = df.sample(n=flat.samples_per_epoch, random_state=42).reset_index(drop=True)
            else:
                df = df_full

            # --- Enforce identical steps across all hosts ---
            per_host_rows_target = int(flat.samples_per_epoch)
            if per_host_rows_target <= 0:
                raise ValueError("data.samples_per_epoch must be a positive integer")

            # Round down to whole batches
            steps_per_epoch = max(1, per_host_rows_target // per_host_batch)
            rows_needed = steps_per_epoch * per_host_batch
            shuffle_seed = (run_seed ^ (epoch * 0x9E3779B1) ^ jax.process_index()) & 0xFFFFFFFF

            # Deterministically trim or pad to rows_needed
            df = _fix_rows_exact(df, target_rows=rows_needed, seed=shuffle_seed)

            loader = streaming_loader(
                df=df, tokenizer_inp=tokenizer_inp, tokenizer_out=tokenizer, config=flat,
                decoder_start_id=model.config.decoder_start_token_id, pad_id=model.config.pad_token_id,
                batch_size=per_host_batch, shuffle=flat.shuffle_training_data, seed=shuffle_seed,
            )
            log_phase(f"Built streaming loader (steps_per_epoch={steps_per_epoch}, rows={len(df)})")

            pbar = tqdm(range(steps_per_epoch), desc=f"Host {jax.process_index()} • file {file_no} • rep {rep}/{flat.corpus_repeats-1}", leave=False)
            for step in pbar:
                batch_np = next(loader)
                batch = shard(batch_np)
                state, loss_val = p_train_step(state, batch)

                if step % flat.logging_steps == 0:
                    estats = p_eval_step(state, batch)
                    s = jax.device_get(unreplicate(estats))

                    host_step = int(jax.device_get(unreplicate(state.step)))
                    lr_val    = float(jax.device_get(lr_sched(jnp.asarray(host_step))))
                    loss      = float(jax.device_get(unreplicate(loss_val)))

                    # Base vs Refine metrics
                    bA = float(s["base_acc"]);   rA = float(s["refine_acc"])
                    bL = float(s["base_loss"]);  rL = float(s["refine_loss"])
                    rF = float(s["refine_frac"])   # fraction of refine examples in this batch
                    post = {
                        "lr": f"{lr_val:.6f}",
                        "L":  f"{loss:.4f}",
                        "A":  f"{s['acc']*100:.1f}%",
                        "rF": f"{rF*100:.0f}%",
                    }
                    if rF > 1e-6:
                        rP_pp  = (rA - bA) * 100.0  # percent-point gain (refine - base)
                        post.update({
                            "rA": f"{rA*100:.1f}%",
                            "rL": f"{rL:.4f}",
                            "rP": f"{rP_pp:+.1f}pp",
                        })
                    else:
                        post.update({"rA": "—", "rL": "—", "rP": "—"})
                    pbar.set_postfix(**post)

                    if csv_writer is not None:
                        try:
                            rP_pp = (rA - bA) * 100.0 if rF > 1e-6 else 0.0
                            csv_writer.writerow([
                                time.strftime("%Y-%m-%dT%H:%M:%S"),
                                rep, epoch, file_no, n_files, jax.process_index(),
                                host_step, step, steps_per_epoch,
                                f"{lr_val:.8f}",
                                int(s["tokens"]),
                                f"{float(s['loss']):.6f}",
                                f"{float(s['acc']):.6f}",
                                f"{float(s['refine_loss']):.6f}",
                                f"{float(s['base_loss']):.6f}",
                                f"{float(s['refine_acc']):.6f}",
                                f"{float(s['base_acc']):.6f}",
                                f"{float(s['refine_frac']):.6f}",
                                f"{rP_pp:.3f}",
                            ])
                            if csv_fh: csv_fh.flush()
                        except Exception as e:
                            if jax.process_index() == 0:
                                print(f"[CSV LOG] write failed: {e}")

                if step > 0 and step % flat.save_steps == 0:
                    # Removed process index gating per user request; every host saves.
                    params = jax.device_get(jtu.tree_map(lambda x: x[0], state.params))
                    model.save_pretrained(flat.output_dir, params=params)
                    tokenizer.save_pretrained(flat.output_dir)

            # Final save at end of loop (no process gating)
            params = jax.device_get(jtu.tree_map(lambda x: x[0], state.params))
            model.save_pretrained(flat.output_dir, params=params)
            tokenizer.save_pretrained(flat.output_dir)
            
            if csv_fh is not None:
                try: csv_fh.close()
                except Exception: pass
            log_phase("Epoch finished & checkpointed")

            # --- RUN EVALUATION ---
            if flat.eval_enabled and (epoch + 1) >= flat.eval_start_epoch and ((epoch + 1 - flat.eval_start_epoch) % max(1, flat.eval_every_n_epochs) == 0):
                if jax.process_index() == 0:
                    print("[EVAL] Starting evaluation...")
                run_eval(model, state, tokenizer, tokenizer_inp, flat, rep=rep, epoch=epoch)
                # --- AGGREGATE RESULTS ON HOST 0 ---
                if flat.eval_shard_across_hosts and jax.process_count() > 1:
                    aggregate_eval_summaries(flat, rep=rep, epoch=epoch, wait_for_hosts=True)

            rng, data_rng = jax.random.split(rng)
            try: del df, loader, pbar
            except Exception: pass
            gc.collect()
            try: jax.clear_caches()
            except Exception: pass

if __name__ == "__main__":
    main()

# # Master Hydra config, split into logical groups.
# defaults:
#   - _self_

# data:
#   train_file_prefix: "training_datasets_prepared/resampled/sample_300000_items_"
#   max_prompt_tokens: 3400
#   max_answer_tokens: 1800
#   samples_per_epoch: 350000
#   is_tokenized: false
#   extra_datasets:
#     - filename: "./training_datasets_extra/reasoning_gym_300k.csv.gz"
#       percentage: 0.006
#     - filename: "synthetic_arc_dataset_20250717_191745_training_data_first_27_2k_ea.csv.gz"
#       percentage: 0.008
#     - filename: "./training_datasets_extra/train_human_soc_output_span_masked.csv.gz"
#       percentage: 0.002

# model:
#   model_name_or_path: "./code_large"
#   use_fast_tokenizer: true
#   bfloat16: false
#   gradient_checkpointing: true
#   tokenizer_dropout_enabled: true
#   tokenizer_dropout_rate: 0.15
#   use_auth_token: false
#   cache_dir:

# train:
#   output_dir: "./code_large"
#   learning_rate: 4e-6
#   weight_decay: 0.01
#   label_smoothing_factor: 0.05
#   train_batch_size_per_device: 2
#   train_epochs: 192
#   corpus_repeats: 50
#   warmup_steps: 0
#   logging_steps: 100
#   save_steps: 1000
#   reset_lr_each_epoch: true
#   shuffle_training_data: true
#   random_dataset_order: true
#   current_epoch: 0
#   seed: 42

# mix:
#   non_arc_data_percentage: 0.25

# aug:
#   apply_span_masking: true
#   span_masking_apply_percentage: 0.05
#   span_masking_augmentation_count: 10
#   span_masking_min_percent: 0.01
#   span_masking_max_percent: 0.15
#   span_masking_include_answer_percent: 0.4
#   span_masking_preprompt_length: 0
#   sequential_parts_split: 0

#   prompt_reversal_percentage: 0.01
#   answer_reversal_percentage: 0.01
#   both_reversal_percentage: 0.01
#   apply_answer_reversal: true
#   answer_reversal_percent: 0.1

#   span_corruption_probability: 0.15
#   span_corruption_mean_length: 3
#   span_corruption_augmentation_probability: 0.1

#   # --- ARC-Specific Augmentations ---
#   use_arc_augmentations: true
#   arc_aug_apply_percentage: 0.05      # Percentage of ARC items to select for augmentation
#   arc_augs_per_item: 2                # Number of new examples to generate for each selected ARC item

#   geometric_color:
#     enabled: false
#     weight: 1.0

#   order:
#     enabled: false
#     weight: 0.5

#   mixup:
#     enabled: true
#     weight: 0.5
#     overlay_mode: bernoulli # bernoulli | replace_nonzero | add_mod
#     mix_ratio: 0.5
#     color_shift_increment: 1

#   input_output_swap:
#     enabled: true
#     weight: 0.2
#     swap_probability: 0.3

#   combine:
#     enabled: true
#     weight: 0.3
#     max_tasks_to_combine: 3
#     augment_train_pairs: true
#     methods: [horizontal, vertical, color_separator_horizontal, color_separator_vertical, grid_2x2]
#     separator_color: 9

#   mixup_combine:
#     enabled: false
#     weight: 0.4
#     max_tasks_to_combine: 2
#     augment_train_pairs: true
#     methods: [horizontal, vertical, color_separator_horizontal, color_separator_vertical]
#     separator_color: 9

#   # --- ARC augmentation logging controls ---
#   arc_aug_log_count: 50         # Set to 0 to disable all logging
#   arc_aug_log_dir: "./arc_aug_logs" # Directory to save logs
#   arc_aug_log_html: true        # Enable/disable the visual HTML report

#   # --- NEW: budget-aware augmentation goals ---
#   target_aug_fraction: null     # e.g., 0.35 to aim for ~35% augmented samples; null = auto
#   budget_slack_fraction: 0.15   # Over-sample base by +15% to absorb filtering/drops

# refine:
#   enabled: true
#   train_prob: 0.8
#   iterative_steps: 5
#   mask_frac_start: 0.70
#   mask_frac_end: 0.10
#   mask_mode: random_uniform
#   arc_only: false
#   no_mask_percent: 0.25
#   add_confidence_masks: true

#   paired_enable: true
#   paired_fraction: 0.40
#   paired_decay: linear

#   infer_min_steps: 2
#   infer_max_steps: 5
#   stop_if_stable_for: 2

#   mode_b_enable: true
#   mode_b_fraction: 0.40
#   mode_b_init: mixed
#   mode_b_random_corrupt_min: 0.30
#   mode_b_random_corrupt_max: 0.70
#   mode_b_zero_start_prob: 0.05

#   prompt_mask_enable: true
#   prompt_mask_mode: random_uniform
#   prompt_mask_frac_start: 0.05
#   prompt_mask_frac_end: 0.20
#   prompt_mask_guard_digits: true
#   prompt_mask_marker_guard: "^(solve:|train|test|input\\d+|output\\d+|tinput\\d+|toutput\\d+|[.,])$"

# # ================================================= #
# # NEW EVALUATION CONFIGURATION                      #
# # ================================================= #
# eval:
#   enabled: true
#   only: false              # Set true to skip training and just evaluate
#   datasets:
#     - "eval_arc_1_5_100_easy.csv"
#     - "eval_arc_test_dataset_solve_prefix.csv.gz"
#     - "eval_arc_agi_2.csv"
#     # You can also just put a string path (name will be derived from filename)
#     # - "./eval_data/custom_eval.csv"

#   # execution / sharding
#   batch_size_per_device: 6      # Generation batches per device per host
#   shard_across_hosts: true      # Must be true for --worker=all
#   start_epoch: 0                # Start evaluating after this epoch (0-indexed)
#   every_n_epochs: 1             # Frequency of evaluation
#   limit_per_dataset: null         # e.g., 10 for a quick smoke test, null for full dataset
#   output_dir: ${train.output_dir}/eval # Outputs to a subdir of the model checkpoint dir
#   write_predictions: true

#   # generation params
#   max_new_tokens: 800
#   num_beams: 1
#   do_sample: false
#   temperature: 1.0
#   top_p: 1.0
#   top_k: 0
#   repetition_penalty: 1.0

#   # refine controller (reuses your training defaults via interpolation)
#   # refine_min_steps: ${refine.infer_min_steps}
#   # refine_max_steps: ${refine.infer_max_steps}
#   # refine_stable_for: ${refine.stop_if_stable_for}
#   refine_min_steps: 2
#   refine_max_steps: 5
#   refine_stable_for: 2
#   # Mode-B seed policy at eval time
#   mode_b_init: mixed        # zero_shot | from_test_input | zeros | random