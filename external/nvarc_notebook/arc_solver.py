from unsloth import FastLanguageModel, UnslothTrainingArguments, UnslothTrainer
from arc_loader import ArcDataset, QwenFormatter

import gc
import hashlib
import os
import io
import json
import re
import sys
import time
import torch
import numpy as np
from tqdm import tqdm
from datasets import Dataset
from collections import defaultdict
from functools import partial

from typing import Any, Union
from transformers import DataCollatorForLanguageModeling, TrainerCallback

import logging
from contextlib import redirect_stdout, redirect_stderr, suppress

from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict

import bz2
import pickle

print = partial(print, flush=True)

logging.disable(logging.WARNING)

ARC_VOCAB = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "Ċ": 10,
    "<|im_end|>": 15,
}

ARC_TOKENS = list(ARC_VOCAB.values())
USER_TOKEN_ID = 11
ASSISTANT_TOKEN_ID = 12
PAD_ID = 13
EOS_ID = 15


def configure_arc_token_ids(tokenizer):
    def single_token(text):
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) != 1:
            raise RuntimeError(f"ARC token {text!r} encoded to {token_ids}, expected one token.")
        return int(token_ids[0])

    arc_vocab = {str(digit): single_token(str(digit)) for digit in range(10)}
    arc_vocab["Ċ"] = single_token("\n")
    arc_vocab["<|im_end|>"] = single_token("<|im_end|>")

    global ARC_VOCAB, ARC_TOKENS, PAD_ID, EOS_ID
    ARC_VOCAB = arc_vocab
    ARC_TOKENS = list(arc_vocab.values())
    EOS_ID = int(arc_vocab["<|im_end|>"])

    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None)
    PAD_ID = int(pad_token_id) if pad_token_id is not None else EOS_ID

    print(
        "[NVARC notebook] configured ARC token ids: "
        f"digits={[arc_vocab[str(digit)] for digit in range(10)]}, "
        f"newline={arc_vocab['Ċ']}, im_end={arc_vocab['<|im_end|>']}, pad={PAD_ID}",
        flush=True,
    )


def _parse_cuda_arch_sms(supported_arches: set[str]) -> list[int]:
    sms = []
    for arch in supported_arches:
        if not isinstance(arch, str) or not arch.startswith("sm_"):
            continue
        suffix = arch.split("_", 1)[1]
        if suffix.isdigit():
            sms.append(int(suffix))
    return sorted(set(sms))


def _strict_cuda_arch_check_enabled() -> bool:
    return os.getenv("NVARC_STRICT_CUDA_ARCH_CHECK", "").strip().lower() in {
        "1",
        "true",
        "t",
        "yes",
        "y",
        "on",
    }


def _validate_cuda_runtime_arch(device_name: str, capability: tuple[int, int], supported_arches: set[str]) -> None:
    if not supported_arches:
        return
    capability_tag = f"sm_{capability[0]}{capability[1]}"
    if capability_tag in supported_arches:
        return

    supported_sms = _parse_cuda_arch_sms(supported_arches)
    strict = _strict_cuda_arch_check_enabled()
    if strict or not supported_sms:
        raise RuntimeError(
            f"PyTorch CUDA runtime does not list exact support for {device_name} ({capability_tag}). "
            f"Supported arches: {sorted(supported_arches)}"
        )

    device_sm = int(capability[0]) * 10 + int(capability[1])
    min_supported = supported_sms[0]
    if device_sm < min_supported:
        raise RuntimeError(
            f"PyTorch CUDA runtime does not support {device_name} ({capability_tag}). "
            f"Supported arches: {sorted(supported_arches)}"
        )

    print(
        f"[NVARC notebook] warning: PyTorch arch list does not include exact {capability_tag} for {device_name}; "
        f"continuing because the device is within the supported CUDA generation range. "
        "Set NVARC_STRICT_CUDA_ARCH_CHECK=1 to enforce exact arch matching.",
        flush=True,
    )


class UnslothFixedTrainer(UnslothTrainer):

    # Issue https://github.com/unslothai/unsloth/issues/2435

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Fixed compute_loss that handles Unsloth's view tensor issue"""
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
        # 🔧 KEY FIX: Clone the loss tensor before in-place operations
        if hasattr(loss, "clone"):
            loss = loss.clone()  # Converts view tensor to independent tensor
        # Now safe for DDP gradient scaling
        if self.accelerator.num_processes > 1:
            loss = loss * self.accelerator.num_processes
        return (loss, outputs) if return_outputs else loss


def build_loss_trainer(loss_mode):
    normalized = str(loss_mode or "standard").strip().lower()
    if normalized != "selective":
        return UnslothFixedTrainer

    class SelectiveUnslothFixedTrainer(UnslothFixedTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.get("labels")
            if labels is None:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            if int(labels.shape[0]) != 1:
                raise RuntimeError("Selective NVARC loss requires per-device train batch size 1.")
            label_positions = torch.nonzero(labels[0] != -100, as_tuple=False).flatten()
            label_positions = label_positions[label_positions > 0]
            if int(label_positions.numel()) <= 0:
                raise RuntimeError("Selective NVARC loss found no supervised assistant positions.")
            model_inputs = {key: value for key, value in inputs.items() if key != "labels"}
            logit_positions = label_positions - 1
            targets = labels[0, label_positions].contiguous()
            outputs = model(**model_inputs, logits_to_keep=logit_positions)
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
            loss = torch.nn.functional.cross_entropy(logits[0].float(), targets, reduction="mean")
            if hasattr(loss, "clone"):
                loss = loss.clone()
            if self.accelerator.num_processes > 1:
                loss = loss * self.accelerator.num_processes
            if return_outputs:
                if isinstance(outputs, dict):
                    outputs["loss"] = loss
                else:
                    outputs.loss = loss
                return loss, outputs
            return loss

    return SelectiveUnslothFixedTrainer


class RankProgressCallback(TrainerCallback):
    def __init__(self, rank, label, every_steps=20):
        self.rank = int(rank)
        self.label = str(label)
        self.every_steps = max(1, int(every_steps))
        self._last_step = -1

    def on_step_end(self, args, state, control, **kwargs):
        step = int(getattr(state, "global_step", 0) or 0)
        max_steps = int(getattr(state, "max_steps", 0) or 0)
        if step <= 0 or step == self._last_step:
            return control
        if step % self.every_steps == 0 or (max_steps > 0 and step >= max_steps):
            sys.__stdout__.write(
                f"[Rank {self.rank}] training progress {self.label}: step {step}"
                + (f"/{max_steps}" if max_steps > 0 else "")
                + "\n"
            )
            sys.__stdout__.flush()
            self._last_step = step
        return control


def _as_tokenizer(tokenizer):
    return getattr(tokenizer, "tokenizer", tokenizer)


class QwenDataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):

    def __init__(self, tokenizer, mlm=False):
        tokenizer = _as_tokenizer(tokenizer)
        super().__init__(tokenizer=tokenizer, mlm=mlm)
        self.assistant_prefix = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        if not self.assistant_prefix or not self.im_end:
            raise RuntimeError("Could not resolve Qwen assistant or im_end token sequences.")

    @staticmethod
    def _find_subsequence(tokens: list[int], pattern: list[int], start: int = 0) -> int:
        limit = len(tokens) - len(pattern) + 1
        for idx in range(start, max(limit, start)):
            if tokens[idx:idx+len(pattern)] == pattern:
                return idx
        return -1

    def torch_call(self, examples: list[Union[list[int], Any, dict[str, Any]]]) -> dict[str, Any]:
        batch = super().torch_call(examples)
        batch["labels"][:, :] = -100
        for i in range(len(examples)):
            input_ids = batch["input_ids"][i].tolist()
            pos = 0
            kept_tokens = 0
            while True:
                start = self._find_subsequence(input_ids, self.assistant_prefix, pos)
                if start < 0:
                    break
                content_start = start + len(self.assistant_prefix)
                end = self._find_subsequence(input_ids, self.im_end, content_start)
                if end < 0:
                    break
                content_end = end + len(self.im_end)
                batch["labels"][i, content_start:content_end] = batch["input_ids"][i, content_start:content_end]
                kept_tokens += content_end - content_start
                pos = content_end
            if kept_tokens == 0:
                raise RuntimeError("No assistant completion tokens found in NVARC training example.")
        return batch


def _module_device(module):
    if module is None:
        return None
    modules_to_save = getattr(module, "modules_to_save", None)
    if modules_to_save is not None:
        active = list(getattr(module, "active_adapters", []) or [])
        extra_keys = []
        with suppress(Exception):
            extra_keys = list(modules_to_save.keys())
        ordered_keys = active + [key for key in extra_keys if key not in active]
        for key in ordered_keys:
            with suppress(Exception):
                child = modules_to_save[key]
                device = _module_device(child)
                if device is not None:
                    return device
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor):
        return weight.device
    with suppress(Exception):
        for param in module.parameters(recurse=True):
            return param.device
    with suppress(Exception):
        for buffer in module.buffers(recurse=True):
            return buffer.device
    return None


def _iter_model_candidates(model):
    queue = [model]
    seen = set()
    while queue:
        candidate = queue.pop(0)
        if candidate is None:
            continue
        marker = id(candidate)
        if marker in seen:
            continue
        seen.add(marker)
        yield candidate
        queue.append(getattr(candidate, "model", None))
        queue.append(getattr(candidate, "base_model", None))
        queue.append(getattr(candidate, "embed_tokens", None))
        getter = getattr(candidate, "get_input_embeddings", None)
        if callable(getter):
            with suppress(Exception):
                queue.append(getter())


def _resolve_input_embeddings_module(model):
    fallback = None
    for candidate in _iter_model_candidates(model):
        module = None
        if getattr(candidate, "weight", None) is not None or getattr(candidate, "modules_to_save", None) is not None:
            module = candidate
        elif getattr(candidate, "embed_tokens", None) is not None:
            module = getattr(candidate, "embed_tokens")
        if module is None:
            continue
        device = _module_device(module)
        if device is None:
            continue
        if device.type != "cpu":
            return module
        if fallback is None:
            fallback = module
    return fallback


def _resolve_input_device(model):
    fallback = None
    with suppress(Exception):
        for param in model.parameters():
            if fallback is None:
                fallback = param.device
            if param.device.type != "cpu":
                return param.device
    with suppress(Exception):
        for buffer in model.buffers():
            if fallback is None:
                fallback = buffer.device
            if buffer.device.type != "cpu":
                return buffer.device
    module = _resolve_input_embeddings_module(model)
    device = _module_device(module)
    if device is not None:
        return device
    if fallback is not None:
        return fallback
    raw_device = getattr(model, "device", None)
    if isinstance(raw_device, torch.device):
        return raw_device
    with suppress(Exception):
        if raw_device is not None:
            return torch.device(str(raw_device))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _forward_with_token_inputs(model, input_ids, *, position_ids=None, past_key_values=None, use_cache=True):
    runtime_device = _resolve_input_device(model)
    kwargs = {
        "input_ids": input_ids.to(runtime_device),
        "return_dict": True,
        "use_cache": use_cache,
    }
    if past_key_values is not None:
        kwargs["past_key_values"] = past_key_values
    if position_ids is not None:
        kwargs["position_ids"] = position_ids.to(runtime_device)
    return model(**kwargs)


def turbo_dfs(model, logits, max_new_tokens, max_score, scores, pos, cache, start_time, end_time) -> dict:

    n = logits.size(0)

    nll = torch.tensor(scores, dtype=torch.float32).view(n, 1) - logits.float().cpu().log_softmax(-1)

    suffixes = defaultdict(list)

    candidates = dict()

    for i in range(n):
        candidates[i] = []
        for t in ARC_TOKENS:
            score = nll[i, t].item()
            if score < max_score:
                if t == EOS_ID:
                    suffixes[i].append((score, [t]))
                elif max_new_tokens > 1:
                    candidates[i].append((score, t))

    for i in range(n):
        candidates[i] = sorted(candidates[i], key=lambda x:x[0]) #[:5]
    
    while time.time() - start_time < 540 and time.time() < end_time:

        batch_tokens = []
        batch_scores = []
        num_alive_beams = 0

        for i in range(n):
            if len(candidates[i]) == 0:
                batch_tokens.append(PAD_ID)
                batch_scores.append(1000)
            else:
                score, t = candidates[i].pop(0)
                batch_tokens.append(t)
                batch_scores.append(score)
                num_alive_beams += 1

        if num_alive_beams == 0:
            break

        input_device = _resolve_input_device(model)
        outputs = _forward_with_token_inputs(
            model,
            torch.tensor(batch_tokens, device=input_device, dtype=torch.long).view(-1, 1),
            position_ids=torch.full((n, 1), pos, device=input_device),
            past_key_values=cache,
            use_cache=True,
        )

        next_suffixes = turbo_dfs(
            model,
            logits=outputs.logits[:, -1],
            max_new_tokens=max_new_tokens-1,
            max_score=max_score,
            scores=batch_scores,
            pos=pos+1,
            cache=outputs.past_key_values,
            start_time=start_time,
            end_time=end_time,
        )

        for batch_id, beams in next_suffixes.items():
            for score, suffix_tokens in beams:
                suffix_tokens.insert(0, batch_tokens[batch_id])
                suffixes[batch_id].append((score, suffix_tokens))

    return suffixes


def _is_oom_like(exc):
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _inference_turbo_dfs_group(model, group_batch_ids, group_tokens, max_new_tokens, max_score, end_time):
    try:
        input_device = _resolve_input_device(model)
        input_ids = torch.tensor(group_tokens, device=input_device, dtype=torch.long)
        outputs = _forward_with_token_inputs(model, input_ids, use_cache=True)
        suffixes = turbo_dfs(
            model,
            logits=outputs.logits[:, -1],
            max_new_tokens=max_new_tokens,
            max_score=max_score,
            scores=[0.0] * input_ids.size(0),
            pos=input_ids.size(1),
            cache=outputs.past_key_values,
            start_time=time.time(),
            end_time=end_time,
        )
        result = []
        for group_batch_id, beams in suffixes.items():
            sorted_beams = sorted(beams, key=lambda x: x[0])
            result.append((group_batch_ids[group_batch_id], sorted_beams))
        return result
    except BaseException as exc:
        if not _is_oom_like(exc) or len(group_tokens) <= 1:
            raise
        split_at = max(1, len(group_tokens) // 2)
        print(
            f"[NVARC notebook] DFS inference OOM at batch={len(group_tokens)}; retrying as "
            f"{split_at}+{len(group_tokens) - split_at}",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
        return (
            _inference_turbo_dfs_group(
                model,
                group_batch_ids[:split_at],
                group_tokens[:split_at],
                max_new_tokens,
                max_score,
                end_time,
            )
            + _inference_turbo_dfs_group(
                model,
                group_batch_ids[split_at:],
                group_tokens[split_at:],
                max_new_tokens,
                max_score,
                end_time,
            )
        )


@torch.no_grad()
def inference_turbo_dfs(model, prefix_tokens, max_new_tokens, max_score, end_time):
    grouped_prefixes = defaultdict(list)
    for batch_id, tokens in enumerate(prefix_tokens):
        grouped_prefixes[len(tokens)].append((batch_id, tokens))

    result = []
    for group in grouped_prefixes.values():
        group_batch_ids = [batch_id for batch_id, _ in group]
        group_tokens = [tokens for _, tokens in group]
        result.extend(
            _inference_turbo_dfs_group(
                model,
                group_batch_ids,
                group_tokens,
                max_new_tokens,
                max_score,
                end_time,
            )
        )

    result.sort(key=lambda x: x[0])
    return result


@torch.no_grad()
def calc_scores(queries, answers, tokenizer, model):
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
    for tokens in batch_tokens:
        padded = tokens + [PAD_ID] * (max_len - len(tokens))
        padded_tokens.append(padded)
    input_device = _resolve_input_device(model)
    input_ids = torch.tensor(padded_tokens, device=input_device, dtype=torch.long)
    outputs = _forward_with_token_inputs(model, input_ids, use_cache=False)
    batch_logits = outputs.logits.float().cpu().log_softmax(-1)
    result = []
    for logits, query_tokens, answer_tokens in zip(batch_logits, batch_query_tokens, batch_answer_tokens):
        query_length = len(query_tokens)
        answer_logits = logits[query_length-1:query_length-1+len(answer_tokens)]
        answer_score = answer_logits[torch.arange(len(answer_tokens)), answer_tokens].sum()
        result.append(-answer_score.item())
    return result


def _use_generation_score_rerank():
    if not _rerank_enabled():
        return False
    mode = str(os.getenv("NVARC_NOTEBOOK_RERANK_SCORE_MODE", "full") or "full").strip().lower()
    selection_algorithm = str(
        os.getenv("NVARC_NOTEBOOK_SELECTION_ALGORITHM", "score_kgmon") or "score_kgmon"
    ).strip().lower()
    return (
        selection_algorithm == "score_kgmon"
        and mode in {"generation", "generated", "reuse_generation", "reuse_inference", "observed", "beam", "fast"}
    )


def _rerank_enabled():
    value = str(os.getenv("NVARC_NOTEBOOK_RERANK_ENABLED", "1") or "1").strip().lower()
    return value not in {"0", "false", "f", "no", "n", "off"}


def env_int(name, default):
    return int(os.getenv(name, str(default)))


def env_bool(name, default=False):
    value = os.getenv(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y", "on"}


def env_optional_int(name, default=None):
    value = os.getenv(name)
    if value is None:
        return default
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "off", "false"}:
        return default
    parsed = int(text)
    return parsed if parsed > 0 else default


def make_unsloth_training_arguments(train_args):
    args = dict(train_args)
    dropped = []
    while True:
        try:
            if dropped:
                print(
                    "[NVARC notebook] dropped unsupported UnslothTrainingArguments keys: "
                    + ", ".join(dropped)
                )
            return UnslothTrainingArguments(**args)
        except TypeError as exc:
            match = re.search(r"unexpected keyword argument '([^']+)'", str(exc))
            if not match:
                raise
            key = match.group(1)
            if key not in args:
                raise
            dropped.append(key)
            args.pop(key)


def stable_seed(text: str, modulo: int = 1024**2) -> int:
    return int(hashlib.md5(str(text).encode("utf-8")).hexdigest()[:8], 16) % modulo


def calc_scores_batched(queries, answers, tokenizer, model, batch_size: int):
    all_scores = []
    batch_size = max(1, int(batch_size or 1))
    for start in range(0, len(queries), batch_size):
        all_scores.extend(calc_scores(queries[start:start + batch_size], answers[start:start + batch_size], tokenizer, model))
    return all_scores


def normalize_kgmon_rescoring_mode(value):
    mode = str(value or "rescore").strip().lower()
    if mode in {"full", "model", "models", "score", "scores"}:
        return "rescore"
    if mode in {"generation", "generated", "reuse_generation", "reuse_inference", "observed", "beam", "fast"}:
        return "inference"
    if mode in {"both", "all"}:
        return "both"
    if mode in {"inference", "beam_only"}:
        return "inference"
    return "rescore"


def score_aug_for_grid(
    grid_id,
    beam_score,
    model_scores_cache,
    inference_score_bank,
    *,
    rerank_enabled: bool,
    use_generation_score_rerank: bool,
    kgmon_rescoring_mode: str,
):
    inference_scores = list(inference_score_bank.get(grid_id, [])) or [float(beam_score)]
    if not rerank_enabled or use_generation_score_rerank:
        return inference_scores
    if kgmon_rescoring_mode == "inference":
        return inference_scores
    model_scores = list(model_scores_cache.get(grid_id, []))
    if kgmon_rescoring_mode == "both":
        return model_scores + inference_scores if model_scores else inference_scores
    return model_scores if model_scores else inference_scores


def materialize_decoded_entries(
    entries,
    model_scores_cache,
    inference_score_bank,
    *,
    rerank_enabled: bool,
    use_generation_score_rerank: bool,
    kgmon_rescoring_mode: str,
):
    materialized = []
    for entry in entries:
        sample = {
            "beam_score": entry["beam_score"],
            "score_aug": score_aug_for_grid(
                entry["_grid_id"],
                entry["beam_score"],
                model_scores_cache,
                inference_score_bank,
                rerank_enabled=rerank_enabled,
                use_generation_score_rerank=use_generation_score_rerank,
                kgmon_rescoring_mode=kgmon_rescoring_mode,
            ),
            "solution": entry["solution"],
        }
        materialized.append(sample)
    return materialized


def write_decoded_result(path, decoded_result):
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with bz2.BZ2File(tmp_path, "w") as f:
        pickle.dump(decoded_result, f)
    os.replace(tmp_path, path)


def normalize_ttt_dataset_mode(value):
    mode = str(value or "direct").strip().lower().replace("-", "_")
    aliases = {
        "original": "direct",
        "task": "direct",
        "task_prompt": "direct",
        "full_prompt": "direct",
        "loo": "leave_one_out",
        "leaveout": "leave_one_out",
        "leave_one": "leave_one_out",
        "holdout": "leave_one_out",
        "hold_one_out": "leave_one_out",
    }
    mode = aliases.get(mode, mode)
    if mode not in {"direct", "leave_one_out"}:
        raise ValueError(f"Unsupported NVARC_TTT_DATASET_MODE={value!r}; expected direct or leave_one_out.")
    return mode


def build_ttt_dataset(dataset: ArcDataset) -> ArcDataset:
    queries = {}
    replies = {}
    keys = []
    for base_key in dataset.keys:
        train_examples = list(dataset.queries[base_key]["train"])
        if len(train_examples) < 2:
            continue
        for idx, held_out in enumerate(train_examples):
            support_examples = [example for j, example in enumerate(train_examples) if j != idx]
            ttt_key = f"{base_key}.ttt{idx}"
            queries[ttt_key] = {
                "train": support_examples,
                "test": [{"input": held_out["input"]}],
            }
            replies[ttt_key] = [held_out["output"]]
            keys.append(ttt_key)
    if not keys:
        raise RuntimeError("Unable to build supervised TTT dataset from puzzle training examples.")
    return ArcDataset(queries=queries, replies=replies, keys=keys)


def build_supervised_ttt_dataset(dataset: ArcDataset, mode: str) -> ArcDataset:
    mode = normalize_ttt_dataset_mode(mode)
    if mode == "direct":
        return dataset
    return build_ttt_dataset(dataset)


def merge_prompt_batches(batches, max_batch_size):
    try:
        max_batch_size = int(max_batch_size)
    except (TypeError, ValueError):
        max_batch_size = 4
    max_batch_size = max(1, max_batch_size)
    merged = []
    current = []
    for batch in batches:
        batch = list(batch)
        if not batch:
            continue
        if current and len(current) + len(batch) > max_batch_size:
            merged.append(current)
            current = []
        if len(batch) > max_batch_size:
            for start in range(0, len(batch), max_batch_size):
                merged.append(batch[start:start + max_batch_size])
            continue
        current.extend(batch)
    if current:
        merged.append(current)
    return merged


def is_competition_rerun():
    value = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()
    return value in {"1", "true", "t", "yes", "y", "on"}


def write_timeout_marker(dir_outputs: str, key: str, rank: int, elapsed_seconds: float, reason: str) -> None:
    try:
        marker_dir = os.path.join(os.path.dirname(dir_outputs), "timeout_markers")
        os.makedirs(marker_dir, exist_ok=True)
        safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key))
        with open(os.path.join(marker_dir, f"{safe_key}.json"), "w") as f:
            json.dump(
                {
                    "task_key": str(key),
                    "rank": int(rank),
                    "elapsed_seconds": float(elapsed_seconds),
                    "reason": str(reason),
                },
                f,
            )
    except Exception as exc:
        print(f"[Rank {rank}] failed to write timeout marker for {key}: {exc}")


def write_task_timing_marker(dir_outputs: str, key: str, rank: int, payload: dict[str, Any]) -> None:
    try:
        marker_dir = os.path.join(os.path.dirname(dir_outputs), "task_timings")
        os.makedirs(marker_dir, exist_ok=True)
        safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key))
        serializable = {
            **payload,
            "task_key": str(key),
            "rank": int(rank),
        }
        with open(os.path.join(marker_dir, f"{safe_key}.json"), "w") as f:
            json.dump(serializable, f, indent=2, sort_keys=True)
    except Exception as exc:
        print(f"[Rank {rank}] failed to write timing marker for {key}: {exc}")


def worker(rank, queue, end_time):

    rerun_mode = is_competition_rerun()

    if not torch.cuda.is_available():
        raise RuntimeError("NVARC requires a CUDA GPU per worker.")

    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)

    device_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    supported_arches = set(getattr(torch.cuda, "get_arch_list", lambda: [])())
    _validate_cuda_runtime_arch(device_name, capability, supported_arches)

    use_bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    weight_dtype = torch.bfloat16 if use_bf16 else torch.float16
    max_seq_length = env_int("NVARC_MAX_SEQ_LENGTH", 3072)
    train_aug_count = env_int("NVARC_TRAIN_AUGS", 16)
    train_aug_exact_count = env_optional_int("NVARC_TRAIN_AUG_EXACT_COUNT", None)
    max_support_pairs = env_optional_int("NVARC_MAX_SUPPORT_PAIRS", None)
    max_ttt_support_pairs = env_optional_int("NVARC_MAX_TTT_SUPPORT_PAIRS", max_support_pairs)
    max_inference_support_pairs = env_optional_int("NVARC_MAX_INFERENCE_SUPPORT_PAIRS", max_support_pairs)
    max_ttt_prompt_tokens = env_optional_int("NVARC_MAX_TTT_PROMPT_TOKENS", None)
    max_inference_prompt_tokens = env_optional_int("NVARC_MAX_INFERENCE_PROMPT_TOKENS", None)
    eval_aug_count = env_int("NVARC_EVAL_AUGS", 2)
    dfs_batch_size = env_int("NVARC_NOTEBOOK_DFS_BATCH_SIZE", env_int("NVARC_EVAL_BATCH_SIZE", 4))
    rescore_aug_count = env_int("RESCORE_AUG_PERMUTE_N", 1)
    rescore_aug_exact_count = env_optional_int("RESCORE_AUG_EXACT_COUNT", None)
    rescore_batch_size = env_int("RESCORE_BATCH_SIZE", env_int("NVARC_NOTEBOOK_RERANK_SCORE_BATCH_SIZE", 4))
    kgmon_rescoring_mode = normalize_kgmon_rescoring_mode(
        os.getenv("KGMON_RESCORING_MODE") or os.getenv("NVARC_NOTEBOOK_RERANK_SCORE_MODE") or "rescore"
    )
    puzzle_timeout = env_int("NVARC_PUZZLE_TIMEOUT", 1200)
    min_start_seconds = env_int("NVARC_MIN_START_SECONDS", 180)
    rescore_candidate_limit = env_optional_int("RESCORE_CANDIDATE_LIMIT", env_optional_int("NVARC_RESCORE_CANDIDATE_LIMIT", 32))
    model_path = os.getenv("NVARC_MODEL_PATH", "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1")
    load_in_4bit = env_bool("NVARC_LOAD_IN_4BIT", True)
    trainable_fp32 = env_bool("NVARC_TRAINABLE_FP32", False)
    use_gradient_checkpointing = env_bool("NVARC_USE_GRADIENT_CHECKPOINTING", True)
    use_mixed_precision = env_bool("NVARC_USE_MIXED_PRECISION", False)
    ttt_enabled = env_bool("NVARC_TTT_ENABLED", True)
    left_truncation = env_bool("NVARC_LEFT_TRUNCATION", env_bool("LEFT_TRUNCATION", False))
    attn_implementation_raw = os.getenv("NVARC_ATTN_IMPLEMENTATION", "").strip()
    attn_implementation = (
        None
        if attn_implementation_raw.lower() in {"", "auto", "default", "none"}
        else attn_implementation_raw
    )
    lora_r = env_int("NVARC_LORA_R", 64)
    lora_alpha = env_int("NVARC_LORA_ALPHA", 64)
    learning_rate = float(os.getenv("NVARC_LEARNING_RATE", "2e-5"))
    ttt_max_steps = env_int("NVARC_TTT_MAX_STEPS", -1)
    ttt_loss_mode = os.getenv("NVARC_TTT_LOSS_MODE", "standard")
    ttt_dataset_mode = normalize_ttt_dataset_mode(os.getenv("NVARC_TTT_DATASET_MODE", "direct"))
    optim_name = os.getenv("NVARC_OPTIM", "adamw_torch")
    temporary_location = os.getenv("NVARC_UNSLOTH_TEMP", "/kaggle/working/unsloth_offload")
    global_adapter_path = os.getenv("NVARC_GLOBAL_ADAPTER_PATH", "").strip()
    os.makedirs(temporary_location, exist_ok=True)
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if os.getenv("NVARC_ENABLE_EMBED_LORA", "0") == "1":
        target_modules.extend(["embed_tokens", "lm_head"])

    print(
        f"[Rank {rank}] device={device_name} capability={capability} bf16={use_bf16} mixed_precision={use_mixed_precision} "
        f"4bit={load_in_4bit} max_seq_length={max_seq_length} train_augs={train_aug_count} eval_augs={eval_aug_count} "
        f"max_support_pairs={max_support_pairs or 'none'} "
        f"max_ttt_support_pairs={max_ttt_support_pairs or 'none'} "
        f"max_inference_support_pairs={max_inference_support_pairs or 'none'} "
        f"max_ttt_prompt_tokens={max_ttt_prompt_tokens or 'none'} "
        f"max_inference_prompt_tokens={max_inference_prompt_tokens or 'none'} "
        f"dfs_batch_size={dfs_batch_size} "
        f"puzzle_timeout={puzzle_timeout}s "
        f"min_start_seconds={min_start_seconds}s "
        f"lora_r={lora_r} lr={learning_rate} optim={optim_name} grad_ckpt={use_gradient_checkpointing} "
        f"trainable_fp32={trainable_fp32} ttt_enabled={ttt_enabled} "
        f"left_truncation={left_truncation} "
        f"ttt_max_steps={ttt_max_steps} loss_mode={ttt_loss_mode} ttt_mode={ttt_dataset_mode} "
        f"train_aug_exact_count={train_aug_exact_count or 'none'} "
        f"kgmon_rescore={kgmon_rescoring_mode} rescore_aug_permute_n={rescore_aug_count} "
        f"rescore_aug_exact_count={rescore_aug_exact_count or 'none'} "
        f"rescore_candidate_limit={rescore_candidate_limit or 'none'} "
        f"attn={attn_implementation or 'auto'} global_adapter={global_adapter_path or 'none'}"
    )

    peft_params = dict(
        r=lora_r,
        target_modules=target_modules,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth" if use_gradient_checkpointing else False,
        random_state=42,
        temporary_location=temporary_location,
        use_rslora=True,
        loftq_config=None,
    )

    train_args = dict(
        per_device_eval_batch_size=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=env_int("NVARC_TTT_NUM_TRAIN_EPOCHS", 1),
        max_steps=ttt_max_steps,
        warmup_steps=0,
        warmup_ratio=0.1,
        max_grad_norm=1.0,
        learning_rate=learning_rate,
        optim=optim_name,
        weight_decay=0.0,
        lr_scheduler_type="cosine",
        seed=42,
        report_to="none",
        save_strategy="no",
        eval_strategy="no",
        logging_strategy="no",
        fp16=use_mixed_precision and not use_bf16,
        bf16=use_mixed_precision and use_bf16,
        # Disable FSDP (use standard DDP)
        fsdp="",
        ddp_find_unused_parameters=False,
        dataloader_num_workers=0,
        gradient_checkpointing=use_gradient_checkpointing,
        half_precision_backend="cpu_amp",
        no_cuda=False,
    )

    model_kwargs = dict(
        model_name=model_path,
        full_finetuning=False,
        load_in_4bit=load_in_4bit,
        local_files_only=True,
        use_gradient_checkpointing=use_gradient_checkpointing,
        max_seq_length=max_seq_length,
        dtype=weight_dtype,
    )
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation
    model, tokenizer = FastLanguageModel.from_pretrained(**model_kwargs)
    tokenizer = _as_tokenizer(tokenizer)
    configure_arc_token_ids(tokenizer)

    if global_adapter_path:
        print(f"[Rank {rank}] loading trainable global adapter: {global_adapter_path}")
        model = PeftModel.from_pretrained(model, global_adapter_path, is_trainable=True)
    else:
        model = FastLanguageModel.get_peft_model(model, **peft_params)

    if not load_in_4bit and trainable_fp32:
        model = model.to(weight_dtype)
        trainable_param_count = 0
        for _, param in model.named_parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()
                trainable_param_count += param.numel()
        if trainable_param_count:
            print(f"[Rank {rank}] restored {trainable_param_count} trainable parameters to fp32")

    default_weights = get_peft_model_state_dict(model, adapter_name="default")
    default_weights = {k: v.clone().detach() for k, v in default_weights.items()}

    collator = QwenDataCollatorForCompletionOnlyLM(
        tokenizer=tokenizer,
        mlm=False,
    )

    formatter = QwenFormatter(tokenizer=tokenizer)

    max_new_tokens = formatter.max_new_tokens()

    try:
        dfs_min_prob = float(os.getenv("NVARC_NOTEBOOK_DFS_MIN_PROB", "0.2"))
    except (TypeError, ValueError):
        dfs_min_prob = 0.2
    dfs_min_prob = min(max(dfs_min_prob, 1e-6), 1.0)
    max_score = -np.log(dfs_min_prob)

    default_test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"
    default_eval_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"
    test_path = os.getenv("NVARC_DATA_PATH") or (default_test_path if rerun_mode else default_eval_path)

    arc_test_set = ArcDataset.from_file(test_path)

    dir_outputs = os.getenv("NVARC_OUTPUT_DIR", "/kaggle/inference_outputs")
    os.makedirs(dir_outputs, exist_ok=True)

    while True:

        if time.time() > end_time:
            print(f"[Rank {rank}] stop!")
            break
        if end_time and min_start_seconds > 0:
            remaining = float(end_time - time.time())
            if remaining < min_start_seconds:
                print(
                    f"[Rank {rank}] stop before taking another puzzle; "
                    f"remaining={remaining:.1f}s < min_start_seconds={min_start_seconds}s"
                )
                break

        key = queue.get()
        if key is None:
            break
        
        start_time = time.time()
        timing = {
            "status": "started",
            "started_at": float(start_time),
            "ttt_seconds": 0.0,
            "inference_seconds": 0.0,
            "generation_seconds": 0.0,
            "rescore_seconds": 0.0,
            "final_flush_seconds": 0.0,
            "train_rows": 0,
            "train_text_chars_max": 0,
            "train_text_chars_mean": 0.0,
            "eval_subkeys": 0,
            "eval_batches": 0,
            "eval_prompt_tokens": 0,
            "decoded_subkeys": 0,
            "decoded_candidates": 0,
            "rescored_candidates": 0,
            "skipped_rescore_candidates": 0,
            "timeout_reason": None,
        }
        
        torch.cuda.reset_peak_memory_stats()

        load_result = set_peft_model_state_dict(
            model,
            default_weights.copy(),
            adapter_name="default",
        )

        puzzle_ds = arc_test_set.change_keys([key])

        if ttt_enabled:
            train_phase_start = time.time()
            model = FastLanguageModel.for_training(model)

            ttt_source_ds = build_supervised_ttt_dataset(puzzle_ds, ttt_dataset_mode)
            train_ds = ttt_source_ds.augment_count(
                exact_count=train_aug_exact_count,
                permute_n=train_aug_count,
                shfl_keys=True,
                seed=1,
            )
            train_ds = train_ds.limit_train_examples(max_ttt_support_pairs)
            train_max_len = min(max_seq_length, max_ttt_prompt_tokens) if max_ttt_prompt_tokens else max_seq_length
            train_ds = train_ds.cut_to_len(
                formatter=formatter,
                name="text",
                max_len=train_max_len,
                left_truncation=left_truncation,
            )
            print(
                f"[Rank {rank}] built {len(train_ds.keys)} supervised TTT examples for {key} "
                f"(mode={ttt_dataset_mode}, train_aug_permute_n={train_aug_count}, "
                f"exact_count={train_aug_exact_count or 'none'}, "
                f"max_ttt_support_pairs={max_ttt_support_pairs or 'none'})"
            )

            with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):
                
                train_records = train_ds.as_list(formatter)
                timing["train_rows"] = len(train_records)
                if train_records:
                    text_lengths = [len(str(record.get("text", ""))) for record in train_records]
                    timing["train_text_chars_max"] = max(text_lengths)
                    timing["train_text_chars_mean"] = float(sum(text_lengths) / len(text_lengths))
                trainer_cls = build_loss_trainer(ttt_loss_mode)
                trainer = trainer_cls(
                    model=model,
                    tokenizer=tokenizer,
                    data_collator=collator,
                    train_dataset=Dataset.from_list(train_records),
                    dataset_text_field="text",
                    max_seq_length=max_seq_length,
                    args=make_unsloth_training_arguments(train_args),
                )
                if hasattr(trainer, "add_callback"):
                    trainer.add_callback(
                        RankProgressCallback(
                            rank,
                            key,
                            every_steps=env_int("NVARC_PROGRESS_STEPS", 20),
                        )
                    )

                stats = trainer.train()

                model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)

                del trainer

            model = FastLanguageModel.for_inference(model)
            
            gc.collect()
            torch.cuda.empty_cache()
                
            memory_allocated = torch.cuda.max_memory_allocated() // 1024**2
            print(f"[Rank {rank}] allocated {memory_allocated}MB for training")

            torch.cuda.reset_peak_memory_stats()
            
            print(f"[Rank {rank}] training stats for puzzle {key}: {stats}")
            timing["ttt_seconds"] = float(time.time() - train_phase_start)
        else:
            print(f"[Rank {rank}] skipping TTT for puzzle {key} because NVARC_TTT_ENABLED=0")
            model = FastLanguageModel.for_inference(model)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        puzzle_ds_multi = puzzle_ds.split_multi_replies()

        eval_ds = puzzle_ds_multi.augment(n=eval_aug_count, seed=2)
        eval_ds = eval_ds.limit_train_examples(max_inference_support_pairs)
        inference_max_len = max_seq_length - max_new_tokens
        if max_inference_prompt_tokens:
            inference_max_len = min(inference_max_len, max_inference_prompt_tokens)
        eval_ds = eval_ds.cut_to_len(
            formatter=formatter,
            name="input",
            max_len=inference_max_len,
            left_truncation=left_truncation,
        )

        test_id_to_subkeys = defaultdict(list)
        for subkey in sorted(eval_ds.keys):
            test_id = subkey.split(".")[0].split("_")[1]
            test_id_to_subkeys[test_id].append(subkey)

        batches = []
        for test_id, subkeys in test_id_to_subkeys.items():
            # 0: permute x 2
            # 4: rot90.rot90.permute x 2
            batch = []
            for offset in [0, 4]:
                batch.extend(subkeys[offset:offset+2])
            batches.append(batch)
            # 2: permute.rot90 x 2
            # 6: rot90.rot90.rot90.permute x 2
            batch = []
            for offset in [2, 6]:
                batch.extend(subkeys[offset:offset+2])
            batches.append(batch)
        for test_id, subkeys in test_id_to_subkeys.items():
            # 8: transpose.permute x 2
            # 12: transpose.rot90.rot90.permute x 2
            batch = []
            for offset in [8, 12]:
                batch.extend(subkeys[offset:offset+2])
            batches.append(batch)
            # 10: transpose.rot90.permute x 2
            # 14: transpose.rot90.rot90.rot90.permute x 2
            batch = []
            for offset in [10, 14]:
                batch.extend(subkeys[offset:offset+2])
            batches.append(batch)
        batches = merge_prompt_batches(batches, dfs_batch_size)
        timing["eval_subkeys"] = int(len(eval_ds.keys))
        timing["eval_batches"] = int(len(batches))

        inference_phase_start = time.time()
        with torch.inference_mode():
            model_scores_cache = {}
            inference_score_bank = defaultdict(list)
            decoded_entries_by_subkey = defaultdict(list)
            rescore_counts_by_bk = defaultdict(int)
            rerank_enabled = _rerank_enabled()
            use_generation_score_rerank = _use_generation_score_rerank()
            if not rerank_enabled:
                print(f"[Rank {rank}] reranking disabled; using DFS beam scores")
            elif use_generation_score_rerank:
                print(f"[Rank {rank}] using generation NLLs for KGmon reranking")
            else:
                print(f"[Rank {rank}] using KGmon reranking mode={kgmon_rescoring_mode}")

            for subkeys in batches:

                spend_time = time.time() - start_time
                if spend_time > puzzle_timeout or time.time() > end_time:
                    reason = "puzzle_timeout" if spend_time > puzzle_timeout else "global_deadline"
                    timing["status"] = "timeout"
                    timing["timeout_reason"] = reason
                    write_timeout_marker(dir_outputs, key, rank, spend_time, reason)
                    print(f"[Rank {rank}] timeout after {spend_time:.1f}s for puzzle {key} ({reason})")
                    break

                if not subkeys:
                    continue

                print(f"[Rank {rank}] decoding {subkeys}")

                tokens = []
                for subkey in subkeys:
                    data = eval_ds.get(subkey, formatter)
                    encoded = tokenizer.encode(data["input"])
                    timing["eval_prompt_tokens"] += int(len(encoded))
                    tokens.append(encoded)

                generation_start = time.time()
                dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time)
                timing["generation_seconds"] += float(time.time() - generation_start)

                for subkey_id, scored_beams in dfs_result:

                    subkey = subkeys[subkey_id]
                    bk = subkey.split(".")[0]

                    for beam_score, tokens in scored_beams:

                        array = formatter.convert_tokens_to_array(tokens)
                        if array is None:
                            continue

                        solution = puzzle_ds_multi.invert_mod(array, subkey, inv_perm=True)

                        grid_id = (bk, tuple(map(tuple, solution)))
                        inference_score_bank[grid_id].append(float(beam_score))
                        should_rescore = (
                            rerank_enabled
                            and not use_generation_score_rerank
                            and kgmon_rescoring_mode in {"rescore", "both"}
                            and grid_id not in model_scores_cache
                        )
                        if should_rescore and rescore_candidate_limit and rescore_counts_by_bk[bk] >= rescore_candidate_limit:
                            should_rescore = False
                            timing["skipped_rescore_candidates"] += 1

                        if should_rescore:
                            print(f"[Rank {rank}] scoring {subkey} #{len(decoded_entries_by_subkey[subkey])}")
                            aug_dataset = ArcDataset(
                                keys=[bk],
                                queries={bk: puzzle_ds_multi.queries.get(bk)},
                                replies={bk: [solution.tolist()]},
                            )
                            aug_dataset = aug_dataset.augment_count(
                                exact_count=rescore_aug_exact_count,
                                permute_n=rescore_aug_count,
                                seed=stable_seed(bk),
                            )
                            aug_dataset = aug_dataset.limit_train_examples(max_inference_support_pairs)
                            aug_dataset = aug_dataset.cut_to_len(
                                formatter=formatter,
                                name="input",
                                max_len=inference_max_len,
                                left_truncation=left_truncation,
                            )
                            aug_queries = []
                            aug_answers = []
                            for augmented_sample in aug_dataset.as_list(formatter):
                                aug_queries.append(augmented_sample["input"])
                                aug_answers.append(augmented_sample["reply"])
                            rescore_start = time.time()
                            model_scores_cache[grid_id] = calc_scores_batched(
                                aug_queries,
                                aug_answers,
                                tokenizer,
                                model,
                                rescore_batch_size,
                            )
                            timing["rescore_seconds"] += float(time.time() - rescore_start)
                            timing["rescored_candidates"] += 1
                            rescore_counts_by_bk[bk] += 1
                        
                        decoded_entries_by_subkey[subkey].append({
                            "beam_score": float(beam_score),
                            "solution": solution,
                            "_grid_id": grid_id,
                        })
                        timing["decoded_candidates"] += 1

                    if decoded_entries_by_subkey.get(subkey):
                        decoded_result = materialize_decoded_entries(
                            decoded_entries_by_subkey[subkey],
                            model_scores_cache,
                            inference_score_bank,
                            rerank_enabled=rerank_enabled,
                            use_generation_score_rerank=use_generation_score_rerank,
                            kgmon_rescoring_mode=kgmon_rescoring_mode,
                        )
                        write_decoded_result(os.path.join(dir_outputs, subkey), decoded_result)
                        timing["decoded_subkeys"] = int(len(decoded_entries_by_subkey))
                    else:
                        debug_dir = os.path.join(os.path.dirname(dir_outputs), "failed_inference_debug")
                        os.makedirs(debug_dir, exist_ok=True)
                        candidate_samples = []
                        for beam_score, beam_tokens in scored_beams[:3]:
                            decoded_preview = ""
                            try:
                                tokens_to_decode = beam_tokens[:-1] if len(beam_tokens) > 1 else beam_tokens
                                decoded_preview = str(tokenizer.decode(tokens_to_decode))
                            except Exception:
                                decoded_preview = ""
                            candidate_samples.append(
                                {
                                    "beam_score": float(beam_score),
                                    "token_count": len(beam_tokens),
                                    "decoded_preview": decoded_preview[:400],
                                }
                            )
                        with open(os.path.join(debug_dir, f"{subkey}.json"), "w") as f:
                            json.dump(
                                {
                                    "subkey": subkey,
                                    "task_base": key,
                                    "beam_count": len(scored_beams),
                                    "candidate_samples": candidate_samples,
                                },
                                f,
                                indent=2,
                            )

            final_flush_start = time.time()
            for subkey, entries in decoded_entries_by_subkey.items():
                if not entries:
                    continue
                decoded_result = materialize_decoded_entries(
                    entries,
                    model_scores_cache,
                    inference_score_bank,
                    rerank_enabled=rerank_enabled,
                    use_generation_score_rerank=use_generation_score_rerank,
                    kgmon_rescoring_mode=kgmon_rescoring_mode,
                )
                write_decoded_result(os.path.join(dir_outputs, subkey), decoded_result)
            if decoded_entries_by_subkey:
                print(f"[Rank {rank}] flushed {len(decoded_entries_by_subkey)} decoded subkey files")
            timing["final_flush_seconds"] = float(time.time() - final_flush_start)
            timing["inference_seconds"] = float(time.time() - inference_phase_start)

        memory_allocated = torch.cuda.max_memory_allocated() // 1024**2
        print(f"[Rank {rank}] allocated {memory_allocated}MB for inference")
        
        spend_time = time.time() - start_time
        if timing["status"] == "started":
            timing["status"] = "finished"
        timing["elapsed_seconds"] = float(spend_time)
        timing["memory_allocated_mb"] = int(memory_allocated)
        write_task_timing_marker(dir_outputs, key, rank, timing)
        print(
            f"[Rank {rank}] timing {key}: "
            f"total={spend_time:.1f}s ttt={timing['ttt_seconds']:.1f}s "
            f"inference={timing['inference_seconds']:.1f}s "
            f"generation={timing['generation_seconds']:.1f}s "
            f"rescore={timing['rescore_seconds']:.1f}s "
            f"rescored={timing['rescored_candidates']} "
            f"skipped_rescore={timing['skipped_rescore_candidates']} "
            f"decoded_subkeys={timing['decoded_subkeys']}/{timing['eval_subkeys']}"
        )
        print(f"[Rank {rank}] finished {key} in {spend_time:.1f}s")
