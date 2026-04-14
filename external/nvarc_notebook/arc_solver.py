from unsloth import FastLanguageModel, UnslothTrainingArguments, UnslothTrainer
from arc_loader import ArcDataset, QwenFormatter

import gc
import os
import io
import json
import time
import torch
import numpy as np
from tqdm import tqdm
from datasets import Dataset
from collections import defaultdict

from typing import Any, Union
from transformers import DataCollatorForLanguageModeling

import logging
from contextlib import redirect_stdout, redirect_stderr, suppress

from peft import get_peft_model_state_dict, set_peft_model_state_dict

import bz2
import pickle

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


class QwenDataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):

    def __init__(self, tokenizer, mlm=False):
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


@torch.no_grad()
def inference_turbo_dfs(model, prefix_tokens, max_new_tokens, max_score, end_time):
    grouped_prefixes = defaultdict(list)
    for batch_id, tokens in enumerate(prefix_tokens):
        grouped_prefixes[len(tokens)].append((batch_id, tokens))

    result = []
    for group in grouped_prefixes.values():
        group_batch_ids = [batch_id for batch_id, _ in group]
        group_tokens = [tokens for _, tokens in group]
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
        for group_batch_id, beams in suffixes.items():
            sorted_beams = sorted(beams, key=lambda x:x[0])
            result.append((group_batch_ids[group_batch_id], sorted_beams))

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


def env_int(name, default):
    return int(os.getenv(name, str(default)))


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


def worker(rank, queue, end_time):

    rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")

    if not torch.cuda.is_available():
        raise RuntimeError("NVARC requires a CUDA GPU per worker.")

    device_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    supported_arches = set(getattr(torch.cuda, "get_arch_list", lambda: [])())
    capability_tag = f"sm_{capability[0]}{capability[1]}"
    if capability_tag not in supported_arches:
        raise RuntimeError(
            f"PyTorch CUDA runtime does not support {device_name} ({capability_tag}). Supported arches: {sorted(supported_arches)}"
        )

    use_bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    weight_dtype = torch.bfloat16 if use_bf16 else torch.float16
    max_seq_length = env_int("NVARC_MAX_SEQ_LENGTH", 3072)
    train_aug_count = env_int("NVARC_TRAIN_AUGS", 8)
    eval_aug_count = env_int("NVARC_EVAL_AUGS", 2)
    puzzle_timeout = env_int("NVARC_PUZZLE_TIMEOUT", 1200)
    model_path = os.getenv("NVARC_MODEL_PATH", "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1")
    load_in_4bit = os.getenv("NVARC_LOAD_IN_4BIT", "1") == "1"
    use_gradient_checkpointing = os.getenv("NVARC_USE_GRADIENT_CHECKPOINTING", "1") == "1"
    use_mixed_precision = os.getenv("NVARC_USE_MIXED_PRECISION", "0") == "1"
    lora_r = env_int("NVARC_LORA_R", 64)
    lora_alpha = env_int("NVARC_LORA_ALPHA", 64)
    learning_rate = float(os.getenv("NVARC_LEARNING_RATE", "2e-5"))
    optim_name = os.getenv("NVARC_OPTIM", "adamw_torch")
    temporary_location = os.getenv("NVARC_UNSLOTH_TEMP", "/kaggle/working/unsloth_offload")
    os.makedirs(temporary_location, exist_ok=True)
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if os.getenv("NVARC_ENABLE_EMBED_LORA", "0") == "1":
        target_modules.extend(["embed_tokens", "lm_head"])

    print(
        f"[Rank {rank}] device={device_name} capability={capability} bf16={use_bf16} mixed_precision={use_mixed_precision} "
        f"4bit={load_in_4bit} max_seq_length={max_seq_length} train_augs={train_aug_count} eval_augs={eval_aug_count} "
        f"lora_r={lora_r} lr={learning_rate} optim={optim_name} grad_ckpt={use_gradient_checkpointing}"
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
        num_train_epochs=1,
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
    )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        full_finetuning=False,
        load_in_4bit=load_in_4bit,
        local_files_only=True,
        use_gradient_checkpointing=use_gradient_checkpointing,
        max_seq_length=max_seq_length,
    )

    model = FastLanguageModel.get_peft_model(model, **peft_params)

    if not load_in_4bit:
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

    while not queue.empty():

        if time.time() > end_time:
            print(f"[Rank {rank}] stop!")
            break

        key = queue.get()
        if key is None:
            break
        
        start_time = time.time()
        
        torch.cuda.reset_peak_memory_stats()

        load_result = set_peft_model_state_dict(
            model,
            default_weights.copy(),
            adapter_name="default",
        )

        model = FastLanguageModel.for_training(model)

        puzzle_ds = arc_test_set.change_keys([key])
        ttt_source_ds = build_ttt_dataset(puzzle_ds)

        train_ds = ttt_source_ds.augment(n=train_aug_count, shfl_keys=True, seed=1)
        train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=max_seq_length)
        print(f"[Rank {rank}] built {len(train_ds.keys)} supervised TTT examples for {key}")

        with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):
            
            trainer = UnslothFixedTrainer(
                model=model,
                tokenizer=tokenizer,
                data_collator=collator,
                train_dataset=Dataset.from_list(train_ds.as_list(formatter)),
                dataset_text_field="text",
                max_seq_length=max_seq_length,
                args=UnslothTrainingArguments(**train_args),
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

        puzzle_ds_multi = puzzle_ds.split_multi_replies()

        eval_ds = puzzle_ds_multi.augment(n=eval_aug_count, seed=2)
        eval_ds = eval_ds.cut_to_len(formatter=formatter, name="input", max_len=max_seq_length-max_new_tokens)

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

        with torch.inference_mode():
                
            known_scores = {}

            for subkeys in batches:

                spend_time = time.time() - start_time
                if spend_time > puzzle_timeout or time.time() > end_time:
                    print(f"[Rank {rank}] timeout after {spend_time:.1f}s for puzzle {key}")
                    break

                if not subkeys:
                    continue

                print(f"[Rank {rank}] decoding {subkeys}")

                tokens = []
                for subkey in subkeys:
                    data = eval_ds.get(subkey, formatter)
                    tokens.append(tokenizer.encode(data["input"]))

                dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time)

                for subkey_id, scored_beams in dfs_result:

                    subkey = subkeys[subkey_id]
                    bk = subkey.split(".")[0]
                    decoded_result = []

                    for beam_score, tokens in scored_beams:

                        array = formatter.convert_tokens_to_array(tokens)
                        if array is None:
                            continue

                        solution = puzzle_ds_multi.invert_mod(array, subkey, inv_perm=True)

                        grid_id = (bk, tuple(map(tuple, solution)))

                        if grid_id in known_scores:
                            augmented_scores = known_scores[grid_id]
                        else:
                            print(f"[Rank {rank}] scoring {subkey} #{len(decoded_result)}")
                            aug_dataset = ArcDataset(
                                keys=[bk],
                                queries={bk: puzzle_ds_multi.queries.get(bk)},
                                replies={bk: [solution.tolist()]},
                            )
                            aug_dataset = aug_dataset.augment(seed=hash(bk) % 1024**2)
                            aug_dataset = aug_dataset.cut_to_len(formatter=formatter, name="input", max_len=max_seq_length-max_new_tokens)
                            aug_queries = []
                            aug_answers = []
                            for augmented_sample in aug_dataset.as_list(formatter):
                                aug_queries.append(augmented_sample["input"])
                                aug_answers.append(augmented_sample["reply"])
                            augmented_scores1 = calc_scores(aug_queries[:4], aug_answers[:4], tokenizer, model)
                            augmented_scores2 = calc_scores(aug_queries[4:], aug_answers[4:], tokenizer, model)
                            augmented_scores = augmented_scores1 + augmented_scores2
                            known_scores[grid_id] = augmented_scores
                        
                        decoded_result.append({
                            "beam_score": beam_score,
                            "score_aug": augmented_scores,
                            "solution": solution,
                        })

                    if len(decoded_result):
                        with bz2.BZ2File(os.path.join(dir_outputs, subkey), "w") as f:
                            pickle.dump(decoded_result, f)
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

        memory_allocated = torch.cuda.max_memory_allocated() // 1024**2
        print(f"[Rank {rank}] allocated {memory_allocated}MB for inference")
        
        spend_time = time.time() - start_time
        print(f"[Rank {rank}] finished {key} in {spend_time:.1f}s")
