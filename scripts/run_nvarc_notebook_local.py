#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
from pathlib import Path
import queue
import shutil
import sys
import time
from typing import Any

from extract_nvarc_notebook import extract_notebook_sources


def _install_modern_runtime_guards(arc_solver: Any) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Install local-only compatibility and fail-closed group error capture."""
    adjustments: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    original_make_train_args = arc_solver.make_train_args
    training_args_type = arc_solver.UnslothTrainingArguments
    contract_type = training_args_type
    for base in getattr(training_args_type, "__mro__", ()):
        if base.__name__ == "SFTConfig" and base.__module__.startswith("trl"):
            contract_type = base
            break
    fields = getattr(contract_type, "__dataclass_fields__", {})
    parameters = inspect.signature(contract_type).parameters
    supported_keys = set(fields) | set(parameters)
    local_compatibility_keys = {"half_precision_backend", "no_cuda"}

    def compatible_make_train_args() -> dict[str, Any]:
        values = dict(original_make_train_args())
        for key in sorted(local_compatibility_keys & values.keys() - supported_keys):
            removed = values.pop(key)
            if not any(row["key"] == key for row in adjustments):
                adjustments.append(
                    {
                        "key": key,
                        "removed_value": removed,
                        "reason": f"unsupported by local {contract_type.__name__} runtime",
                    }
                )
        return values

    original_process_group = arc_solver.process_group

    def guarded_process_group(*args: Any, **kwargs: Any) -> Any:
        try:
            return original_process_group(*args, **kwargs)
        except Exception as exc:
            group_keys = kwargs.get("group_keys")
            if group_keys is None and len(args) > 1:
                group_keys = args[1]
            errors.append(
                {
                    "group_keys": repr(group_keys),
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
            raise

    arc_solver.make_train_args = compatible_make_train_args
    arc_solver.process_group = guarded_process_group
    return adjustments, errors


def _patch_local_arc_solver(arc_solver_path: Path) -> None:
    text = arc_solver_path.read_text()
    replacements = {
        """    if rerun_mode:\n        test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"\n    else:\n        test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"\n""": """    default_test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"\n    default_eval_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"\n    test_path = os.getenv("NVARC_DATA_PATH") or (default_test_path if rerun_mode else default_eval_path)\n""",
        '    dir_outputs = "/kaggle/inference_outputs"\n': '    dir_outputs = os.getenv("NVARC_OUTPUT_DIR", "/kaggle/inference_outputs")\n',
        '    optim_name = os.getenv("NVARC_OPTIM", "adamw_torch")\n    temporary_location = os.getenv("NVARC_UNSLOTH_TEMP", "/kaggle/working/unsloth_offload")\n': '    optim_name = os.getenv("NVARC_OPTIM", "adamw_torch")\n    ttt_mode = os.getenv("NVARC_TTT_MODE", "normal").strip().lower()\n    ttt_prompt_mode = os.getenv("NVARC_TTT_PROMPT_MODE", "normal").strip().lower()\n    ttt_context_count = os.getenv("NVARC_TTT_CONTEXT_COUNT", "").strip().lower()\n    inference_prompt_mode = os.getenv("NVARC_INFERENCE_PROMPT_MODE", "normal").strip().lower()\n    inference_context_count = os.getenv("NVARC_INFERENCE_CONTEXT_COUNT", "").strip().lower()\n    dfs_min_prob = float(os.getenv("NVARC_DFS_MIN_PROB", "0.2"))\n    temporary_location = os.getenv("NVARC_UNSLOTH_TEMP", "/kaggle/working/unsloth_offload")\n',
        '        f"lora_r={lora_r} lr={learning_rate} optim={optim_name} grad_ckpt={use_gradient_checkpointing}"\n': """        f"lora_r={lora_r} lr={learning_rate} optim={optim_name} grad_ckpt={use_gradient_checkpointing} "\n        f"ttt_mode={ttt_mode} ttt_prompt_mode={ttt_prompt_mode} ttt_context_count={ttt_context_count or 'all'} "\n        f"inference_prompt_mode={inference_prompt_mode} inference_context_count={inference_context_count or 'all'} "\n        f"dfs_min_prob={dfs_min_prob}"\n""",
        'def build_ttt_dataset(dataset: ArcDataset) -> ArcDataset:\n    queries = {}\n    replies = {}\n    keys = []\n    for base_key in dataset.keys:\n        train_examples = list(dataset.queries[base_key]["train"])\n        if len(train_examples) < 2:\n            continue\n        for idx, held_out in enumerate(train_examples):\n            support_examples = [example for j, example in enumerate(train_examples) if j != idx]\n            ttt_key = f"{base_key}.ttt{idx}"\n            queries[ttt_key] = {\n                "train": support_examples,\n                "test": [{"input": held_out["input"]}],\n            }\n            replies[ttt_key] = [held_out["output"]]\n            keys.append(ttt_key)\n    if not keys:\n        raise RuntimeError("Unable to build supervised TTT dataset from puzzle training examples.")\n    return ArcDataset(queries=queries, replies=replies, keys=keys)\n': 'def build_ttt_dataset(dataset: ArcDataset) -> ArcDataset:\n    prompt_mode = os.getenv("NVARC_TTT_PROMPT_MODE", "normal").strip().lower()\n    context_count = os.getenv("NVARC_TTT_CONTEXT_COUNT", "").strip().lower()\n    dropout_seed = env_int("NVARC_TTT_SUPPORT_DROPOUT_SEED", 17)\n    queries = {}\n    replies = {}\n    keys = []\n    for base_key in dataset.keys:\n        train_examples = list(dataset.queries[base_key]["train"])\n        if len(train_examples) < 2:\n            continue\n        for idx, held_out in enumerate(train_examples):\n            support_examples = [example for j, example in enumerate(train_examples) if j != idx]\n            if prompt_mode in {"query_only", "query-only", "test_only", "test-only"}:\n                support_examples = []\n            elif prompt_mode in {"support_dropout", "support-dropout", "context_dropout", "context-dropout"}:\n                if support_examples:\n                    rng = np.random.default_rng(dropout_seed + idx)\n                    keep_count = int(rng.integers(0, len(support_examples) + 1))\n                    if keep_count <= 0:\n                        support_examples = []\n                    elif keep_count < len(support_examples):\n                        kept_indices = sorted(rng.permutation(len(support_examples))[:keep_count].tolist())\n                        support_examples = [support_examples[i] for i in kept_indices]\n            elif context_count and context_count not in {"all", "full", "normal"}:\n                support_examples = support_examples[:max(0, int(context_count))]\n            ttt_key = f"{base_key}.ttt{idx}"\n            queries[ttt_key] = {\n                "train": support_examples,\n                "test": [{"input": held_out["input"]}],\n            }\n            replies[ttt_key] = [held_out["output"]]\n            keys.append(ttt_key)\n    if not keys:\n        raise RuntimeError("Unable to build supervised TTT dataset from puzzle training examples.")\n    return ArcDataset(queries=queries, replies=replies, keys=keys)\n',
        "    max_score = -np.log(0.2)\n": "    max_score = -np.log(dfs_min_prob)\n",
        '        model = FastLanguageModel.for_training(model)\n\n        puzzle_ds = arc_test_set.change_keys([key])\n        ttt_source_ds = build_ttt_dataset(puzzle_ds)\n\n        train_ds = ttt_source_ds.augment(n=train_aug_count, shfl_keys=True, seed=1)\n        train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=max_seq_length)\n        print(f"[Rank {rank}] built {len(train_ds.keys)} supervised TTT examples for {key}")\n\n        with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):\n            \n            trainer = UnslothFixedTrainer(\n                model=model,\n                tokenizer=tokenizer,\n                data_collator=collator,\n                train_dataset=Dataset.from_list(train_ds.as_list(formatter)),\n                dataset_text_field="text",\n                max_seq_length=max_seq_length,\n                args=UnslothTrainingArguments(**train_args),\n            )\n\n            stats = trainer.train()\n\n            model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)\n\n            del trainer\n\n        model = FastLanguageModel.for_inference(model)\n': '        puzzle_ds = arc_test_set.change_keys([key])\n        if ttt_mode in {"none", "off", "disabled", "no_ttt", "no-ttt"}:\n            print(f"[Rank {rank}] skipping supervised TTT for {key}")\n            stats = {"skipped_ttt": True}\n            model = FastLanguageModel.for_inference(model)\n        else:\n            model = FastLanguageModel.for_training(model)\n            ttt_source_ds = build_ttt_dataset(puzzle_ds)\n\n            train_ds = ttt_source_ds.augment(n=train_aug_count, shfl_keys=True, seed=1)\n            train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=max_seq_length)\n            print(f"[Rank {rank}] built {len(train_ds.keys)} supervised TTT examples for {key}")\n\n            with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):\n                \n                trainer = UnslothFixedTrainer(\n                    model=model,\n                    tokenizer=tokenizer,\n                    data_collator=collator,\n                    train_dataset=Dataset.from_list(train_ds.as_list(formatter)),\n                    dataset_text_field="text",\n                    max_seq_length=max_seq_length,\n                    args=UnslothTrainingArguments(**train_args),\n                )\n\n                stats = trainer.train()\n\n                model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)\n\n                del trainer\n\n            model = FastLanguageModel.for_inference(model)\n',
        '                    data = eval_ds.get(subkey, formatter)\n                    tokens.append(tokenizer.encode(data["input"]))\n': '                    data = eval_ds.get(subkey, formatter)\n                    if inference_prompt_mode in {"query_only", "query-only", "test_only", "test-only"}:\n                        prompt_text = data["query"]\n                    elif inference_context_count and inference_context_count not in {"all", "full", "normal"}:\n                        keep_count = max(0, int(inference_context_count))\n                        prompt_text = formatter.fmt_train(eval_ds.queries[subkey]["train"][:keep_count]) + data["query"]\n                    else:\n                        prompt_text = data["input"]\n                    tokens.append(tokenizer.encode(prompt_text))\n',
    }
    for original, patched in replacements.items():
        if original not in text:
            raise RuntimeError(f"Failed to patch extracted arc_solver.py; missing block:\n{original}")
        text = text.replace(original, patched, 1)
    text = text.replace(
        "from arc_loader import ArcDataset, QwenFormatter\n",
        "from arc_loader import ArcDataset, QwenFormatter, permute_mod\n",
        1,
    )

    ttt_helpers = """def _env_flag(name, default="0"):
    value = str(os.getenv(name, default) or default).strip().lower()
    return value in {"1", "true", "t", "yes", "y", "on"}


def _normalize_ttt_mode(value):
    return str(value or "").strip().lower().replace("-", "_")


def _limited_support_groups(groups, max_groups, seed):
    if max_groups <= 0 or len(groups) <= max_groups:
        return groups
    rng = np.random.default_rng(seed)
    kept = sorted(rng.choice(len(groups), size=max_groups, replace=False).tolist())
    return [groups[i] for i in kept]


def _support_index_groups(available_indices, keep_count, strategy, max_groups, seed):
    if keep_count <= 0:
        return [[]]
    if keep_count >= len(available_indices):
        return [list(available_indices)]
    if strategy in {"all", "exhaustive", "combination", "combinations", "coverage"}:
        from itertools import combinations
        groups = [list(group) for group in combinations(available_indices, keep_count)]
        return _limited_support_groups(groups, max_groups, seed)
    if strategy in {"random", "sample", "sampled"}:
        rng = np.random.default_rng(seed)
        sample_count = max_groups if max_groups > 0 else 1
        groups = []
        seen = set()
        attempts = 0
        max_attempts = max(20, sample_count * 10)
        while len(groups) < sample_count and attempts < max_attempts:
            attempts += 1
            group = tuple(sorted(rng.choice(available_indices, size=keep_count, replace=False).tolist()))
            if group not in seen:
                seen.add(group)
                groups.append(list(group))
        return groups
    return [list(available_indices[:keep_count])]


def env_float(name, default):
    return float(os.getenv(name, str(default)))


def build_ttt_dataset(dataset: ArcDataset) -> ArcDataset:
    prompt_mode = _normalize_ttt_mode(os.getenv("NVARC_TTT_PROMPT_MODE", "normal"))
    context_count = _normalize_ttt_mode(os.getenv("NVARC_TTT_CONTEXT_COUNT", ""))
    support_subset_mode = _normalize_ttt_mode(os.getenv("NVARC_TTT_SUPPORT_SUBSET_MODE", "prefix"))
    max_support_subsets = env_int("NVARC_TTT_MAX_SUPPORT_SUBSETS", 0)
    dropout_seed = env_int("NVARC_TTT_SUPPORT_DROPOUT_SEED", 17)
    queries = {}
    replies = {}
    keys = []
    query_only_modes = {"query_only", "test_only"}
    dropout_modes = {"support_dropout", "context_dropout"}
    mixed_modes = {"mixed", "mixed_query_context12", "mix_query_context12", "mixed_query_1_2_full"}

    for base_key in dataset.keys:
        train_examples = list(dataset.queries[base_key]["train"])
        if prompt_mode in query_only_modes:
            for idx, example in enumerate(train_examples):
                ttt_key = f"{base_key}.query{idx}"
                queries[ttt_key] = {
                    "train": [],
                    "test": [{"input": example["input"]}],
                }
                replies[ttt_key] = [example["output"]]
                keys.append(ttt_key)
            continue

        if len(train_examples) < 2:
            continue

        for idx, held_out in enumerate(train_examples):
            available_indices = [j for j in range(len(train_examples)) if j != idx]
            if prompt_mode in mixed_modes:
                support_groups = [("query", [])]
                for keep_count in [1, 2]:
                    if keep_count <= len(available_indices):
                        for support_group in _support_index_groups(
                            available_indices,
                            keep_count,
                            support_subset_mode,
                            max_support_subsets,
                            dropout_seed + idx + keep_count * 1009,
                        ):
                            suffix = "none" if not support_group else "-".join(map(str, support_group))
                            support_groups.append((f"ctx{keep_count}s{suffix}", support_group))
                support_groups.append(("full", available_indices))
            elif prompt_mode in dropout_modes:
                rng = np.random.default_rng(dropout_seed + idx)
                keep_count = int(rng.integers(0, len(available_indices) + 1))
                if keep_count <= 0:
                    support_groups = [("", [])]
                elif keep_count >= len(available_indices):
                    support_groups = [("", available_indices)]
                else:
                    support_groups = [("", sorted(rng.choice(available_indices, size=keep_count, replace=False).tolist()))]
            elif context_count and context_count not in {"all", "full", "normal"}:
                support_groups = [
                    ("", support_group)
                    for support_group in _support_index_groups(
                        available_indices,
                        max(0, int(context_count)),
                        support_subset_mode,
                        max_support_subsets,
                        dropout_seed + idx,
                    )
                ]
            else:
                support_groups = [("", available_indices)]

            for group_label, support_indices in support_groups:
                support_examples = [train_examples[j] for j in support_indices]
                if group_label:
                    ttt_key = f"{base_key}.ttt{idx}.{group_label}"
                elif len(support_groups) == 1 and support_subset_mode == "prefix":
                    ttt_key = f"{base_key}.ttt{idx}"
                else:
                    support_suffix = "none" if not support_indices else "-".join(map(str, support_indices))
                    ttt_key = f"{base_key}.ttt{idx}s{support_suffix}"
                queries[ttt_key] = {
                    "train": support_examples,
                    "test": [{"input": held_out["input"]}],
                }
                replies[ttt_key] = [held_out["output"]]
                keys.append(ttt_key)

    if not keys:
        raise RuntimeError("Unable to build supervised TTT dataset from puzzle training examples.")
    return ArcDataset(queries=queries, replies=replies, keys=keys)


def _ttt_augmented_group_key(key):
    parts = []
    for part in key.split("."):
        if part in {"transpose", "rot90"} or part.startswith(("permute", "copy", "out", "ex", "I")):
            break
        parts.append(part)
    return ".".join(parts) if parts else key


def maybe_group_ttt_dataset(dataset: ArcDataset) -> ArcDataset:
    if not _env_flag("NVARC_TTT_GROUP_AUGMENTED_BATCHES", "0"):
        return dataset
    grouped = {}
    group_order = []
    for key in dataset.keys:
        group_key = _ttt_augmented_group_key(key)
        if group_key not in grouped:
            grouped[group_key] = []
            group_order.append(group_key)
        grouped[group_key].append(key)
    ordered_keys = [key for group_key in group_order for key in grouped[group_key]]
    return dataset.change_keys(ordered_keys)


def _append_arc_datasets(datasets):
    datasets = [dataset for dataset in datasets if dataset.keys]
    if not datasets:
        raise RuntimeError("Unable to append an empty ARC dataset list.")
    return ArcDataset.append(*datasets)


def _rotate_dataset(dataset, turns):
    current = dataset
    for _ in range(turns):
        current = current.mod(np.rot90, keep=False)
    return current


def _geometric_variants(dataset):
    variants = []
    for transpose_first in [False, True]:
        base = dataset.mod(np.transpose, keep=False) if transpose_first else dataset
        for turns in range(4):
            label = ("transpose_" if transpose_first else "") + f"rot{turns}"
            variants.append((label, _rotate_dataset(base, turns)))
    return variants


def _color_permutation_descriptors(count, seed):
    rng = np.random.default_rng(seed)
    descriptors = []
    seen = set()
    while len(descriptors) < count:
        descriptor = "permute" + "".join(map(str, rng.permutation(10).tolist()))
        if descriptor not in seen:
            seen.add(descriptor)
            descriptors.append(descriptor)
    return descriptors


def _apply_colors_grouped_by_key(dataset, descriptors):
    colored = []
    for key in dataset.keys:
        one_key_dataset = dataset.change_keys([key])
        for descriptor in descriptors:
            colored.append(one_key_dataset.mod(permute_mod, descriptor=descriptor, keep=False))
    return _append_arc_datasets(colored)


def _apply_colors_dataset(dataset, descriptors):
    return _append_arc_datasets(
        [dataset.mod(permute_mod, descriptor=descriptor, keep=False) for descriptor in descriptors]
    )


def _eval_prompt_text(eval_ds, subkey, formatter):
    data = eval_ds.get(subkey, formatter)
    inference_prompt_mode = _normalize_ttt_mode(os.getenv("NVARC_INFERENCE_PROMPT_MODE", "normal"))
    inference_context_count = _normalize_ttt_mode(os.getenv("NVARC_INFERENCE_CONTEXT_COUNT", ""))
    if inference_prompt_mode in {"query_only", "test_only"}:
        return data["query"]
    if inference_context_count and inference_context_count not in {"all", "full", "normal"}:
        keep_count = max(0, int(inference_context_count))
        return formatter.fmt_train(eval_ds.queries[subkey]["train"][:keep_count]) + data["query"]
    return data["input"]


def _write_failed_decode_debug(dir_outputs, subkey, key, tokenizer, scored_beams):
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


def _per_aug_rerank_enabled():
    value = str(os.getenv("NVARC_NOTEBOOK_RERANK_ENABLED", "1") or "1").strip().lower()
    return value not in {"0", "false", "f", "no", "n", "off"}


def _per_aug_use_generation_score_rerank():
    if not _per_aug_rerank_enabled():
        return False
    mode = str(os.getenv("NVARC_NOTEBOOK_RERANK_SCORE_MODE", "full") or "full").strip().lower()
    selection_algorithm = str(
        os.getenv("NVARC_NOTEBOOK_SELECTION_ALGORITHM", "score_kgmon") or "score_kgmon"
    ).strip().lower()
    return (
        selection_algorithm == "score_kgmon"
        and mode in {"generation", "generated", "reuse_generation", "reuse_inference", "observed", "beam", "fast"}
    )


def decode_eval_dataset(
    rank,
    model,
    tokenizer,
    formatter,
    puzzle_ds_multi,
    eval_ds,
    max_seq_length,
    max_new_tokens,
    max_score,
    start_time,
    end_time,
    puzzle_timeout,
    dir_outputs,
):
    test_id_to_subkeys = defaultdict(list)
    for subkey in sorted(eval_ds.keys):
        test_id = subkey.split(".")[0].split("_")[1]
        test_id_to_subkeys[test_id].append(subkey)

    decode_batch_size = env_int("NVARC_PER_AUG_INFERENCE_BATCH_SIZE", 4)
    batches = []
    for _, subkeys in test_id_to_subkeys.items():
        for offset in range(0, len(subkeys), decode_batch_size):
            batches.append(subkeys[offset:offset + decode_batch_size])

    known_scores = {}
    rerank_enabled = _per_aug_rerank_enabled()
    use_generation_score_rerank = _per_aug_use_generation_score_rerank()
    if not rerank_enabled:
        print(f"[Rank {rank}] reranking disabled; using DFS beam scores")
    elif use_generation_score_rerank:
        print(f"[Rank {rank}] using generation NLLs for KGmon reranking")

    for subkeys in batches:
        spend_time = time.time() - start_time
        if (puzzle_timeout > 0 and spend_time > puzzle_timeout) or time.time() > end_time:
            print(f"[Rank {rank}] timeout after {spend_time:.1f}s during per-augmentation decoding")
            break
        if not subkeys:
            continue

        print(f"[Rank {rank}] decoding {subkeys}")
        tokens = [tokenizer.encode(_eval_prompt_text(eval_ds, subkey, formatter)) for subkey in subkeys]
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

                if not rerank_enabled or use_generation_score_rerank:
                    augmented_scores = [float(beam_score)]
                elif grid_id in known_scores:
                    augmented_scores = known_scores[grid_id]
                else:
                    print(f"[Rank {rank}] scoring {subkey} #{len(decoded_result)}")
                    aug_dataset = ArcDataset(
                        keys=[bk],
                        queries={bk: puzzle_ds_multi.queries.get(bk)},
                        replies={bk: [solution.tolist()]},
                    )
                    aug_dataset = aug_dataset.augment(seed=hash(bk) % 1024**2)
                    aug_dataset = aug_dataset.cut_to_len(
                        formatter=formatter,
                        name="input",
                        max_len=max_seq_length - max_new_tokens,
                    )
                    aug_queries = []
                    aug_answers = []
                    for augmented_sample in aug_dataset.as_list(formatter):
                        aug_queries.append(augmented_sample["input"])
                        aug_answers.append(augmented_sample["reply"])
                    augmented_scores1 = calc_scores(aug_queries[:4], aug_answers[:4], tokenizer, model)
                    augmented_scores2 = calc_scores(aug_queries[4:], aug_answers[4:], tokenizer, model)
                    augmented_scores = augmented_scores1 + augmented_scores2
                    known_scores[grid_id] = augmented_scores

                decoded_result.append(
                    {
                        "beam_score": beam_score,
                        "score_aug": augmented_scores,
                        "solution": solution,
                    }
                )

            if decoded_result:
                with bz2.BZ2File(os.path.join(dir_outputs, subkey), "w") as f:
                    pickle.dump(decoded_result, f)
            else:
                _write_failed_decode_debug(dir_outputs, subkey, bk, tokenizer, scored_beams)


def run_per_augmentation_ttt_for_puzzle(
    rank,
    model,
    tokenizer,
    formatter,
    puzzle_ds,
    default_weights,
    train_args,
    collator,
    max_seq_length,
    max_new_tokens,
    max_score,
    start_time,
    end_time,
    puzzle_timeout,
    dir_outputs,
):
    color_count = env_int("NVARC_TTT_PER_AUG_COLOR_COUNT", 2)
    color_seed = env_int("NVARC_TTT_PER_AUG_COLOR_SEED", 1)
    geometry_limit = env_int("NVARC_TTT_PER_AUG_GEOMETRY_LIMIT", 0)
    key = puzzle_ds.keys[0]
    puzzle_ds_multi = puzzle_ds.split_multi_replies()
    train_geometries = _geometric_variants(puzzle_ds)
    eval_geometries = _geometric_variants(puzzle_ds_multi)
    if geometry_limit > 0:
        train_geometries = train_geometries[:geometry_limit]
        eval_geometries = eval_geometries[:geometry_limit]

    for geo_idx, ((geo_label, geo_train_ds), (_, geo_eval_ds)) in enumerate(zip(train_geometries, eval_geometries)):
        spend_time = time.time() - start_time
        if (puzzle_timeout > 0 and spend_time > puzzle_timeout) or time.time() > end_time:
            print(f"[Rank {rank}] timeout before per-augmentation group {geo_label} after {spend_time:.1f}s for puzzle {key}")
            break

        descriptors = _color_permutation_descriptors(color_count, color_seed + geo_idx * 1009)
        print(f"[Rank {rank}] per-augmentation TTT group {geo_label} colors={descriptors}")
        set_peft_model_state_dict(model, default_weights.copy(), adapter_name="default")
        torch.cuda.reset_peak_memory_stats()
        model = FastLanguageModel.for_training(model)

        ttt_source_ds = build_ttt_dataset(geo_train_ds)
        train_ds = _apply_colors_grouped_by_key(ttt_source_ds, descriptors)
        train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=max_seq_length)
        print(
            f"[Rank {rank}] built {len(train_ds.keys)} per-augmentation TTT examples "
            f"for {key}/{geo_label} from {len(ttt_source_ds.keys)} source prompts"
        )

        with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):
            trainer_cls = build_ttt_trainer_class()
            trainer = trainer_cls(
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
        print(f"[Rank {rank}] allocated {memory_allocated}MB for per-augmentation training")
        print(f"[Rank {rank}] training stats for puzzle {key}/{geo_label}: {stats}")

        eval_ds = _apply_colors_dataset(geo_eval_ds, descriptors)
        eval_ds = eval_ds.cut_to_len(formatter=formatter, name="input", max_len=max_seq_length - max_new_tokens)
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            decode_eval_dataset(
                rank,
                model,
                tokenizer,
                formatter,
                puzzle_ds_multi,
                eval_ds,
                max_seq_length,
                max_new_tokens,
                max_score,
                start_time,
                end_time,
                puzzle_timeout,
                dir_outputs,
            )
        memory_allocated = torch.cuda.max_memory_allocated() // 1024**2
        print(f"[Rank {rank}] allocated {memory_allocated}MB for per-augmentation inference")

    return model


class SequentialSamplerUnslothFixedTrainer(UnslothFixedTrainer):
    def _get_train_sampler(self, train_dataset=None):
        dataset = train_dataset if train_dataset is not None else self.train_dataset
        if dataset is None:
            return None
        from torch.utils.data import SequentialSampler
        return SequentialSampler(dataset)


def build_ttt_trainer_class():
    if _env_flag("NVARC_TTT_SEQUENTIAL_SAMPLER", "0") or _env_flag("NVARC_TTT_GROUP_AUGMENTED_BATCHES", "0"):
        return SequentialSamplerUnslothFixedTrainer
    return UnslothFixedTrainer
"""

    start = text.index("def build_ttt_dataset")
    end = text.index("\n\ndef worker", start)
    text = text[:start] + ttt_helpers + text[end:]

    text = text.replace(
        '    dfs_min_prob = float(os.getenv("NVARC_DFS_MIN_PROB", "0.2"))\n'
        '    temporary_location = os.getenv("NVARC_UNSLOTH_TEMP", "/kaggle/working/unsloth_offload")\n',
        '    dfs_min_prob = float(os.getenv("NVARC_DFS_MIN_PROB", "0.2"))\n'
        '    ttt_support_subset_mode = os.getenv("NVARC_TTT_SUPPORT_SUBSET_MODE", "prefix").strip().lower()\n'
        '    ttt_max_support_subsets = env_int("NVARC_TTT_MAX_SUPPORT_SUBSETS", 0)\n'
        '    ttt_batch_size = env_int("NVARC_TTT_BATCH_SIZE", 1)\n'
        '    ttt_gradient_accumulation_steps = env_int("NVARC_TTT_GRADIENT_ACCUMULATION_STEPS", 1)\n'
        '    ttt_num_train_epochs = env_float("NVARC_TTT_NUM_TRAIN_EPOCHS", 1)\n'
        '    ttt_group_augmented_batches = os.getenv("NVARC_TTT_GROUP_AUGMENTED_BATCHES", "0").strip().lower()\n'
        '    ttt_per_augmentation = _env_flag("NVARC_TTT_PER_AUGMENTATION", "0")\n'
        '    ttt_per_aug_color_count = env_int("NVARC_TTT_PER_AUG_COLOR_COUNT", 2)\n'
        '    temporary_location = os.getenv("NVARC_UNSLOTH_TEMP", "/kaggle/working/unsloth_offload")\n',
        1,
    )
    text = text.replace(
        '        f"dfs_min_prob={dfs_min_prob}"\n',
        '        f"dfs_min_prob={dfs_min_prob} ttt_support_subset_mode={ttt_support_subset_mode} "\n'
        '        f"ttt_max_support_subsets={ttt_max_support_subsets} ttt_batch_size={ttt_batch_size} "\n'
        '        f"ttt_grad_accum={ttt_gradient_accumulation_steps} ttt_epochs={ttt_num_train_epochs} "\n'
        '        f"ttt_group_augmented_batches={ttt_group_augmented_batches} "\n'
        '        f"ttt_per_augmentation={ttt_per_augmentation} ttt_per_aug_color_count={ttt_per_aug_color_count}"\n',
        1,
    )
    text = text.replace(
        "                if spend_time > puzzle_timeout or time.time() > end_time:\n",
        "                if (puzzle_timeout > 0 and spend_time > puzzle_timeout) or time.time() > end_time:\n",
        1,
    )
    text = text.replace(
        "        per_device_train_batch_size=1,\n        gradient_accumulation_steps=1,\n",
        "        per_device_train_batch_size=ttt_batch_size,\n"
        "        gradient_accumulation_steps=ttt_gradient_accumulation_steps,\n",
        1,
    )
    text = text.replace(
        "        num_train_epochs=1,\n",
        "        num_train_epochs=ttt_num_train_epochs,\n",
        1,
    )
    text = text.replace(
        "    model = FastLanguageModel.get_peft_model(model, **peft_params)\n\n    if not load_in_4bit:\n",
        "    model = FastLanguageModel.get_peft_model(model, **peft_params)\n\n"
        '    initial_adapter_path = os.getenv("NVARC_INITIAL_ADAPTER_PATH", "").strip()\n'
        "    if initial_adapter_path:\n"
        '        adapter_weights_path = os.path.join(initial_adapter_path, "adapter_model.safetensors")\n'
        "        if not os.path.exists(adapter_weights_path):\n"
        '            raise FileNotFoundError(f"Initial adapter weights not found: {adapter_weights_path}")\n'
        "        from safetensors.torch import load_file as _load_safetensors_file\n"
        "        load_result = set_peft_model_state_dict(\n"
        "            model,\n"
        "            _load_safetensors_file(adapter_weights_path),\n"
        '            adapter_name="default",\n'
        "        )\n"
        '        missing = list(getattr(load_result, "missing_keys", []) or [])\n'
        '        unexpected = list(getattr(load_result, "unexpected_keys", []) or [])\n'
        "        print(\n"
        '            f"[Rank {rank}] loaded initial adapter {initial_adapter_path} "\n'
        '            f"missing_keys={len(missing)} unexpected_keys={len(unexpected)}"\n'
        "        )\n\n"
        "    if not load_in_4bit:\n",
        1,
    )
    text = text.replace(
        "            train_ds = ttt_source_ds.augment(n=train_aug_count, shfl_keys=True, seed=1)\n"
        '            train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=max_seq_length)\n'
        '            print(f"[Rank {rank}] built {len(train_ds.keys)} supervised TTT examples for {key}")\n',
        "            train_ds = ttt_source_ds.augment(n=train_aug_count, shfl_keys=True, seed=1)\n"
        "            train_ds = maybe_group_ttt_dataset(train_ds)\n"
        '            train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=max_seq_length)\n'
        '            print(f"[Rank {rank}] built {len(train_ds.keys)} supervised TTT examples for {key} from {len(ttt_source_ds.keys)} source prompts")\n',
        1,
    )
    text = text.replace(
        "                trainer = UnslothFixedTrainer(\n",
        "                trainer_cls = build_ttt_trainer_class()\n                trainer = trainer_cls(\n",
        1,
    )
    text = text.replace(
        "        puzzle_ds = arc_test_set.change_keys([key])\n"
        '        if ttt_mode in {"none", "off", "disabled", "no_ttt", "no-ttt"}:\n',
        "        puzzle_ds = arc_test_set.change_keys([key])\n"
        '        if ttt_per_augmentation and ttt_mode not in {"none", "off", "disabled", "no_ttt", "no-ttt"}:\n'
        "            model = run_per_augmentation_ttt_for_puzzle(\n"
        "                rank,\n"
        "                model,\n"
        "                tokenizer,\n"
        "                formatter,\n"
        "                puzzle_ds,\n"
        "                default_weights,\n"
        "                train_args,\n"
        "                collator,\n"
        "                max_seq_length,\n"
        "                max_new_tokens,\n"
        "                max_score,\n"
        "                start_time,\n"
        "                end_time,\n"
        "                puzzle_timeout,\n"
        "                dir_outputs,\n"
        "            )\n"
        "            spend_time = time.time() - start_time\n"
        '            print(f"[Rank {rank}] finished {key} in {spend_time:.1f}s")\n'
        "            continue\n"
        '        if ttt_mode in {"none", "off", "disabled", "no_ttt", "no-ttt"}:\n',
        1,
    )
    text = text.replace(
        "                    if len(decoded_result):\n"
        '                        with bz2.BZ2File(os.path.join(dir_outputs, subkey), "w") as f:\n'
        "                            pickle.dump(decoded_result, f)\n",
        "                    if decoded_result:\n"
        '                        with bz2.BZ2File(os.path.join(dir_outputs, subkey), "w") as f:\n'
        "                            pickle.dump(decoded_result, f)\n"
        "                    else:\n"
        "                        _write_failed_decode_debug(dir_outputs, subkey, bk, tokenizer, scored_beams)\n",
        1,
    )
    arc_solver_path.write_text(text)


def _patch_local_arc_loader(arc_loader_path: Path) -> None:
    text = arc_loader_path.read_text()
    original = "            new_key = f'{key}.ex' + ('-' if (p.max()>9) else '').join(map(str, p.tolist()))\n"
    patched = (
        "            suffix = '' if len(p) == 0 else "
        "('-' if (p.max()>9) else '').join(map(str, p.tolist()))\n"
        "            new_key = f'{key}.ex' + suffix\n"
    )
    if original in text:
        arc_loader_path.write_text(text.replace(original, patched, 1))
        return
    already_safe = (
        '            sep = "-" if len(p) and p.max() > 9 else ""\n' in text
        and '            new_key = f"{key}.ex" + sep.join(map(str, p.tolist()))\n' in text
    ) or patched in text
    if not already_safe:
        raise RuntimeError("Failed to patch extracted arc_loader.py: neither legacy nor known-safe shuffle block found")


def _uses_modern_settings_contract(arc_solver_path: Path) -> bool:
    text = arc_solver_path.read_text()
    markers = (
        "import settings as CFG",
        "model_name=CFG.MODEL_PATH",
        "ArcDataset.from_file(CFG.challenges_path())",
        "os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)",
    )
    return all(marker in text for marker in markers)


def _bind_modern_settings(
    settings: Any,
    *,
    model_path: str,
    data_path: Path,
    inference_dir: Path,
    selected_keys: list[str],
) -> None:
    """Bind paths/hardware only; retain the notebook's exact solver settings."""
    settings.MODEL_PATH = str(Path(model_path).resolve())
    settings.OUTPUT_DIR = str(inference_dir.resolve())
    settings.TEST_CHALLENGES_PATH = str(data_path.resolve())
    settings.EVALUATION_CHALLENGES_PATH = str(data_path.resolve())
    settings.EVAL_ONLY_KEYS = list(selected_keys)
    settings.NUM_GPUS = 1
    settings.RUN_LOCAL_BENCHMARK = False


def _apply_training_augmentation_override(settings: Any, permute_n: int | None) -> None:
    if permute_n is None:
        return
    if permute_n < 1:
        raise ValueError("training augmentation permute count must be positive")
    settings.TRAIN_AUG_PERMUTE_N = int(permute_n)
    settings.TRAIN_AUG_EXACT_COUNT = None


def _import_from_dir(module_dir: Path, module_name: str):
    importlib.invalidate_caches()
    sys.path.insert(0, str(module_dir))
    try:
        return importlib.import_module(module_name)
    finally:
        if sys.path and sys.path[0] == str(module_dir):
            sys.path.pop(0)


def _subset_keys(data_path: Path, task_ids_arg: str | None, max_tasks: int) -> list[str]:
    data = json.loads(data_path.read_text())
    if task_ids_arg:
        wanted = [item.strip() for item in task_ids_arg.split(",") if item.strip()]
        missing = [key for key in wanted if key not in data]
        if missing:
            raise RuntimeError(f"Requested task ids not found in {data_path}: {missing}")
        return wanted
    return sorted(data)[:max_tasks]


def _apply_notebook_defaults(model_path: str) -> None:
    defaults = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "NVARC_MAX_SEQ_LENGTH": "3072",
        "NVARC_TRAIN_AUGS": "8",
        "NVARC_EVAL_AUGS": "2",
        "NVARC_NUM_PROCS": "1",
        "NVARC_PUZZLE_TIMEOUT": "0",
        "NVARC_OMP_NUM_THREADS": "12",
        "NVARC_MODEL_PATH": model_path,
        "NVARC_INITIAL_ADAPTER_PATH": "",
        "NVARC_LOAD_IN_4BIT": "1",
        "NVARC_LORA_R": "64",
        "NVARC_LORA_ALPHA": "64",
        "NVARC_ENABLE_EMBED_LORA": "0",
        "NVARC_USE_GRADIENT_CHECKPOINTING": "1",
        "NVARC_USE_MIXED_PRECISION": "0",
        "NVARC_LEARNING_RATE": "2e-5",
        "NVARC_OPTIM": "adamw_torch",
        "NVARC_TTT_MODE": "normal",
        "NVARC_TTT_PROMPT_MODE": "normal",
        "NVARC_TTT_CONTEXT_COUNT": "",
        "NVARC_TTT_SUPPORT_SUBSET_MODE": "prefix",
        "NVARC_TTT_MAX_SUPPORT_SUBSETS": "0",
        "NVARC_TTT_SUPPORT_DROPOUT_SEED": "17",
        "NVARC_TTT_BATCH_SIZE": "1",
        "NVARC_TTT_GRADIENT_ACCUMULATION_STEPS": "1",
        "NVARC_TTT_NUM_TRAIN_EPOCHS": "1",
        "NVARC_TTT_GROUP_AUGMENTED_BATCHES": "0",
        "NVARC_TTT_SEQUENTIAL_SAMPLER": "0",
        "NVARC_TTT_PER_AUGMENTATION": "0",
        "NVARC_TTT_PER_AUG_COLOR_COUNT": "2",
        "NVARC_TTT_PER_AUG_COLOR_SEED": "1",
        "NVARC_TTT_PER_AUG_GEOMETRY_LIMIT": "0",
        "NVARC_PER_AUG_INFERENCE_BATCH_SIZE": "4",
        "NVARC_INFERENCE_PROMPT_MODE": "normal",
        "NVARC_INFERENCE_CONTEXT_COUNT": "",
        "NVARC_DFS_MIN_PROB": "0.2",
        "NVARC_UNSLOTH_TEMP": "/tmp/unsloth_offload",
        "UNSLOTH_DISABLE_STATISTICS": "1",
        "OMP_NUM_THREADS": os.getenv("NVARC_OMP_NUM_THREADS", "12"),
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def _effective_learning_rate(arc_solver: Any, modern_settings: bool) -> tuple[str, str]:
    """Report the optimizer rate actually supplied by the modern notebook."""
    if modern_settings:
        return str(arc_solver.make_train_args()["learning_rate"]), "solver.make_train_args"
    return os.getenv("NVARC_LEARNING_RATE", "2e-5"), "legacy_environment"


def _to_builtin(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


def _build_submission(dataset, results: dict[str, Any]) -> dict[str, Any]:
    submission = dataset.get_submission()
    print(f"*** Generating submission for {len(results)} outputs...")
    for key, guesses in results.items():
        base_id, base_nr = key.rsplit("_", 1)
        target_dict = submission[base_id][int(base_nr)]
        for idx, guess in enumerate(guesses[: len(target_dict)]):
            target_dict[f"attempt_{idx + 1}"] = guess.tolist()
    return submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the extracted original NVARC notebook pipeline locally.")
    parser.add_argument("--notebook", type=Path, default=Path("notebooks/nvarc-kaggle.ipynb"))
    parser.add_argument("--extract-dir", type=Path, default=Path("external/nvarc_notebook"))
    parser.add_argument("--data-path", type=Path, default=Path("data/arc-agi-1-5_challenges.json"))
    parser.add_argument("--solutions-path", type=Path, default=Path("data/arc-agi-1-5_solutions.json"))
    parser.add_argument(
        "--no-score",
        action="store_true",
        help=(
            "Prediction-only mode: do not open the solutions file or score in this process. "
            "Use this for private-test-equivalent runs and score the sealed submission host-side."
        ),
    )
    parser.add_argument("--task-ids", type=str, default="task_1,task_10")
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=2,
        help="Maximum explicit task IDs to run; defaults to the historical two-task safety cap.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=os.getenv(
            "NVARC_MODEL_PATH",
            "/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139",
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/nvarc_notebook_local"))
    parser.add_argument("--end-seconds", type=int, default=3600)
    parser.add_argument(
        "--train-aug-permute-n",
        type=int,
        default=None,
        help="Local experiment override for legacy 8x training augmentation passes.",
    )
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--decode-only", action="store_true")
    args = parser.parse_args()
    if args.train_aug_permute_n is not None and args.train_aug_permute_n < 1:
        parser.error("--train-aug-permute-n must be positive")
    if args.max_tasks < 1:
        parser.error("--max-tasks must be positive")
    solutions_path = None if args.no_score else args.solutions_path

    extract_notebook_sources(args.notebook, args.extract_dir)
    _patch_local_arc_loader(args.extract_dir / "arc_loader.py")
    modern_settings = _uses_modern_settings_contract(args.extract_dir / "arc_solver.py")
    if not modern_settings:
        _patch_local_arc_solver(args.extract_dir / "arc_solver.py")

    output_dir = args.output_dir.resolve()
    inference_dir = output_dir / "inference_outputs"
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)
    inference_dir.mkdir(parents=True, exist_ok=True)

    selected_keys = _subset_keys(args.data_path, args.task_ids, max_tasks=args.max_tasks)
    print(f"Selected tasks: {selected_keys}")

    os.environ["NVARC_DATA_PATH"] = str(args.data_path.resolve())
    os.environ["NVARC_OUTPUT_DIR"] = str(inference_dir)
    if modern_settings:
        settings = _import_from_dir(args.extract_dir, "settings")
        _bind_modern_settings(
            settings,
            model_path=args.model_path,
            data_path=args.data_path,
            inference_dir=inference_dir,
            selected_keys=selected_keys,
        )
        _apply_training_augmentation_override(settings, args.train_aug_permute_n)
        settings.apply_runtime_environment()
    else:
        _apply_notebook_defaults(args.model_path)

    arc_loader = _import_from_dir(args.extract_dir, "arc_loader")
    arc_solver = _import_from_dir(args.extract_dir, "arc_solver")
    arc_decoder = _import_from_dir(args.extract_dir, "arc_decoder")
    compatibility_adjustments: list[dict[str, Any]] = []
    runtime_errors: list[dict[str, str]] = []
    if modern_settings:
        compatibility_adjustments, runtime_errors = _install_modern_runtime_guards(arc_solver)

    elapsed = 0.0
    worker_queue_drained = False
    if not args.decode_only:
        task_queue: queue.Queue[str | None] = queue.Queue()
        for key in selected_keys:
            task_queue.put(key)
        task_queue.put(None)

        end_time = time.time() + int(args.end_seconds)
        start_time = time.time()
        arc_solver.worker(0, task_queue, end_time)
        elapsed = time.time() - start_time
        worker_queue_drained = task_queue.empty()
        if runtime_errors:
            error_path = output_dir / "runtime_errors.json"
            error_path.write_text(json.dumps(runtime_errors, indent=2, sort_keys=True) + "\n")
            raise RuntimeError(f"NVARC worker recorded {len(runtime_errors)} group error(s): {error_path}")

    dataset = arc_loader.ArcDataset.from_file(str(args.data_path.resolve()), keys=selected_keys)
    if solutions_path:
        dataset = dataset.load_replies(str(solutions_path.resolve()))

    decoder = arc_decoder.ArcDecoder(dataset.split_multi_replies(), n_guesses=2)
    decoder.load_decoded_results(str(inference_dir))
    results = decoder.run_selection_algo()
    challenges = json.loads(args.data_path.read_text())
    expected_result_keys = sorted(
        f"{task_id}_{query_index}"
        for task_id in selected_keys
        for query_index in range(len(challenges[task_id]["test"]))
    )
    decoded_result_keys = sorted(decoder.decoded_results)
    result_keys = sorted(results)
    fallback_result_keys = sorted(set(expected_result_keys) - set(result_keys))
    submission = _build_submission(dataset, results)
    submission_path = output_dir / "submission.json"
    submission_path.write_text(json.dumps(_to_builtin(submission)))

    if modern_settings:
        executed_settings = {
            "settings_contract": "notebook_authoritative",
            "max_seq_length": int(settings.MAX_SEQ_LENGTH),
            "train_aug_count": int(settings.train_aug_count()),
            "inference_aug_count": int(settings.inference_aug_count()),
            "rescore_aug_count": int(settings.rescore_aug_count()),
            "ttt_group_size": settings.TTT_GROUP_SIZE,
            "inference_group_size": settings.INFERENCE_GROUP_SIZE,
            "kgmon_rescoring_mode": str(settings.KGMON_RESCORING_MODE),
            "selection_algorithm": str(settings.SELECTION_ALGORITHM),
        }
    else:
        executed_settings = {
            "settings_contract": "legacy_environment",
            "max_seq_length": int(os.getenv("NVARC_MAX_SEQ_LENGTH", "3072")),
            "train_aug_count": int(os.getenv("NVARC_TRAIN_AUGS", "8")),
            "inference_aug_count": int(os.getenv("NVARC_EVAL_AUGS", "2")),
            "rescore_aug_count": None,
            "ttt_group_size": None,
            "inference_group_size": None,
            "kgmon_rescoring_mode": None,
            "selection_algorithm": None,
        }

    effective_learning_rate, learning_rate_source = _effective_learning_rate(arc_solver, modern_settings)
    summary: dict[str, Any] = {
        "task_ids": selected_keys,
        "data_path": str(args.data_path.resolve()),
        "solutions_path": str(solutions_path.resolve()) if solutions_path else None,
        "prediction_only": solutions_path is None,
        "label_safety": {
            "solutions_file_opened": solutions_path is not None,
            "test_outputs_available_to_worker": False,
            "scored_in_prediction_process": solutions_path is not None,
            "solutions_opened_after_worker_returned": solutions_path is not None,
        },
        "model_path": args.model_path,
        "initial_adapter_path": os.getenv("NVARC_INITIAL_ADAPTER_PATH", ""),
        "puzzle_timeout": os.getenv("NVARC_PUZZLE_TIMEOUT", "0"),
        "output_dir": str(output_dir),
        "enable_embed_lora": os.getenv("NVARC_ENABLE_EMBED_LORA", "0"),
        "executed_settings": executed_settings,
        "train_aug_count": executed_settings["train_aug_count"],
        "eval_aug_count": executed_settings["inference_aug_count"],
        "learning_rate": effective_learning_rate,
        "learning_rate_source": learning_rate_source,
        "ttt_mode": os.getenv("NVARC_TTT_MODE", "normal"),
        "ttt_prompt_mode": os.getenv("NVARC_TTT_PROMPT_MODE", "normal"),
        "ttt_context_count": os.getenv("NVARC_TTT_CONTEXT_COUNT", ""),
        "ttt_support_subset_mode": os.getenv("NVARC_TTT_SUPPORT_SUBSET_MODE", "prefix"),
        "ttt_max_support_subsets": os.getenv("NVARC_TTT_MAX_SUPPORT_SUBSETS", "0"),
        "ttt_batch_size": os.getenv("NVARC_TTT_BATCH_SIZE", "1"),
        "ttt_gradient_accumulation_steps": os.getenv("NVARC_TTT_GRADIENT_ACCUMULATION_STEPS", "1"),
        "ttt_num_train_epochs": os.getenv("NVARC_TTT_NUM_TRAIN_EPOCHS", "1"),
        "ttt_group_augmented_batches": os.getenv("NVARC_TTT_GROUP_AUGMENTED_BATCHES", "0"),
        "ttt_sequential_sampler": os.getenv("NVARC_TTT_SEQUENTIAL_SAMPLER", "0"),
        "ttt_per_augmentation": os.getenv("NVARC_TTT_PER_AUGMENTATION", "0"),
        "ttt_per_aug_color_count": os.getenv("NVARC_TTT_PER_AUG_COLOR_COUNT", "2"),
        "ttt_per_aug_color_seed": os.getenv("NVARC_TTT_PER_AUG_COLOR_SEED", "1"),
        "ttt_per_aug_geometry_limit": os.getenv("NVARC_TTT_PER_AUG_GEOMETRY_LIMIT", "0"),
        "per_aug_inference_batch_size": os.getenv("NVARC_PER_AUG_INFERENCE_BATCH_SIZE", "4"),
        "inference_prompt_mode": os.getenv("NVARC_INFERENCE_PROMPT_MODE", "normal"),
        "inference_context_count": os.getenv("NVARC_INFERENCE_CONTEXT_COUNT", ""),
        "dfs_min_prob": os.getenv("NVARC_DFS_MIN_PROB", "0.2"),
        "elapsed_seconds": elapsed,
        "decoded_result_keys": decoded_result_keys,
        "result_keys": result_keys,
        "fallback_result_keys": fallback_result_keys,
        "expected_result_keys": expected_result_keys,
        "worker_queue_drained": worker_queue_drained,
        "runtime_errors": runtime_errors,
        "compatibility_adjustments": compatibility_adjustments,
        "run_valid": bool(
            not runtime_errors
            and decoded_result_keys == result_keys
            and sorted(set(result_keys) | set(fallback_result_keys)) == expected_result_keys
            and (not fallback_result_keys or worker_queue_drained)
        ),
        "score": dataset.validate_submission(submission) if solutions_path else None,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(_to_builtin(summary), indent=2))

    print(f"Notebook-style submission: {submission_path}")
    print(f"Notebook-style summary: {summary_path}")
    if summary["score"] is not None:
        print(f"Notebook-style score on selected tasks: {summary['score']:.6f}")
    if not summary["run_valid"]:
        raise RuntimeError(
            "NVARC run incomplete: decoded/result-plus-explicit-fallback coverage does not match the selected panel"
        )


if __name__ == "__main__":
    main()
