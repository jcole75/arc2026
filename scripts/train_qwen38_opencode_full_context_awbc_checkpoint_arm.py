#!/usr/bin/env python3
"""Train one bounded Qwen3.8 LoRA on exact production OpenCode actions.

The corpus contains complete, immutable OpenCode conversations. Loss is
applied only to the final native write/edit call and termination; free-form
reasoning and content from that captured assistant turn are removed on a deep
copy. A corpus-only preflight validates every identity, rendering boundary,
and token count without importing Torch or touching CUDA.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any


SCHEMA = "qwen38-opencode-full-context-awbc-checkpoint-arm-v3"
PLAN_SCHEMA = "qwen38-opencode-full-context-awbc-sweep-v3"
CORPUS_SCHEMA = "qwen38-opencode-full-context-action-bc-train-bundle-v1"
CORPUS_OBJECTIVE = "full_context_native_mutation_productive_action_bc"
TOOL_SCHEMA_SHA256 = "161ca0b3804b7fe8ebe5de085d1e6c9dfa87778e377ccd16f91c7e9b15eabc1e"
MAX_LENGTH = 65_536
SEED = 20_260_902
LORA_R = 4
LORA_ALPHA = 8
LORA_DROPOUT = 0.05
WEIGHT_DECAY = 0.0
GRADIENT_ACCUMULATION_STEPS = 2
CHECKPOINTS = [2, 4, 9]
MODEL_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
MODEL_MARKER_SHA256 = "4cf6055c19b49b0b885f4b2eaa2ae3b7bf46be00cef6f18782e16b8f55d6a962"
TOKENIZER_FILES = {
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "tokenizer_config.json": "529f30018c36dca5387c99b5edf368287f386f2c32d3790aa7141956bc5119fa",
    "chat_template.jinja": "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce",
}


@dataclass(frozen=True)
class Example:
    task_id: str
    split: str
    input_ids: list[int]
    labels: list[int]
    token_count: int
    assistant_tokens: int
    raw_advantage_weight: float
    normalized_advantage_weight: float
    example_sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid JSON: {path}") from exc


def durable_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def verify_sha256s(root: Path, expected_manifest_sha256: str) -> None:
    manifest_path = root / "SHA256SUMS"
    if sha256_file(manifest_path) != expected_manifest_sha256:
        raise RuntimeError("corpus SHA256SUMS identity mismatch")
    seen: set[str] = set()
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*").removeprefix("./")
        if relative in seen or relative == "SHA256SUMS" or relative.startswith("/") or ".." in Path(relative).parts:
            raise RuntimeError(f"unsafe or duplicate corpus manifest entry: {relative}")
        seen.add(relative)
        path = root / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise RuntimeError(f"corpus file identity mismatch: {relative}")
    if seen != {
        "action_only_tokenization_audit.json",
        "manifest.json",
        "train.jsonl",
    }:
        raise RuntimeError(f"unexpected corpus manifest entries: {sorted(seen)}")


def verify_tokenizer(tokenizer_path: Path) -> None:
    for relative, expected in TOKENIZER_FILES.items():
        path = tokenizer_path / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"pinned served-tokenizer identity mismatch: {relative}")


def check_model(model_path: Path, tokenizer: Any) -> dict[str, Any]:
    marker = model_path / "SNAPSHOT_COMPLETE.json"
    if not marker.is_file() or sha256_file(marker) != MODEL_MARKER_SHA256:
        raise RuntimeError("model snapshot marker mismatch")
    config = load_json(model_path / "config.json")
    if config.get("model_type") != "qwen3_5" or config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise RuntimeError("model architecture mismatch")
    text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    vocab_size = int(text_config.get("vocab_size") or 0)
    if vocab_size < len(tokenizer):
        raise RuntimeError(f"model vocabulary {vocab_size} cannot represent tokenizer length {len(tokenizer)}")
    for name in ("eos_token_id", "pad_token_id"):
        tokenizer_value = getattr(tokenizer, name)
        model_value = text_config.get(name)
        if model_value is None:
            continue
        model_values = model_value if isinstance(model_value, list) else [model_value]
        if tokenizer_value not in model_values:
            raise RuntimeError(f"model/tokenizer {name} mismatch")
    return {
        "model_vocab_size": vocab_size,
        "tokenizer_length": len(tokenizer),
        "tokenizer_vocab_size": int(tokenizer.vocab_size),
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }


def verifier_rank(vector: dict[str, Any]) -> tuple[int, int, float]:
    return (
        int(bool(vector.get("passed"))),
        int(vector.get("pair_passes") or 0),
        float(vector.get("mean_pair_cell_accuracy") or 0.0),
    )


def expected_selection_and_weight(metadata: dict[str, Any]) -> tuple[str, float]:
    before = metadata.get("before_verifier") or {}
    after = metadata.get("after_verifier") or {}
    before_rank = verifier_rank(before)
    after_rank = verifier_rank(after)
    before_bytes = int(metadata.get("before_solver_bytes") or 0)
    after_bytes = int(metadata.get("after_solver_bytes") or 0)
    if after_rank > before_rank:
        pair_gain = max(0, after_rank[1] - before_rank[1])
        accuracy_gain = max(0.0, after_rank[2] - before_rank[2])
        new_full_pass = after_rank[0] > before_rank[0]
        brevity_bonus = min(1.0, 1024.0 / max(1024, after_bytes)) if after_rank[0] else 0.0
        weight = 1.0 + 2.0 * pair_gain + accuracy_gain + 4.0 * new_full_pass + brevity_bonus
        return "verifier_improvement", round(weight, 6)
    if before_rank[0] and after_rank[0] and 0 < after_bytes < before_bytes:
        saved_fraction = 1.0 - after_bytes / before_bytes
        return "shorter_full_pass", round(1.0 + min(2.0, 4.0 * saved_fraction), 6)
    raise ValueError("row does not improve the training-only verifier")


def action_hashes(message: dict[str, Any]) -> list[str]:
    hashes = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") if isinstance(call, dict) else None
        arguments = function.get("arguments") if isinstance(function, dict) else None
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if (
            not isinstance(function, dict)
            or not isinstance(function.get("name"), str)
            or not isinstance(arguments, dict)
        ):
            raise ValueError("invalid final assistant tool call")
        hashes.append(canonical_sha256({"tool": function["name"], "arguments": arguments}))
    return hashes


def normalized_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rendered = copy.deepcopy(messages)
    for message in rendered:
        calls = message.get("tool_calls")
        if calls is None:
            continue
        if not isinstance(calls, list):
            raise ValueError("tool_calls must be a list")
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                raise ValueError("tool call lacks function object")
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("tool-call arguments must be a JSON object")
            function["arguments"] = arguments
    return rendered


def normalized_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for tool in copy.deepcopy(tools):
        function = tool.get("function") if isinstance(tool, dict) else None
        if tool.get("type") != "function" or not isinstance(function, dict):
            raise ValueError("unsupported OpenAI tool schema")
        if set(function) != {"name", "description", "parameters"}:
            raise ValueError("unexpected function-tool fields")
        result.append(
            {
                "type": "function",
                "function": {
                    "name": function["name"],
                    "description": function["description"],
                    "parameters": function["parameters"],
                },
            }
        )
    return result


def action_only_message(message: dict[str, Any]) -> dict[str, Any]:
    """Remove free-form final-turn text while retaining exact native actions."""
    result = copy.deepcopy(message)
    if result.get("role") != "assistant" or not result.get("tool_calls"):
        raise ValueError("final assistant message must contain native tool calls")
    result["content"] = ""
    result.pop("reasoning", None)
    result.pop("reasoning_content", None)
    return result


def render_chat(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
) -> str:
    """Render with the same Jinja contract as the captured vLLM endpoint."""
    from jinja2 import Environment

    environment = Environment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(message: str) -> None:
        raise ValueError(message)

    def tojson(
        value: Any,
        ensure_ascii: bool = False,
        indent: int | None = None,
        separators: tuple[str, str] | None = None,
        sort_keys: bool = False,
    ) -> str:
        return json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    environment.globals["raise_exception"] = raise_exception
    environment.filters["items"] = lambda value: value.items()
    environment.filters["tojson"] = tojson
    template = environment.from_string(tokenizer.chat_template)
    return template.render(
        messages=messages,
        tools=tools,
        enable_thinking=True,
        reasoning_effort="xhigh",
        preserve_thinking=True,
        add_generation_prompt=add_generation_prompt,
        add_vision_id=False,
        bos_token=tokenizer.bos_token,
        eos_token=tokenizer.eos_token,
    )


def read_rows(corpus: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = load_json(corpus / "manifest.json")
    if (
        manifest.get("schema_version") != CORPUS_SCHEMA
        or manifest.get("status") != "PASS"
        or manifest.get("objective") != CORPUS_OBJECTIVE
        or manifest.get("target", {}).get("reasoning_supervised") is not False
        or manifest.get("target", {}).get("tool_call_ids_supervised") is not False
        or manifest.get("label_safety", {}).get("validation_rows_present") is not False
        or manifest.get("label_safety", {}).get("validation_actions_present") is not False
        or manifest.get("label_safety", {}).get("validation_response_hashes_present") is not False
        or manifest.get("label_safety", {}).get("query_labels_present") is not False
        or manifest.get("label_safety", {}).get("test_outputs_present") is not False
    ):
        raise RuntimeError("full-context corpus contract failed")
    rows: list[dict[str, Any]] = []
    task_ids: set[str] = set()
    path = corpus / "train.jsonl"
    if sha256_file(path) != manifest.get("files", {}).get(path.name):
        raise RuntimeError("training split hash mismatch")
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        label = f"train[{index}]"
        messages = row.get("messages")
        tools = row.get("tools")
        metadata = row.get("metadata") or {}
        task_id = metadata.get("task_id")
        if (
            not isinstance(messages, list)
            or len(messages) < 3
            or messages[-1].get("role") != "assistant"
            or not isinstance(tools, list)
            or len(tools) != 9
            or canonical_sha256(tools) != TOOL_SCHEMA_SHA256
            or not isinstance(task_id, str)
            or not task_id
            or metadata.get("split") != "train"
        ):
            raise ValueError(f"{label}: row structure mismatch")
        if task_id in json.dumps(messages, ensure_ascii=False, sort_keys=True):
            raise ValueError(f"{label}: task ID leaked into messages")
        if canonical_sha256({"messages": messages, "tools": tools}) != metadata.get("example_sha256"):
            raise ValueError(f"{label}: example identity mismatch")
        if Counter(action_hashes(messages[-1])) != Counter(metadata.get("action_sha256s") or []):
            raise ValueError(f"{label}: final action identity mismatch")
        selection_reason, expected_weight = expected_selection_and_weight(metadata)
        weight = float(row.get("advantage_weight") or 0.0)
        if metadata.get("selection_reason") != selection_reason or not math.isclose(
            weight, expected_weight, abs_tol=1e-6
        ):
            raise ValueError(f"{label}: selection or advantage weight mismatch")
        row["split"] = "train"
        task_ids.add(task_id)
        rows.append(row)
    counts = manifest.get("counts") or {}
    if len(rows) != int(counts.get("examples") or -1) or len(task_ids) != int(counts.get("tasks") or -1):
        raise RuntimeError("corpus counts mismatch")
    return rows, manifest


def encode_row(
    tokenizer: Any,
    row: dict[str, Any],
    training_mean_effective_weight: float,
    task_frequency: Counter[str],
) -> Example:
    messages = normalized_messages(row["messages"])
    tools = normalized_tools(row["tools"])
    prefix = render_chat(tokenizer, messages[:-1], tools, add_generation_prompt=True)
    target_message = action_only_message(messages[-1])
    full = render_chat(
        tokenizer,
        [*messages[:-1], target_message],
        tools,
        add_generation_prompt=False,
    )
    if not full.startswith(prefix):
        raise RuntimeError("assistant conversation does not preserve rendered prefix")
    suffix = full[len(prefix) :]
    prefix_ids = list(map(int, tokenizer(prefix, add_special_tokens=False).input_ids))
    action_ids = list(map(int, tokenizer(suffix, add_special_tokens=False).input_ids))
    input_ids = [*prefix_ids, *action_ids]
    if tokenizer.decode(input_ids, skip_special_tokens=False) != full:
        raise RuntimeError("separate prompt/action encoding drift")
    if len(input_ids) > MAX_LENGTH:
        raise ValueError(f"sequence exceeds {MAX_LENGTH}: {len(input_ids)}")
    labels = [-100] * len(prefix_ids) + action_ids
    assistant_tokens = len(action_ids)
    if assistant_tokens <= 0:
        raise ValueError("final action-only target is empty")
    metadata = row["metadata"]
    usage = metadata.get("usage") or {}
    if len(prefix_ids) != int(usage.get("prompt_tokens") or -1):
        raise RuntimeError("captured prompt-token accounting mismatch")
    raw_weight = float(row["advantage_weight"])
    effective_weight = raw_weight / task_frequency[metadata["task_id"]]
    return Example(
        task_id=metadata["task_id"],
        split=row["split"],
        input_ids=input_ids,
        labels=labels,
        token_count=len(input_ids),
        assistant_tokens=assistant_tokens,
        raw_advantage_weight=raw_weight,
        normalized_advantage_weight=effective_weight / training_mean_effective_weight,
        example_sha256=metadata["example_sha256"],
    )


def check_tokenization_audit(path: Path, expected_sha256: str) -> dict[str, Any]:
    if sha256_file(path) != expected_sha256:
        raise RuntimeError("tokenization audit identity mismatch")
    audit = load_json(path)
    if (
        audit.get("status") != "PASS"
        or audit.get("protocol") != "qwen38-opencode-full-context-action-only-tokenization-audit-v1"
        or audit.get("max_context") != MAX_LENGTH
        or audit.get("counts", {}).get("rows") != 18
        or audit.get("counts", {}).get("train_rows") != 18
        or audit.get("counts", {}).get("train_tasks") != 15
        or audit.get("counts", {}).get("validation_rows") != 0
        or audit.get("counts", {}).get("validation_tasks") != 0
        or audit.get("counts", {}).get("over_context_rows") != 0
        or audit.get("render_contract", {}).get("enable_thinking") is not True
        or audit.get("render_contract", {}).get("reasoning_effort") != "xhigh"
        or audit.get("render_contract", {}).get("preserve_thinking") is not True
        or audit.get("target_contract", {}).get("final_content_removed") is not True
        or audit.get("target_contract", {}).get("final_reasoning_removed") is not True
        or audit.get("target_contract", {}).get("tool_call_ids_supervised") is not False
    ):
        raise RuntimeError("tokenization audit contract failed")
    return audit


def check_plan(
    path: Path,
    *,
    arm_id: str,
    learning_rate: float,
    corpus_manifest_sha256: str,
    tokenization_audit_sha256: str,
) -> tuple[dict[str, Any], str]:
    plan = load_json(path)
    if plan.get("schema_version") != PLAN_SCHEMA or plan.get("status") != "preregistered":
        raise RuntimeError("unexpected or non-preregistered plan")
    arms = {arm.get("id"): arm for arm in plan.get("checkpointed_arms") or []}
    arm = arms.get(arm_id)
    if not isinstance(arm, dict) or arm.get("learning_rate") != learning_rate:
        raise RuntimeError("training arm mismatch")
    training = plan.get("training") or {}
    expected_training = {
        "max_sequence_length": MAX_LENGTH,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "checkpoints": CHECKPOINTS,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "weight_decay": WEIGHT_DECAY,
        "action_only_final_turn_loss": True,
        "task_balanced_weighting": True,
        "selective_logits": True,
    }
    if any(training.get(key) != value for key, value in expected_training.items()):
        raise RuntimeError("training plan mismatch")
    corpus = plan.get("corpus") or {}
    tokenizer = plan.get("tokenizer") or {}
    model = plan.get("model") or {}
    if (
        corpus.get("sha256sums_sha256") != corpus_manifest_sha256
        or corpus.get("objective") != CORPUS_OBJECTIVE
        or corpus.get("train_examples") != 18
        or corpus.get("train_tasks") != 15
        or corpus.get("validation_rows_present") is not False
        or corpus.get("validation_actions_present") is not False
        or corpus.get("validation_response_hashes_present") is not False
        or tokenizer.get("tokenization_audit_sha256") != tokenization_audit_sha256
        or tokenizer.get("files") != TOKENIZER_FILES
        or model.get("revision") != MODEL_REVISION
        or model.get("snapshot_marker_sha256") != MODEL_MARKER_SHA256
    ):
        raise RuntimeError("plan identity binding mismatch")
    validation_generation = plan.get("validation_generation") or {}
    if (
        validation_generation.get("contexts") != 5
        or validation_generation.get("tasks") != 5
        or validation_generation.get("task_disjoint_from_training") is not True
        or validation_generation.get("final_assistant_responses_present") is not False
        or validation_generation.get("target_actions_present") is not False
        or validation_generation.get("mounted_by_training_process") is not False
        or validation_generation.get("verification_feedback_returned_to_model") is not False
    ):
        raise RuntimeError("validation-generation separation mismatch")
    safety = plan.get("label_safety") or {}
    for key in ("query_labels_used", "evaluation_labels_used", "evaluation_time_adaptation"):
        if safety.get(key) is not False:
            raise RuntimeError(f"plan label-safety mismatch: {key}")
    for key in (
        "validation_rows_mounted_by_training",
        "validation_actions_mounted_by_training",
        "validation_response_hashes_mounted_by_training",
    ):
        if safety.get(key) is not False:
            raise RuntimeError(f"plan validation isolation mismatch: {key}")
    return plan, sha256_file(path)


def verify_examples_against_audit(examples: list[Example], audit: dict[str, Any], plan: dict[str, Any]) -> None:
    audit_rows = {(row["split"], row["task_id"], row["example_sha256"]): row for row in audit.get("details") or []}
    if len(audit_rows) != len(examples):
        raise RuntimeError("tokenization audit row count mismatch")
    for example in examples:
        key = (example.split, example.task_id, example.example_sha256)
        row = audit_rows.get(key)
        if row is None:
            raise RuntimeError(f"example missing from tokenization audit: {key}")
        if row.get("total_tokens") != example.token_count or row.get("action_tokens") != example.assistant_tokens:
            raise RuntimeError(f"example token count drift: {key}")
    accounting = plan.get("token_accounting") or {}
    expected = {
        "rows": len(examples),
        "maximum_tokens": max(example.token_count for example in examples),
        "action_maximum_tokens": max(example.assistant_tokens for example in examples),
        "over_context_rows": 0,
    }
    if any(accounting.get(key) != value for key, value in expected.items()):
        raise RuntimeError("preregistered token accounting mismatch")


def selective_loss(model: Any, example: Example, device: Any) -> Any:
    import torch
    import torch.nn.functional as functional

    ids = torch.tensor([example.input_ids], dtype=torch.long, device=device)
    labels = torch.tensor([example.labels], dtype=torch.long, device=device)
    label_positions = torch.nonzero(labels[0] != -100, as_tuple=False).flatten()
    label_positions = label_positions[label_positions > 0]
    if int(label_positions.numel()) != example.assistant_tokens:
        raise RuntimeError("assistant label-position mismatch")
    logit_positions = label_positions - 1
    targets = labels[0, label_positions].contiguous()
    outputs = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
        logits_to_keep=logit_positions,
    )
    logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
    if tuple(logits.shape[:2]) != (1, example.assistant_tokens):
        raise RuntimeError(f"selective-logit shape mismatch: {tuple(logits.shape)}")
    return functional.cross_entropy(logits[0].float(), targets, reduction="mean")


def interleaved_length_bucket_order(examples: list[Example]) -> list[int]:
    """Return one deterministic epoch interleaving short, medium, and long rows."""
    ordered = sorted(range(len(examples)), key=lambda index: examples[index].token_count)
    bucket_size = math.ceil(len(ordered) / 3)
    buckets = [ordered[offset : offset + bucket_size] for offset in range(0, len(ordered), bucket_size)]
    rng = random.Random(SEED)
    for bucket in buckets:
        rng.shuffle(bucket)
    result: list[int] = []
    for position in range(max(map(len, buckets))):
        for bucket in buckets:
            if position < len(bucket):
                result.append(bucket[position])
    if sorted(result) != list(range(len(examples))):
        raise RuntimeError("length-bucket schedule is not a single complete epoch")
    return result


def linear_targets(model: Any) -> list[str]:
    import torch

    targets: set[str] = set()
    for name, module in model.named_modules():
        lowered = name.lower()
        leaf = name.rsplit(".", 1)[-1]
        if (
            isinstance(module, torch.nn.Linear)
            and leaf not in {"lm_head", "embed_tokens", "classifier"}
            and not any(marker in lowered for marker in ("vision", "visual", "projector", "merger", "mtp"))
        ):
            targets.add(leaf)
    if not targets:
        raise RuntimeError("no text-only Linear LoRA targets discovered")
    return sorted(targets)


def load_model(model_path: Path, trust_remote_code: bool) -> Any:
    import torch

    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

        model_class = Qwen3_5ForConditionalGeneration
    except (ImportError, AttributeError):
        from transformers import AutoModelForCausalLM

        model_class = AutoModelForCausalLM
    return model_class.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )


def enable_checkpointing(model: Any) -> None:
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model-path", type=Path, required=True)
    result.add_argument("--tokenizer-path", type=Path, required=True)
    result.add_argument("--corpus", type=Path, required=True)
    result.add_argument("--expected-corpus-manifest-sha256", required=True)
    result.add_argument("--tokenization-audit-path", type=Path, required=True)
    result.add_argument("--expected-tokenization-audit-sha256", required=True)
    result.add_argument("--plan-path", type=Path, required=True)
    result.add_argument("--arm-id", required=True)
    result.add_argument("--learning-rate", type=float, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--progress-path", type=Path, required=True)
    result.add_argument("--corpus-preflight-only", action="store_true")
    result.add_argument("--preflight-only", action="store_true")
    result.add_argument("--trust-remote-code", action="store_true")
    return result


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0912, PLR0915
    args = parser().parse_args(argv)
    if args.corpus_preflight_only and args.preflight_only:
        raise ValueError("choose only one preflight mode")
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output_dir}")
    if args.learning_rate <= 0:
        raise ValueError("learning rate must be positive")
    verify_sha256s(args.corpus, args.expected_corpus_manifest_sha256)
    rows, corpus_manifest = read_rows(args.corpus)
    verify_tokenizer(args.tokenizer_path)
    embedded_audit_path = args.corpus / "action_only_tokenization_audit.json"
    if args.tokenization_audit_path.resolve() != embedded_audit_path.resolve():
        raise RuntimeError("tokenization audit must be the corpus-embedded sealed artifact")
    audit = check_tokenization_audit(
        embedded_audit_path,
        args.expected_tokenization_audit_sha256,
    )
    plan, plan_sha256 = check_plan(
        args.plan_path,
        arm_id=args.arm_id,
        learning_rate=args.learning_rate,
        corpus_manifest_sha256=args.expected_corpus_manifest_sha256,
        tokenization_audit_sha256=args.expected_tokenization_audit_sha256,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path,
        local_files_only=True,
        trust_remote_code=True,
    )
    training_rows = rows
    task_frequency = Counter(row["metadata"]["task_id"] for row in rows)
    training_effective_weights = [
        float(row["advantage_weight"]) / task_frequency[row["metadata"]["task_id"]] for row in training_rows
    ]
    training_mean_effective_weight = sum(training_effective_weights) / len(training_effective_weights)
    examples = [encode_row(tokenizer, row, training_mean_effective_weight, task_frequency) for row in rows]
    verify_examples_against_audit(examples, audit, plan)
    training = examples
    longest = max(examples, key=lambda example: example.token_count)
    model_compatibility = None
    if not args.corpus_preflight_only:
        model_compatibility = check_model(args.model_path, tokenizer)
    preflight = {
        "status": "PASS",
        "schema_version": SCHEMA,
        "arm_id": args.arm_id,
        "plan_sha256": plan_sha256,
        "trainer_sha256": sha256_file(Path(__file__)),
        "corpus_manifest_sha256": args.expected_corpus_manifest_sha256,
        "corpus_identity_sha256": sha256_file(args.corpus / "manifest.json"),
        "corpus_objective": corpus_manifest["objective"],
        "tokenization_audit_sha256": args.expected_tokenization_audit_sha256,
        "tokenizer_files": TOKENIZER_FILES,
        "training_examples": len(training),
        "training_tasks": len({example.task_id for example in training}),
        "validation_examples_mounted": 0,
        "validation_targets_mounted": False,
        "longest_task_id": longest.task_id,
        "longest_tokens": longest.token_count,
        "longest_action_tokens": longest.assistant_tokens,
        "training_mean_effective_weight": training_mean_effective_weight,
        "action_only_final_turn_loss": True,
        "final_reasoning_supervised": False,
        "task_balanced_weighting": True,
        "selective_logits": True,
        "checkpoints": CHECKPOINTS,
        "model_checked": not args.corpus_preflight_only,
        "model_tokenizer_compatibility": model_compatibility,
        "cuda_touched": False,
    }
    print(json.dumps({"event": "preflight", **preflight}, sort_keys=True), flush=True)
    if args.corpus_preflight_only or args.preflight_only:
        return 0

    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required")
    args.output_dir.mkdir(parents=True)
    durable_json(args.output_dir / "preflight.json", preflight)
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    model = load_model(args.model_path, args.trust_remote_code)
    model.to(device)

    from peft import LoraConfig, TaskType, get_peft_model

    targets = linear_targets(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=targets,
        ),
    )
    enable_checkpointing(model)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=WEIGHT_DECAY)
    order = interleaved_length_bucket_order(training)
    if len(order) != CHECKPOINTS[-1] * GRADIENT_ACCUMULATION_STEPS:
        raise RuntimeError("training corpus does not equal one planned task-balanced epoch")
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    trace = []
    checkpoint_receipts = []
    for update in range(1, CHECKPOINTS[-1] + 1):
        optimizer.zero_grad(set_to_none=True)
        microstep_rows = []
        for accumulation_index in range(GRADIENT_ACCUMULATION_STEPS):
            order_index = (update - 1) * GRADIENT_ACCUMULATION_STEPS + accumulation_index
            example = training[order[order_index]]
            raw_loss = selective_loss(model, example, device)
            weighted_loss = raw_loss * example.normalized_advantage_weight
            if not bool(torch.isfinite(weighted_loss).all()):
                raise RuntimeError(f"non-finite loss at update {update} accumulation {accumulation_index}")
            (weighted_loss / GRADIENT_ACCUMULATION_STEPS).backward()
            microstep_rows.append(
                {
                    "accumulation_index": accumulation_index,
                    "task_id": example.task_id,
                    "example_sha256": example.example_sha256,
                    "tokens": example.token_count,
                    "action_tokens": example.assistant_tokens,
                    "raw_loss": float(raw_loss.detach().float().cpu()),
                    "weighted_loss": float(weighted_loss.detach().float().cpu()),
                    "normalized_advantage_weight": example.normalized_advantage_weight,
                }
            )
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0).detach().cpu())
        optimizer.step()
        trace_row = {
            "update": update,
            "microsteps": microstep_rows,
            "gradient_norm": gradient_norm,
            "learning_rate": args.learning_rate,
            "elapsed_seconds": time.perf_counter() - started,
        }
        trace.append(trace_row)
        durable_json(
            args.progress_path,
            {"status": "running", "phase": "optimizer_update", "arm_id": args.arm_id, **trace_row},
        )
        print(json.dumps({"event": "optimizer_update", **trace_row}, sort_keys=True), flush=True)
        if update in CHECKPOINTS:
            checkpoint = args.output_dir / f"checkpoint-{update}"
            checkpoint.mkdir()
            model.save_pretrained(checkpoint / "adapter")
            checkpoint_receipt = {
                "status": "complete",
                "arm_id": args.arm_id,
                "update": update,
                "optimizer_updates_completed": update,
                "training_microsteps_completed": update * GRADIENT_ACCUMULATION_STEPS,
                "validation_examples_mounted": 0,
                "validation_targets_mounted": False,
                "selection_metric_computed": False,
                "promotion": False,
            }
            durable_json(
                checkpoint / "metrics.json",
                checkpoint_receipt,
            )
            checkpoint_receipts.append(checkpoint_receipt)
            model.train()
    torch.cuda.synchronize(device)
    peak_memory_mib = torch.cuda.max_memory_allocated(device) / 2**20
    tokenizer.save_pretrained(args.output_dir / "tokenizer")
    durable_json(args.output_dir / "loss.json", {"status": "complete", "trace": trace})
    durable_json(
        args.output_dir / "checkpoint_receipts.json",
        {
            "status": "complete",
            "validation_examples_mounted": 0,
            "validation_targets_mounted": False,
            "selection_metric_computed": False,
            "checkpoints": checkpoint_receipts,
        },
    )
    import peft
    import transformers

    durable_json(
        args.output_dir / "training_receipt.json",
        {
            "status": "complete",
            "schema_version": SCHEMA,
            "arm_id": args.arm_id,
            "plan_sha256": plan_sha256,
            "trainer_sha256": sha256_file(Path(__file__)),
            "corpus_manifest_sha256": args.expected_corpus_manifest_sha256,
            "tokenization_audit_sha256": args.expected_tokenization_audit_sha256,
            "model_revision": MODEL_REVISION,
            "model_marker_sha256": MODEL_MARKER_SHA256,
            "tokenizer_files": TOKENIZER_FILES,
            "training_examples": len(training),
            "training_tasks": len({example.task_id for example in training}),
            "validation_examples_mounted": 0,
            "validation_targets_mounted": False,
            "training_mean_effective_weight": training_mean_effective_weight,
            "hyperparameters": {
                "learning_rate": args.learning_rate,
                "weight_decay": WEIGHT_DECAY,
                "lora_r": LORA_R,
                "lora_alpha": LORA_ALPHA,
                "lora_dropout": LORA_DROPOUT,
                "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
                "checkpoints": CHECKPOINTS,
                "seed": SEED,
                "max_length": MAX_LENGTH,
                "action_only_final_turn_loss": True,
                "final_reasoning_supervised": False,
                "task_balanced_weighting": True,
                "selective_logits": True,
            },
            "lora_target_modules": targets,
            "peak_memory_mib": peak_memory_mib,
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
            },
            "label_safety": {
                "query_labels_used": False,
                "evaluation_labels_used": False,
                "training_demonstration_verifier_weights_only": True,
                "validation_rows_present_in_training_bundle": False,
                "validation_actions_present_in_training_bundle": False,
                "validation_response_hashes_present_in_training_bundle": False,
                "action_only_final_turn_loss": True,
                "source_tasks_not_unbiased_evaluation": True,
            },
            "selection": {
                "computed_during_training": False,
                "requires_separate_generation_and_demonstration_verification": True,
                "promotion": False,
            },
        },
    )
    if any(not math.isfinite(microstep["weighted_loss"]) for row in trace for microstep in row["microsteps"]):
        raise RuntimeError("non-finite training trace")
    durable_json(
        args.progress_path,
        {
            "status": "complete",
            "phase": "artifact_complete",
            "arm_id": args.arm_id,
            "output_dir": str(args.output_dir),
            "elapsed_seconds": time.perf_counter() - started,
        },
    )
    (args.output_dir / "COMPLETE").write_text(
        f"arm_id={args.arm_id}\ntrainer_sha256={sha256_file(Path(__file__))}\n",
        encoding="utf-8",
    )
    del model
    torch.cuda.empty_cache()
    gc.collect()
    print(json.dumps({"event": "complete", "arm_id": args.arm_id}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
