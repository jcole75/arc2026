#!/usr/bin/env python3
"""Evaluate a saved Qwen3.8 OPSD LoRA after permanently merging its weights.

This is a throughput confirmation for the frozen public dev8 OPSD screen.  It
loads the exact base model and saved adapter, merges the LoRA deltas into the
base weights with PEFT's safe merge, removes the adapter wrappers, and then
repeats the same deterministic direct-grid evaluation.  Development labels
are used only by the host-side scorer and are never added to model prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from scripts.train_qwen35_arc_text_lora import (
    _encode_examples,
    _evaluate,
    _load_json,
    _load_qwen_model,
    _probe_inference_batch_size,
)
import torch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _query_keys(evaluation: dict[str, Any]) -> list[tuple[str, int, int]]:
    rows = evaluation.get("rows_detail")
    if not isinstance(rows, list):
        raise ValueError("evaluation is missing rows_detail")
    return [
        (str(row.get("task_id")), int(row.get("test_index", -1)), int(row.get("view", -1)))
        for row in rows
    ]


def validate_frozen_inputs(
    protocol: dict[str, Any],
    reference: dict[str, Any],
) -> tuple[list[str], list[tuple[str, int, int]]]:
    """Validate task separation and the exact query order used by the prior screen."""
    if protocol.get("query_labels_used_for_training") is not False:
        raise ValueError("protocol does not assert label-safe training")
    train_ids = [str(value) for value in protocol.get("train_task_ids", [])]
    dev_ids = [str(value) for value in protocol.get("dev_task_ids", [])]
    if len(dev_ids) != 8 or len(set(dev_ids)) != 8:
        raise ValueError("protocol must contain exactly eight unique development tasks")
    if set(train_ids) & set(dev_ids):
        raise ValueError("training and development task IDs overlap")
    reference_keys = _query_keys(reference)
    if len(reference_keys) != 11 or len(set(reference_keys)) != 11:
        raise ValueError("reference must contain exactly eleven unique queries")
    if {task_id for task_id, _, _ in reference_keys} != set(dev_ids):
        raise ValueError("reference query tasks differ from the frozen development tasks")
    if any(view != 0 for _, _, view in reference_keys):
        raise ValueError("reference evaluation is not the frozen identity-view protocol")
    return dev_ids, reference_keys


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--reference-evaluation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--eval-max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-inference-batch-size", type=int, default=2)
    parser.add_argument("--batch-memory-fraction", type=float, default=0.98)
    parser.add_argument("--inference-probe-new-tokens", type=int, default=64)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is required")
    if not args.adapter_path.joinpath("adapter_model.safetensors").is_file():
        raise FileNotFoundError("adapter_model.safetensors is missing")
    protocol = _load_json(args.protocol)
    reference = _load_json(args.reference_evaluation)
    dev_ids, reference_keys = validate_frozen_inputs(protocol, reference)
    challenges = _load_json(args.challenges)
    solutions = _load_json(args.solutions)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_started = time.perf_counter()
    print(f"loading exact base model={args.model_path}", flush=True)
    model, tokenizer = _load_qwen_model(args.model_path, trust_remote_code=args.trust_remote_code)
    model.to(device)
    dev_examples, dev_stats = _encode_examples(
        tokenizer=tokenizer,
        challenges=challenges,
        solutions=solutions,
        task_ids=dev_ids,
        views=1,
        max_length=args.max_length,
        training=False,
    )
    encoded_keys = [(row.task_id, row.test_index, row.view) for row in dev_examples]
    if encoded_keys != reference_keys:
        raise RuntimeError("encoded query order differs from the frozen reference")

    from peft import PeftModel

    print(f"loading adapter={args.adapter_path}", flush=True)
    peft_model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=False)
    merge_started = time.perf_counter()
    model = peft_model.merge_and_unload(safe_merge=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    merge_seconds = time.perf_counter() - merge_started
    if hasattr(model, "peft_config"):
        raise RuntimeError("PEFT adapter wrappers remain after merge_and_unload")
    print(f"opsd_adapter_merged=true merge_seconds={merge_seconds:.3f}", flush=True)

    probe = _probe_inference_batch_size(
        model,
        tokenizer,
        dev_examples,
        device,
        probe_new_tokens=min(args.eval_max_new_tokens, args.inference_probe_new_tokens),
        max_batch_size=args.max_inference_batch_size,
        memory_fraction=args.batch_memory_fraction,
    )
    batch_size = int(probe["selected_batch_size"])
    evaluation = _evaluate(
        model,
        tokenizer,
        dev_examples,
        device,
        args.eval_max_new_tokens,
        label="opsd-merged-dev8",
        progress_every=1,
        batch_size=batch_size,
    )
    if _query_keys(evaluation) != reference_keys:
        raise RuntimeError("merged evaluation query order differs from the reference")
    reference_elapsed = float(reference.get("elapsed_seconds", 0.0))
    result = {
        "status": "complete",
        "objective": "opsd_merged_adapter_throughput_confirmation",
        "query_labels_used_for_training": False,
        "development_labels_in_model_prompt": False,
        "adapter_merged": True,
        "dev_task_ids": dev_ids,
        "dev_query_count": len(reference_keys),
        "dev_stats": dev_stats,
        "inference_probe": probe,
        "inference_batch_size": batch_size,
        "merge_seconds": merge_seconds,
        "reference": {
            "exact_rows": int(reference.get("exact_rows", -1)),
            "exact_tasks": int(reference.get("exact_tasks", -1)),
            "elapsed_seconds": reference_elapsed,
            "generated_tokens": int(reference.get("generated_tokens", 0)),
        },
        "merged_evaluation": evaluation,
        "quality_delta_exact_rows": int(evaluation["exact_rows"]) - int(reference.get("exact_rows", -1)),
        "quality_delta_exact_tasks": int(evaluation["exact_tasks"])
        - int(reference.get("exact_tasks", -1)),
        "evaluation_speedup_vs_reference": (
            reference_elapsed / float(evaluation["elapsed_seconds"])
            if reference_elapsed > 0 and float(evaluation["elapsed_seconds"]) > 0
            else None
        ),
        "elapsed_seconds": time.perf_counter() - total_started,
        "provenance": {
            "script_sha256": _sha256(Path(__file__)),
            "adapter_model_sha256": _sha256(args.adapter_path / "adapter_model.safetensors"),
            "adapter_config_sha256": _sha256(args.adapter_path / "adapter_config.json"),
            "protocol_sha256": _sha256(args.protocol),
            "reference_evaluation_sha256": _sha256(args.reference_evaluation),
            "challenges_sha256": _sha256(args.challenges),
            "solutions_sha256": _sha256(args.solutions),
        },
    }
    _atomic_json(args.output_dir / "run.json", result)
    (args.output_dir / "COMPLETE").write_text("complete\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
