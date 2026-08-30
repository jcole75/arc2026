#!/usr/bin/env python3
"""Fresh-load parity audit for the Qwen3.8 OPSD curve archives.

This is a post-terminal audit only.  It fresh-loads the exact base model for
step 0 and each saved LoRA adapter (steps 5, 15, and 50), evaluates every
adapter after ``merge_and_unload`` on the frozen eleven-query public
development panel, and compares those outputs with the archived in-process
evaluations.  The explicitly selected checkpoint is also evaluated once with
PEFT wrappers active, to diagnose the dynamic-LoRA path.  No training,
holdout data, or service restart is performed by this script.

The ARC development solutions are read by the host-side scorer through the
same ``_encode_examples`` helper used by the trainer.  They are never placed
in the model prompt.  The script therefore records the label-safe contract
explicitly in its output and refuses a protocol that does not assert it.

Example (run on a GH200 after both immutable archives exist)::

    python scripts/audit_qwen38_opsd_freshload_parity.py \
      --archive /media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_curve_..._gh200a_20260829 \
      --archive /media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_curve_..._gh200b_20260829 \
      --model-path /lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829 \
      --challenges /home/ubuntu/arc2026/data/arc-agi-2_training_challenges.json \
      --solutions /home/ubuntu/arc2026/data/arc-agi-2_training_solutions.json \
      --selected-checkpoint 15 \
      --output /media/jcole75/8T/arc2026-runs/qwen38_opsd_freshload_parity.json

The archive and output paths are intentionally explicit so this audit cannot
silently select a stale run.  It must be run on an idle evaluation host; it
does not inspect or alter systemd, Docker, vLLM, or any live process.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import torch


# Make direct ``python scripts/...`` invocation work in addition to
# ``PYTHONPATH=. python ...``.  This only affects module lookup; it never
# changes the files or services under audit.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_qwen35_arc_text_lora import (  # noqa: E402
    _encode_examples,
    _evaluate,
    _load_json,
    _load_qwen_model,
)


CHECKPOINTS = (5, 15, 50)
EXPECTED_TASK_COUNT = 8
EXPECTED_QUERY_COUNT = 11
EVAL_KEYS = (
    "rows",
    "exact_rows",
    "parse_rows",
    "tasks",
    "exact_tasks",
    "generated_tokens",
    "capped_rows",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_object(path: Path) -> dict[str, Any]:
    value = _load_json(path)
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def _query_keys(evaluation: dict[str, Any]) -> list[tuple[str, int, int]]:
    rows = evaluation.get("rows_detail")
    if not isinstance(rows, list):
        raise ValueError("evaluation is missing rows_detail")
    keys: list[tuple[str, int, int]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("evaluation contains a non-object row")
        keys.append((str(row.get("task_id")), int(row.get("test_index", -1)), int(row.get("view", -1))))
    return keys


def _assert_label_safe_protocol(protocol: dict[str, Any], run: dict[str, Any]) -> tuple[list[str], list[str]]:
    if protocol.get("query_labels_used_for_training") is not False:
        raise ValueError("protocol does not assert query-label exclusion")
    if run.get("query_labels_used_for_training") is not False:
        raise ValueError("run does not assert query-label exclusion")
    train_ids = [str(value) for value in protocol.get("train_task_ids", [])]
    dev_ids = [str(value) for value in protocol.get("dev_task_ids", [])]
    if len(dev_ids) != EXPECTED_TASK_COUNT or len(set(dev_ids)) != EXPECTED_TASK_COUNT:
        raise ValueError("protocol must contain exactly eight unique development tasks")
    if set(train_ids) & set(dev_ids):
        raise ValueError("training and development task IDs overlap")
    if [str(value) for value in run.get("train_task_ids", [])] != train_ids:
        raise ValueError("run and protocol training task IDs differ")
    if [str(value) for value in run.get("dev_task_ids", [])] != dev_ids:
        raise ValueError("run and protocol development task IDs differ")
    if run.get("development_labels_in_model_prompt") is True:
        raise ValueError("run explicitly reports development labels in model prompts")
    return train_ids, dev_ids


def _assert_archive_integrity(archive: Path) -> tuple[dict[str, Any], dict[str, Any]]:  # noqa: PLR0912
    """Load and validate immutable archive metadata without changing it."""
    if not archive.is_dir():
        raise FileNotFoundError(f"archive directory does not exist: {archive}")
    for marker in (archive / "AUDIT_COMPLETE", archive / "run" / "AUDIT_COMPLETE"):
        if not marker.is_file():
            raise ValueError(f"archive is not terminal/audited; missing {marker}")
    manifest = archive / "SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError(f"archive checksum manifest is missing: {manifest}")
    # The finalizer writes the top-level manifest before AUDIT_COMPLETE.  Keep
    # this check read-only and let sha256sum report the exact damaged path.
    subprocess.run(
        ["sha256sum", "-c", "--quiet", str(manifest)],
        cwd=archive,
        check=True,
    )
    run = _load_object(archive / "run" / "run.json")
    protocol = _load_object(archive / "run" / "protocol.json")
    independent_audit = _load_object(archive / "independent_audit.json")
    if independent_audit.get("status") != "passed":
        raise ValueError(f"archive independent audit did not pass: {archive}")
    if run.get("status") != "complete":
        raise ValueError(f"archive run is not complete: {archive}")
    if protocol.get("checkpoints") != list(CHECKPOINTS):
        raise ValueError(
            f"archive checkpoints are not exactly {list(CHECKPOINTS)}: {protocol.get('checkpoints')}"
        )
    evaluations = run.get("evaluations")
    if not isinstance(evaluations, dict) or set(evaluations) != {"0", "5", "15", "50"}:
        raise ValueError(f"archive evaluations are incomplete: {archive}")
    _, dev_ids = _assert_label_safe_protocol(protocol, run)
    expected_keys: list[tuple[str, int, int]] | None = None
    for step in ("0", "5", "15", "50"):
        evaluation = evaluations[step]
        if not isinstance(evaluation, dict):
            raise TypeError(f"archive evaluation {step} is not an object")
        keys = _query_keys(evaluation)
        if len(keys) != EXPECTED_QUERY_COUNT or len(set(keys)) != EXPECTED_QUERY_COUNT:
            raise ValueError(f"archive evaluation {step} is not the frozen eleven-query panel")
        if {task_id for task_id, _, _ in keys} != set(dev_ids) or any(view != 0 for _, _, view in keys):
            raise ValueError(f"archive evaluation {step} is not the frozen identity-view panel")
        if expected_keys is None:
            expected_keys = keys
        elif keys != expected_keys:
            raise ValueError(f"archive evaluation {step} query order differs from baseline")
        for field in ("rows", "tasks"):
            if int(evaluation.get(field, -1)) != (EXPECTED_QUERY_COUNT if field == "rows" else EXPECTED_TASK_COUNT):
                raise ValueError(f"archive evaluation {step} has an invalid {field} count")
        if not isinstance(evaluation.get("rows_detail"), list):
            raise ValueError(f"archive evaluation {step} lacks row details")
        for row in evaluation["rows_detail"]:
            if "prediction" not in row or "target" not in row or "raw" not in row:
                raise ValueError(f"archive evaluation {step} lacks deterministic output fields")
    return run, protocol


def _resolve_data_path(protocol: dict[str, Any], key: str, supplied: Path | None) -> Path:
    if supplied is not None:
        return supplied
    args = protocol.get("args")
    if not isinstance(args, dict) or not args.get(key):
        raise ValueError(f"--{key} was omitted and protocol has no args.{key}")
    return Path(str(args[key]))


def _validate_inputs(
    archives: list[Path],
    runs_protocols: list[tuple[dict[str, Any], dict[str, Any]]],
    challenges: Path,
    solutions: Path,
    model_path: Path,
) -> None:
    if not model_path.is_dir():
        raise FileNotFoundError(f"exact base model path does not exist: {model_path}")
    if not challenges.is_file() or not solutions.is_file():
        raise FileNotFoundError("challenges and solutions must both be present")
    model_resolved = model_path.resolve()
    challenge_sha = _sha256(challenges)
    solution_sha = _sha256(solutions)
    seeds: set[int] = set()
    common_split_seed: int | None = None
    common_dev: list[str] | None = None
    common_keys: list[tuple[str, int, int]] | None = None
    for archive, (run, protocol) in zip(archives, runs_protocols, strict=True):
        args = protocol.get("args")
        if not isinstance(args, dict):
            raise ValueError(f"{archive} protocol args are missing")
        expected_challenge_sha = str(protocol.get("challenges_sha256", ""))
        if expected_challenge_sha != challenge_sha:
            raise ValueError(f"challenge SHA differs from archived protocol: {archive}")
        expected_solution_sha = str(protocol.get("solutions_sha256", ""))
        if expected_solution_sha != solution_sha:
            raise ValueError(f"solution SHA differs from archived protocol: {archive}")
        configured_model = Path(str(args.get("model_path", model_path))).resolve()
        if configured_model != model_resolved:
            raise ValueError(f"base model path differs from archived protocol: {archive}")
        seed = int(args.get("seed", -1))
        if seed in seeds:
            raise ValueError(f"duplicate training seed across archives: {seed}")
        seeds.add(seed)
        split_seed = int(args.get("split_seed", -1))
        if common_split_seed is None:
            common_split_seed = split_seed
        elif split_seed != common_split_seed:
            raise ValueError("OPSD archives use different development split seeds")
        dev_ids = [str(value) for value in run.get("dev_task_ids", [])]
        keys = _query_keys(run["evaluations"]["0"])
        if common_dev is None:
            common_dev, common_keys = dev_ids, keys
        elif dev_ids != common_dev or keys != common_keys:
            raise ValueError("OPSD archives do not use the same frozen development panel")


def _seed_greedy(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _fresh_adapter(
    model_path: Path,
    adapter_path: Path,
    device: torch.device,
    *,
    trust_remote_code: bool,
) -> tuple[Any, Any, float]:
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"adapter checkpoint does not exist: {adapter_path}")
    adapter_weights = adapter_path / "adapter_model.safetensors"
    adapter_config = adapter_path / "adapter_config.json"
    if not adapter_weights.is_file() or not adapter_config.is_file():
        raise FileNotFoundError(f"adapter checkpoint is incomplete: {adapter_path}")
    config = _load_object(adapter_config)
    configured_base_value = config.get("base_model_name_or_path")
    if not configured_base_value:
        raise ValueError(f"adapter config lacks base_model_name_or_path: {adapter_path}")
    configured_base = Path(str(configured_base_value)).resolve()
    if configured_base != model_path.resolve():
        raise ValueError(f"adapter base model differs from requested exact base: {adapter_path}")
    started = time.perf_counter()
    base, tokenizer = _load_qwen_model(str(model_path), trust_remote_code=trust_remote_code)
    base.to(device)
    from peft import PeftModel

    model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False)
    return model, tokenizer, time.perf_counter() - started


def _drop_model(model: Any, tokenizer: Any) -> None:
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _prediction_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _row_key(row: dict[str, Any]) -> tuple[str, int, int]:
    return (str(row.get("task_id")), int(row.get("test_index", -1)), int(row.get("view", -1)))


def _compare_evaluation(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    expected_keys = _query_keys(expected)
    actual_keys = _query_keys(actual)
    if expected_keys != actual_keys:
        return {
            "query_keys_match": False,
            "required_parity_passed": False,
            "required_counts_match": False,
            "prediction_match": False,
            "raw_match": False,
            "metadata_match": False,
            "all_output_fields_match": False,
            "prediction_mismatches": [],
            "raw_mismatches": [],
            "metadata_mismatches": [],
            "summary_mismatches": {},
            "expected_query_keys": expected_keys,
            "fresh_query_keys": actual_keys,
            "archived_evaluation_seconds": float(expected.get("elapsed_seconds", 0.0)),
            "fresh_evaluation_seconds": float(actual.get("elapsed_seconds", 0.0)),
            "fresh_generated_tokens": int(actual.get("generated_tokens", 0)),
            "fresh_exact_tasks": int(actual.get("exact_tasks", 0)),
            "fresh_exact_rows": int(actual.get("exact_rows", 0)),
        }
    expected_rows = expected["rows_detail"]
    actual_rows = actual["rows_detail"]
    prediction_mismatches: list[dict[str, Any]] = []
    raw_mismatches: list[dict[str, Any]] = []
    metadata_mismatches: list[dict[str, Any]] = []
    for expected_row, actual_row in zip(expected_rows, actual_rows, strict=True):
        key = _row_key(expected_row)
        if expected_row.get("prediction") != actual_row.get("prediction"):
            prediction_mismatches.append(
                {
                    "key": key,
                    "archived_prediction_sha256": _prediction_digest(expected_row.get("prediction")),
                    "fresh_prediction_sha256": _prediction_digest(actual_row.get("prediction")),
                }
            )
        if expected_row.get("raw") != actual_row.get("raw"):
            raw_mismatches.append(
                {
                    "key": key,
                    "archived_raw_sha256": _prediction_digest(expected_row.get("raw")),
                    "fresh_raw_sha256": _prediction_digest(actual_row.get("raw")),
                }
            )
        for field in ("parsed", "exact", "generated_tokens", "hit_token_cap"):
            if expected_row.get(field) != actual_row.get(field):
                metadata_mismatches.append(
                    {
                        "key": key,
                        "field": field,
                        "archived": expected_row.get(field),
                        "fresh": actual_row.get(field),
                    }
                )
        if expected_row.get("target") != actual_row.get("target"):
            metadata_mismatches.append({"key": key, "field": "target", "archived": "different", "fresh": "different"})
    summary_mismatches: dict[str, dict[str, Any]] = {}
    for field in EVAL_KEYS:
        if int(expected.get(field, -1)) != int(actual.get(field, -1)):
            summary_mismatches[field] = {"archived": expected.get(field), "fresh": actual.get(field)}
    required_count_fields = ("rows", "tasks", "exact_rows", "exact_tasks")
    required_counts_match = not any(field in summary_mismatches for field in required_count_fields)
    prediction_match = not prediction_mismatches
    raw_match = not raw_mismatches
    metadata_match = not metadata_mismatches and not summary_mismatches
    return {
        "query_keys_match": True,
        "required_parity_passed": prediction_match and required_counts_match,
        "required_counts_match": required_counts_match,
        "prediction_match": prediction_match,
        "raw_match": raw_match,
        "metadata_match": metadata_match,
        "all_output_fields_match": prediction_match and raw_match and metadata_match,
        "prediction_mismatches": prediction_mismatches,
        "raw_mismatches": raw_mismatches,
        "metadata_mismatches": metadata_mismatches,
        "summary_mismatches": summary_mismatches,
        "archived_evaluation_seconds": float(expected.get("elapsed_seconds", 0.0)),
        "fresh_evaluation_seconds": float(actual.get("elapsed_seconds", 0.0)),
        "fresh_generated_tokens": int(actual.get("generated_tokens", 0)),
        "fresh_exact_tasks": int(actual.get("exact_tasks", 0)),
        "fresh_exact_rows": int(actual.get("exact_rows", 0)),
    }


def _evaluate_fresh(
    model: Any,
    tokenizer: Any,
    dev_examples: list[Any],
    device: torch.device,
    *,
    max_new_tokens: int,
    batch_size: int,
    label: str,
) -> dict[str, Any]:
    # _evaluate hard-codes do_sample=False, so the same seed gives greedy,
    # deterministic output while preserving the trainer's exact parser.
    return _evaluate(
        model,
        tokenizer,
        dev_examples,
        device,
        max_new_tokens,
        label=label,
        progress_every=1,
        batch_size=batch_size,
    )


def _encode_dev_examples(
    tokenizer: Any,
    challenges: dict[str, Any],
    solutions: dict[str, Any],
    dev_ids: list[str],
    *,
    max_length: int,
) -> tuple[list[Any], dict[str, Any]]:
    examples, stats = _encode_examples(
        tokenizer=tokenizer,
        challenges=challenges,
        solutions=solutions,
        task_ids=dev_ids,
        views=1,
        max_length=max_length,
        training=False,
    )
    if len(examples) != EXPECTED_QUERY_COUNT or len({example.task_id for example in examples}) != EXPECTED_TASK_COUNT:
        raise ValueError(f"fresh encoding is not the frozen eleven-query panel: {stats}")
    return examples, stats


def _fresh_base(
    model_path: Path,
    device: torch.device,
    *,
    trust_remote_code: bool,
) -> tuple[Any, Any, float]:
    started = time.perf_counter()
    model, tokenizer = _load_qwen_model(str(model_path), trust_remote_code=trust_remote_code)
    model.to(device)
    return model, tokenizer, time.perf_counter() - started


def _audit_arm(  # noqa: PLR0913
    archive: Path,
    run: dict[str, Any],
    protocol: dict[str, Any],
    *,
    model_path: Path,
    challenges: dict[str, Any],
    solutions: dict[str, Any],
    device: torch.device,
    selected_checkpoint: int,
    seed: int,
    trust_remote_code: bool,
    batch_size_override: int | None,
) -> dict[str, Any]:
    args = protocol.get("args")
    if not isinstance(args, dict):
        raise ValueError("protocol args missing")
    dev_ids = [str(value) for value in run["dev_task_ids"]]
    expected_batch = int(batch_size_override or run.get("inference_batch_size", 0))
    if expected_batch <= 0:
        raise ValueError("archive does not record a positive inference batch size")
    max_new_tokens = int(args.get("eval_max_new_tokens", 2048))
    max_length = int(args.get("max_length", 8192))

    # Step zero is an exact fresh base load, not an adapter evaluation.  This
    # catches tokenizer/model drift before interpreting any adapter result.
    _seed_greedy(seed)
    base_model, base_tokenizer, base_load_seconds = _fresh_base(
        model_path,
        device,
        trust_remote_code=trust_remote_code,
    )
    base_examples, base_stats = _encode_dev_examples(
        base_tokenizer,
        challenges,
        solutions,
        dev_ids,
        max_length=max_length,
    )
    base_actual = _evaluate_fresh(
        base_model,
        base_tokenizer,
        base_examples,
        device,
        max_new_tokens=max_new_tokens,
        batch_size=expected_batch,
        label="opsd-fresh-step0-base",
    )
    base_comparison = _compare_evaluation(run["evaluations"]["0"], base_actual)
    base_result = {
        "fresh_mode": "exact_base_without_adapter",
        "load_seconds": base_load_seconds,
        "dev_stats": base_stats,
        "comparison_to_archived_in_process_eval": base_comparison,
    }
    _drop_model(base_model, base_tokenizer)

    checkpoint_results: dict[str, Any] = {}
    merged_results: dict[int, dict[str, Any]] = {}
    for step in CHECKPOINTS:
        adapter_path = archive / "run" / f"step_{step}"
        _seed_greedy(seed)
        model, tokenizer, load_seconds = _fresh_adapter(
            model_path,
            adapter_path,
            device,
            trust_remote_code=trust_remote_code,
        )
        merge_started = time.perf_counter()
        model = model.merge_and_unload(safe_merge=True)
        if hasattr(model, "peft_config"):
            _drop_model(model, tokenizer)
            raise RuntimeError(f"merge_and_unload left PEFT configuration at step {step}")
        merge_seconds = time.perf_counter() - merge_started
        dev_examples, dev_stats = _encode_dev_examples(
            tokenizer,
            challenges,
            solutions,
            dev_ids,
            max_length=max_length,
        )
        actual = _evaluate_fresh(
            model,
            tokenizer,
            dev_examples,
            device,
            max_new_tokens=max_new_tokens,
            batch_size=expected_batch,
            label=f"opsd-fresh-step{step}-merged",
        )
        merged_results[step] = actual
        checkpoint_results[str(step)] = {
            "adapter_path": str(adapter_path),
            "adapter_model_sha256": _sha256(adapter_path / "adapter_model.safetensors"),
            "adapter_config_sha256": _sha256(adapter_path / "adapter_config.json"),
            "fresh_mode": "merged_and_unloaded",
            "load_seconds": load_seconds,
            "merge_seconds": merge_seconds,
            "dev_stats": dev_stats,
            "comparison_to_archived_in_process_eval": _compare_evaluation(run["evaluations"][str(step)], actual),
        }
        _drop_model(model, tokenizer)

    # The unmerged path is intentionally limited to the selected checkpoint:
    # it is a diagnostic for the dynamic-LoRA serving path, while merged
    # parity is the primary comparison for every checkpoint.
    _seed_greedy(seed)
    selected_path = archive / "run" / f"step_{selected_checkpoint}"
    unmerged_model, unmerged_tokenizer, unmerged_load_seconds = _fresh_adapter(
        model_path,
        selected_path,
        device,
        trust_remote_code=trust_remote_code,
    )
    unmerged_examples, unmerged_stats = _encode_dev_examples(
        unmerged_tokenizer,
        challenges=challenges,
        solutions=solutions,
        dev_ids=dev_ids,
        max_length=max_length,
    )
    unmerged_actual = _evaluate_fresh(
        unmerged_model,
        unmerged_tokenizer,
        unmerged_examples,
        device,
        max_new_tokens=max_new_tokens,
        batch_size=expected_batch,
        label=f"opsd-fresh-step{selected_checkpoint}-unmerged",
    )
    unmerged_vs_merged = _compare_evaluation(merged_results[selected_checkpoint], unmerged_actual)
    archived_vs_unmerged = _compare_evaluation(run["evaluations"][str(selected_checkpoint)], unmerged_actual)
    checkpoint_results[str(selected_checkpoint)]["unmerged_check"] = {
        "selected_checkpoint": selected_checkpoint,
        "fresh_mode": "unmerged_peft_adapter",
        "load_seconds": unmerged_load_seconds,
        "dev_stats": unmerged_stats,
        "comparison_to_fresh_merged": unmerged_vs_merged,
        "comparison_to_archived_in_process_eval": archived_vs_unmerged,
        "generation_speedup_merged_over_unmerged": (
            float(unmerged_actual.get("elapsed_seconds", 0.0))
            / float(merged_results[selected_checkpoint].get("elapsed_seconds", 0.0))
            if float(merged_results[selected_checkpoint].get("elapsed_seconds", 0.0)) > 0
            else None
        ),
    }
    _drop_model(unmerged_model, unmerged_tokenizer)

    required_comparisons = {
        "base_step0": base_comparison,
        **{
            f"merged_step{step}": checkpoint_results[str(step)]["comparison_to_archived_in_process_eval"]
            for step in CHECKPOINTS
        },
        "selected_unmerged": archived_vs_unmerged,
    }
    required_parity_passed = all(
        comparison.get("required_parity_passed") is True for comparison in required_comparisons.values()
    )
    return {
        "archive": str(archive),
        "training_seed": seed,
        "dev_task_ids": dev_ids,
        "checkpoints": list(CHECKPOINTS),
        "required_parity_passed": required_parity_passed,
        "promotion_requirements": {
            "row_level_prediction_equality": all(
                comparison.get("prediction_match") is True for comparison in required_comparisons.values()
            ),
            "exact_task_row_counts_unchanged": all(
                comparison.get("required_counts_match") is True for comparison in required_comparisons.values()
            ),
            "raw_output_match_observed": all(
                comparison.get("raw_match") is True for comparison in required_comparisons.values()
            ),
            "raw_output_mismatch_is_diagnostic_only": True,
        },
        "required_comparisons": required_comparisons,
        "base_step0": base_result,
        "archived_in_process_eval_mode": "temporarily_merged_adapter_during_training_eval",
        "fresh_eval_mode_for_steps_5_15_50": "new_base_plus_merged_and_unloaded_adapter",
        "fresh_unmerged_eval_mode": f"selected_step_{selected_checkpoint}_only",
        "label_safe": {
            "query_labels_used_for_training": False,
            "development_labels_in_model_prompt": False,
            "solutions_used_only_for_host_side_target_scoring": True,
        },
        "checkpoint_results": checkpoint_results,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        action="append",
        type=Path,
        required=True,
        help="Repeat once per terminal OPSD arm.",
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, default=None)
    parser.add_argument("--solutions", type=Path, default=None)
    parser.add_argument(
        "--selected-checkpoint",
        type=int,
        choices=CHECKPOINTS,
        required=True,
        help="Checkpoint for the additional unmerged PEFT diagnostic; pass explicitly.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override archived inference batch size; normally omit.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Greedy-eval RNG seed; decoding remains do_sample=False.")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Only for a tiny mocked/functional environment; model still must fit.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    args = _build_parser().parse_args()
    if len(args.archive) != 2:
        raise ValueError("pass exactly two --archive paths, one for each OPSD training seed")
    if args.batch_size is not None and args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is required; this post-terminal audit must run on a GH200")
    archives = [path.resolve() for path in args.archive]
    runs_protocols = [_assert_archive_integrity_pair(path) for path in archives]
    protocol = runs_protocols[0][1]
    challenges_path = _resolve_data_path(protocol, "challenges", args.challenges)
    solutions_path = _resolve_data_path(protocol, "solutions", args.solutions)
    _validate_inputs(archives, runs_protocols, challenges_path, solutions_path, args.model_path)
    challenges = _load_object(challenges_path)
    solutions = _load_object(solutions_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = []
    started = time.perf_counter()
    for archive, (run, arm_protocol) in zip(archives, runs_protocols, strict=True):
        arm_args = arm_protocol.get("args")
        if not isinstance(arm_args, dict):
            raise ValueError(f"protocol args missing for {archive}")
        try:
            arms.append(
                _audit_arm(
                    archive,
                    run,
                    arm_protocol,
                    model_path=args.model_path.resolve(),
                    challenges=challenges,
                    solutions=solutions,
                    device=device,
                    selected_checkpoint=args.selected_checkpoint,
                    seed=args.seed,
                    trust_remote_code=args.trust_remote_code,
                    batch_size_override=args.batch_size,
                )
            )
        except Exception as exc:
            # Preserve a diagnostic result if a fresh-load arm fails after
            # preflight.  A failed arm can never be reported as passed.
            arms.append(
                {
                    "archive": str(archive),
                    "training_seed": int(arm_args.get("seed", -1)),
                    "required_parity_passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"fresh-load arm failed: {archive}: {exc}", file=sys.stderr)
    required_parity_passed = bool(arms) and all(
        arm.get("required_parity_passed") is True for arm in arms
    )
    result = {
        "status": "passed" if required_parity_passed else "failed",
        "objective": "fresh_load_opsd_curve_parity_and_selected_merge_check",
        "archives": arms,
        "selected_checkpoint": args.selected_checkpoint,
        "required_parity_passed": required_parity_passed,
        "failure_reasons": [
            {
                "archive": arm.get("archive"),
                "error": arm.get("error"),
                "required_parity_passed": arm.get("required_parity_passed"),
            }
            for arm in arms
            if arm.get("required_parity_passed") is not True
        ],
        "determinism": {
            "decode": "greedy_do_sample_false",
            "seed": args.seed,
            "cudnn_deterministic": True,
        },
        "provenance": {
            "script_sha256": _sha256(Path(__file__)),
            "model_path": str(args.model_path.resolve()),
            "challenges_path": str(challenges_path.resolve()),
            "solutions_path": str(solutions_path.resolve()),
            "challenges_sha256": _sha256(challenges_path),
            "solutions_sha256": _sha256(solutions_path),
            "elapsed_seconds": time.perf_counter() - started,
        },
    }
    _atomic_write(args.output, result)
    if required_parity_passed:
        print(
            "Fresh-load OPSD parity audit passed: "
            f"arms={len(arms)} selected_checkpoint={args.selected_checkpoint} output={args.output}"
        )
        return 0
    print(
        "Fresh-load OPSD parity audit FAILED: required prediction/count parity was not established; "
        f"diagnostic={args.output}",
        file=sys.stderr,
    )
    return 1


def _assert_archive_integrity_pair(archive: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Named wrapper keeps the main flow readable and is easy to unit-test."""
    return _assert_archive_integrity(archive)


if __name__ == "__main__":
    raise SystemExit(main())
