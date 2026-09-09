#!/usr/bin/env python3
"""Prepare or run an order-balanced warm-repeat NVARC AR/Uno benchmark.

This runner reuses the validated input and runtime helpers from
``run_nvarc_uno_grid_benchmark`` but keeps one resident engine per child
process.  Each child performs one unmeasured warm-up generation followed by a
frozen number of measured generations over the same 15 synthetic prompts.
Decode timing is enabled in the pinned runtime, and every repetition records
outputs, scheduler EOS/cap metadata, forwards, wall timings, and CUDA-event
timings.  The two concurrency levels use ABBA/BAAB AR/Uno load order to balance
first-load effects without keeping two engines resident:

    c1:  AR, Uno, Uno, AR       c15: Uno, AR, AR, Uno

The benchmark is synthetic grid-copy throughput only.  It does not score ARC,
read query labels, alter the earlier completed run, or claim a model-quality
result.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from typing import Any


# The script is intentionally usable both as ``python scripts/...`` and from
# the frozen 8T bundle, where the sibling helper is copied alongside it.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import run_nvarc_uno_grid_benchmark as base


STORAGE_ROOT = Path("/media/jcole75/8T")
RUN_BASE = STORAGE_ROOT / "arc2026-runs"
DEFAULT_PREPARED = RUN_BASE / "nvarc_uno_grid_benchmark_repeats_20260909_prepared"
DEFAULT_OUTPUT = RUN_BASE / "nvarc_uno_grid_benchmark_repeats_20260909"
DEFAULT_PRIOR_RUN = RUN_BASE / "nvarc_uno_grid_benchmark_20260909"
DEFAULT_PRIOR_COMPARISON = DEFAULT_PRIOR_RUN / "COMPARISON.json"
DEFAULT_PRIOR_PLAN = DEFAULT_PRIOR_RUN / "PLAN.json"
DEFAULT_REPETITIONS = 3
WARMUP_GENERATIONS = 1

# One resident engine is used per child.  ABBA at c1 and BAAB at c15 avoid
# keeping two 4B engines resident simultaneously while balancing first-load
# order within each concurrency level.  The case IDs are intentionally unique.
BALANCED_ORDER = (
    {"case_id": "ar_c1_a1", "decoder": "ar", "concurrency": 1, "block_size": 1, "load_order": 0, "order_group": "c1_abba", "engine_occurrence": 1},
    {"case_id": "uno_c1_b1", "decoder": "uno", "concurrency": 1, "block_size": 4, "load_order": 1, "order_group": "c1_abba", "engine_occurrence": 1},
    {"case_id": "uno_c1_b2", "decoder": "uno", "concurrency": 1, "block_size": 4, "load_order": 2, "order_group": "c1_abba", "engine_occurrence": 2},
    {"case_id": "ar_c1_a2", "decoder": "ar", "concurrency": 1, "block_size": 1, "load_order": 3, "order_group": "c1_abba", "engine_occurrence": 2},
    {"case_id": "uno_c15_b1", "decoder": "uno", "concurrency": 15, "block_size": 4, "load_order": 0, "order_group": "c15_baab", "engine_occurrence": 1},
    {"case_id": "ar_c15_a1", "decoder": "ar", "concurrency": 15, "block_size": 1, "load_order": 1, "order_group": "c15_baab", "engine_occurrence": 1},
    {"case_id": "ar_c15_a2", "decoder": "ar", "concurrency": 15, "block_size": 1, "load_order": 2, "order_group": "c15_baab", "engine_occurrence": 2},
    {"case_id": "uno_c15_b2", "decoder": "uno", "concurrency": 15, "block_size": 4, "load_order": 3, "order_group": "c15_baab", "engine_occurrence": 2},
)


class RepeatBenchmarkError(RuntimeError):
    """Raised for drifted inputs or incomplete timing evidence."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RepeatBenchmarkError(f"cannot read JSON file {path}: {exc}") from exc


def _load_ar_module() -> Any:
    """Load the pinned AR helper from the frozen sibling or repo script."""
    candidates = (
        SCRIPT_DIR / "run_nvarc_uno_ar_canary_20260909.py",
        Path("/home/jcole75/arc2026/scripts/run_nvarc_uno_ar_canary_20260909.py"),
    )
    source = next((candidate for candidate in candidates if candidate.is_file()), None)
    if source is None:
        raise RepeatBenchmarkError("pinned AR canary helper is missing")
    spec = importlib.util.spec_from_file_location("nvarc_uno_ar_canary_repeat", source)
    if spec is None or spec.loader is None:
        raise RepeatBenchmarkError(f"cannot load pinned AR helper: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def case_name(case: dict[str, Any]) -> str:
    return str(case.get("case_id") or f"{case['decoder']}_c{int(case['concurrency'])}")


def balanced_cases() -> list[dict[str, Any]]:
    return [dict(case, name=case_name(case)) for case in BALANCED_ORDER]


def _require_8t(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(STORAGE_ROOT)
    except ValueError as exc:
        raise RepeatBenchmarkError(f"{label} must remain on {STORAGE_ROOT}: {resolved}") from exc
    return resolved


def validate_prior_comparison(path: Path, *, input_meta: dict[str, Any]) -> dict[str, Any]:
    """Bind the repeat to the actual completed benchmark, not a headline."""
    path = _require_8t(path, "prior comparison")
    if not path.is_file():
        raise RepeatBenchmarkError(f"prior comparison is missing: {path}")
    comparison = read_json(path)
    if not isinstance(comparison, dict) or comparison.get("status") != "complete":
        raise RepeatBenchmarkError("prior comparison is not complete")
    rows = comparison.get("comparisons")
    if not isinstance(rows, list) or {row.get("concurrency") for row in rows if isinstance(row, dict)} != {1, 15}:
        raise RepeatBenchmarkError("prior comparison does not contain c1 and c15")
    for row in rows:
        if not isinstance(row, dict):
            raise RepeatBenchmarkError("prior comparison contains a non-object row")
        for arm in ("ar", "uno"):
            if int(row.get(f"{arm}_exact_expected_count", -1)) != base.EXPECTED_ITEMS:
                raise RepeatBenchmarkError(
                    f"prior {arm} c{row.get('concurrency')} is not exact {base.EXPECTED_ITEMS}/{base.EXPECTED_ITEMS}"
                )
    prior_plan_path = path.parent / "PLAN.json"
    prior_plan = read_json(prior_plan_path)
    prior_binding = prior_plan.get("input_binding", {}) if isinstance(prior_plan, dict) else {}
    for key in ("plan_sha256", "prompts_sha256"):
        if prior_binding.get(key) != input_meta.get(key):
            raise RepeatBenchmarkError(f"prior {key} does not match the frozen repeat inputs")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "plan_path": str(prior_plan_path),
        "plan_sha256": sha256_file(prior_plan_path),
        "exact_expected_all_items": True,
        "reported_generation_seconds": {
            f"{row['concurrency']}_{arm}": row[f"{arm}_timing"]["generation_seconds"]
            for row in rows
            for arm in ("ar", "uno")
        },
    }


def validate_repeat_inputs(
    plan_path: Path,
    prompts_path: Path,
    prior_comparison_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Reuse the original prompt-only plan and validate the completed baseline."""
    plan_path = _require_8t(plan_path, "frozen input plan")
    prompts_path = _require_8t(prompts_path, "frozen prompts")
    plan, prompts, input_meta = base.validate_plan_and_prompts(plan_path, prompts_path)
    expected = [dict(case) for case in base.MATRIX]
    if [dict(case) for case in base.expected_cases(plan)] != expected:
        raise RepeatBenchmarkError("frozen input matrix differs from the completed benchmark")
    input_meta = dict(input_meta)
    input_meta["prior_comparison"] = validate_prior_comparison(
        prior_comparison_path, input_meta=input_meta
    )
    return plan, prompts, input_meta


def _install_repeated_output_metadata():
    """Patch finish metadata locally, with state reset once per generation."""
    from nano_vllm_uno.engine.llm_engine import LLMEngine
    from nano_vllm_uno.engine.scheduler import Scheduler

    original_finalize = LLMEngine.finalize_output
    original_postprocess = Scheduler.postprocess
    state: dict[str, Any] = {"finish_by_sequence": {}, "finalize_queue": []}

    def begin_generation() -> None:
        state["finish_by_sequence"] = {}
        state["finalize_queue"] = []

    def wrapped_postprocess(self, seqs, token_ids_batch, sampling_params):
        stop_token_ids = {int(value) for value in (sampling_params.stop_token_ids or [])}
        stop_token_ids.add(int(self.eos))
        for seq, token_ids in zip(seqs, token_ids_batch, strict=True):
            new_ids = [int(value) for value in token_ids]
            stop_positions = [
                index
                for index, token_id in enumerate(new_ids)
                if not sampling_params.ignore_eos and token_id in stop_token_ids
            ]
            terminal_id = new_ids[stop_positions[0]] if stop_positions else None
            if terminal_id is not None:
                reason = "eos" if terminal_id == int(self.eos) else "stop_token"
            else:
                limit = (
                    seq.max_completion_tokens
                    if seq.max_completion_tokens is not None
                    else sampling_params.max_tokens
                )
                reason = "max_token_cap" if seq.num_completion_tokens >= int(limit) else None
            state["finish_by_sequence"][int(seq.seq_id)] = {
                "sequence_id": int(seq.seq_id),
                "scheduler_reason": reason,
                "terminal_token_id": terminal_id,
                "stop_position_in_step": stop_positions[0] if stop_positions else None,
                "step_token_ids": new_ids,
                "completion_tokens_after_step": int(seq.num_completion_tokens),
                "max_completion_tokens": int(
                    seq.max_completion_tokens
                    if seq.max_completion_tokens is not None
                    else sampling_params.max_tokens
                ),
            }
        return original_postprocess(self, seqs, token_ids_batch, sampling_params)

    def wrapped_finalize(self, token_ids, stats, sampling_params, detokenize=True):
        raw = [int(value) for value in token_ids]
        output = original_finalize(self, token_ids, stats, sampling_params, detokenize=detokenize)
        if not state["finalize_queue"]:
            state["finalize_queue"].extend(
                state["finish_by_sequence"][key]
                for key in sorted(state["finish_by_sequence"])
            )
        output["_benchmark_raw_token_ids"] = raw
        output["_benchmark_finish_metadata"] = (
            state["finalize_queue"].pop(0) if state["finalize_queue"] else None
        )
        return output

    Scheduler.postprocess = wrapped_postprocess
    LLMEngine.finalize_output = wrapped_finalize
    return LLMEngine, original_finalize, Scheduler, original_postprocess, begin_generation


def _safe_decode_timing(llm: Any) -> dict[str, Any]:
    timing = base._safe_decode_timing(llm)
    if not isinstance(timing, dict):
        raise RepeatBenchmarkError("runtime did not return decode timing metadata")
    if timing.get("enabled") is not True:
        raise RepeatBenchmarkError(f"decode timing was not enabled: {timing!r}")
    return timing


def _timing_summary(timing: dict[str, Any]) -> dict[str, Any]:
    step_wall_ms = [float(value) for value in timing.get("step_wall_ms", [])]
    model_gpu_ms = [float(value) for value in timing.get("model_gpu_ms", [])]
    exposed_ms = [float(value) for value in timing.get("exposed_non_model_ms", [])]
    forwards = timing.get("forward_records", [])
    return {
        "decode_steps": len(step_wall_ms),
        "forward_count": len(forwards) if isinstance(forwards, list) else 0,
        "decode_step_wall_seconds": sum(step_wall_ms) / 1000.0,
        "model_gpu_seconds": sum(model_gpu_ms) / 1000.0,
        "exposed_non_model_seconds": sum(exposed_ms) / 1000.0,
        "step_wall_ms_total": sum(step_wall_ms),
        "model_gpu_ms_total": sum(model_gpu_ms),
        "exposed_non_model_ms_total": sum(exposed_ms),
    }


def _record_outputs(prompts: list[dict[str, Any]], outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(outputs) != len(prompts):
        raise RepeatBenchmarkError(f"runtime returned {len(outputs)} outputs for {len(prompts)} prompts")
    records = []
    for index, (prompt, output) in enumerate(zip(prompts, outputs, strict=True)):
        returned = [int(value) for value in output.get("token_ids", [])]
        raw = [int(value) for value in output.get("_benchmark_raw_token_ids", returned)]
        stats = {
            key: int(output.get("stats", {}).get(key, 0))
            for key in ("forwards", "accepts", "lookaheads")
        }
        finish = output.get("_benchmark_finish_metadata")
        if not isinstance(finish, dict):
            raise RepeatBenchmarkError(f"missing scheduler finish metadata for prompt {prompt['id']}")
        terminal_id = finish.get("terminal_token_id")
        reason = str(finish.get("scheduler_reason") or "unknown")
        records.append(
            {
                "index": index,
                "prompt_id": prompt["id"],
                "token_ids": returned,
                "raw_token_ids": raw,
                "text": output.get("text", ""),
                "expected_copy_ids": prompt["expected_copy_ids"],
                "returned_token_count": len(returned),
                "raw_token_count": len(raw),
                "expected_token_count": len(prompt["expected_copy_ids"]),
                "exact_expected_copy": returned == prompt["expected_copy_ids"],
                "terminal_token_id": None if terminal_id is None else int(terminal_id),
                "terminal_reason": reason,
                "hit_max_token_cap": reason == "max_token_cap",
                "finish_metadata": finish,
                "stats": stats,
            }
        )
    return records


def _generation(
    *,
    llm: Any,
    prompts: list[dict[str, Any]],
    sampling_params: Any,
    repetition: int,
    warmup: bool,
    begin_generation: Any,
    stage_dir: Path,
) -> dict[str, Any]:
    import torch

    begin_generation()
    reset = getattr(llm, "reset_decode_timing", None)
    if callable(reset):
        reset()
    prompt_ids = [list(item["prompt_ids"]) for item in prompts]
    scheduler = getattr(llm, "scheduler", None)
    prefill_before = {
        "num_prefill_batches": int(getattr(scheduler, "num_prefill_batches", 0)) if scheduler is not None else None,
        "prefill_batch_count": len(getattr(scheduler, "prefill_batch_sizes", [])) if scheduler is not None else None,
    }
    started = time.perf_counter()
    outputs = llm.generate(
        prompt_ids,
        sampling_params,
        request_max_tokens=[base.EXPECTED_MAX_NEW_TOKENS] * len(prompt_ids),
        use_tqdm=False,
        detokenize=True,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    finished = time.perf_counter()
    timing = _safe_decode_timing(llm)
    records = _record_outputs(prompts, outputs)
    summary = _timing_summary(timing)
    prefill_after = {
        "num_prefill_batches": int(getattr(scheduler, "num_prefill_batches", 0)) if scheduler is not None else None,
        "prefill_batch_count": len(getattr(scheduler, "prefill_batch_sizes", [])) if scheduler is not None else None,
    }
    result = {
        "repetition": repetition,
        "warmup": warmup,
        "generation_seconds": finished - started,
        "decode_timing": timing,
        "timing_summary": summary,
        "records": records,
        "exact_expected_count": sum(bool(item["exact_expected_copy"]) for item in records),
        "eos_count": sum(item["terminal_reason"] in {"eos", "stop_token"} for item in records),
        "cap_count": sum(bool(item["hit_max_token_cap"]) for item in records),
        "forward_count": sum(item["stats"]["forwards"] for item in records),
        "accepted_count": sum(item["stats"]["accepts"] for item in records),
        "prefix_cache_policy": "preserved_between_repetitions_warm_cache",
        "prefill_scheduler_delta": {
            key: (
                None
                if prefill_before[key] is None or prefill_after[key] is None
                else prefill_after[key] - prefill_before[key]
            )
            for key in prefill_before
        },
    }
    base.atomic_object(
        stage_dir / "PROGRESS.json",
        {
            "status": "warmup_complete" if warmup else "measured_generation_complete",
            "repetition": repetition,
            "warmup": warmup,
            "completed_requests": len(records),
            "total_requests": len(records),
            "exact_expected_count": result["exact_expected_count"],
            "updated_unix": time.time(),
        },
    )
    return result


def run_child(args: argparse.Namespace) -> int:
    stage_dir = _require_8t(Path(args.stage), "stage output")
    stage_dir.mkdir(parents=True, exist_ok=True)
    child_started_unix = time.time()
    child_started_perf = time.perf_counter()
    llm = None
    original_finalize = None
    original_postprocess = None
    finalize_cls = None
    scheduler_cls = None
    stage = "imports"
    try:
        _plan, prompts, input_meta = validate_repeat_inputs(
            Path(args.plan), Path(args.prompts), Path(args.prior_comparison)
        )
        cases = balanced_cases()
        matches = [case for case in cases if case_name(case) == args.case]
        if len(matches) != 1:
            raise RepeatBenchmarkError(f"unknown repeat case: {args.case}")
        case = matches[0]
        if args.decoder != case["decoder"] or int(args.concurrency) != case["concurrency"]:
            raise RepeatBenchmarkError("child case arguments do not match balanced order")
        if int(args.block_size) != case["block_size"]:
            raise RepeatBenchmarkError("child block size does not match balanced order")

        model = base.require_8t(Path(args.model), "model")
        adapter = base.require_8t(Path(args.adapter), "adapter")
        source_root = base.require_8t(Path(args.source), "source")
        if not model.is_dir() or not source_root.is_dir() or not adapter.is_dir():
            raise RepeatBenchmarkError("child model/source/adapter path is not a directory")

        ar = _load_ar_module()
        sys.path.insert(0, str(source_root))
        import torch

        if not torch.cuda.is_available():
            raise RepeatBenchmarkError("repeat benchmark requires CUDA; refusing CPU execution")
        random.seed(base.EXPECTED_SEED)
        torch.manual_seed(base.EXPECTED_SEED)
        torch.cuda.manual_seed_all(base.EXPECTED_SEED)
        torch.cuda.reset_peak_memory_stats()
        from ar_control.cpu_weight_loader import install_cpu_weight_staging
        from ar_control.ar_decoder import install_model_runner_decoder
        from nano_vllm_uno import LLM, SamplingParams

        stage = "model_load"
        staging_meta = install_cpu_weight_staging()
        (
            finalize_cls,
            original_finalize,
            scheduler_cls,
            original_postprocess,
            begin_generation,
        ) = _install_repeated_output_metadata()
        block = int(case["block_size"])
        sampling_params = SamplingParams(
            temperature=0.0,
            top_k=None,
            top_p=None,
            max_tokens=base.EXPECTED_MAX_NEW_TOKENS,
            stop_token_ids=[base.STOP_TOKEN_ID],
            mask_token_id=base.MASK_TOKEN_ID,
            noise_mode="random_uniform",
            diffusion_block_size=block,
        )
        common_kwargs: dict[str, Any] = {
            "model": str(model),
            "tokenizer_path": str(model),
            "hf_local_files_only": True,
            "max_num_seqs": int(case["concurrency"]),
            "max_model_len": base.EXPECTED_MAX_MODEL_LEN,
            "max_num_batched_tokens": base.MAX_NUM_BATCHED_TOKENS,
            "gpu_memory_utilization": base.GPU_MEMORY_UTILIZATION,
            "attention_backend": base.ATTENTION_BACKEND,
            "max_diffusion_block_size": block,
            "cuda_graph_block_sizes": [block],
            "tensor_parallel_size": 1,
            "decode_timing": True,
        }
        if args.decoder == "uno":
            common_kwargs.update(gated_lora_path=str(adapter), gated_lora_revision=None)
        decoder_context = (
            install_model_runner_decoder(source_root=ar.BASE / "source")
            if args.decoder == "ar"
            else nullcontext()
        )
        load_started = time.perf_counter()
        with decoder_context:
            llm = LLM(**common_kwargs)
            torch.cuda.synchronize()
        load_finished = time.perf_counter()

        stage = "warmup"
        warmup = _generation(
            llm=llm,
            prompts=prompts,
            sampling_params=sampling_params,
            repetition=0,
            warmup=True,
            begin_generation=begin_generation,
            stage_dir=stage_dir,
        )
        measured = []
        stage = "measured_generation"
        for repetition in range(1, int(args.repetitions) + 1):
            measured.append(
                _generation(
                    llm=llm,
                    prompts=prompts,
                    sampling_params=sampling_params,
                    repetition=repetition,
                    warmup=False,
                    begin_generation=begin_generation,
                    stage_dir=stage_dir,
                )
            )

        measured_generation_seconds = sum(item["generation_seconds"] for item in measured)
        measured_timing = {
            key: sum(item["timing_summary"][key] for item in measured)
            for key in (
                "decode_step_wall_seconds",
                "model_gpu_seconds",
                "exposed_non_model_seconds",
                "forward_count",
                "decode_steps",
                "step_wall_ms_total",
                "model_gpu_ms_total",
                "exposed_non_model_ms_total",
            )
        }
        measured_output_tokens = sum(
            item["returned_token_count"]
            for repetition in measured
            for item in repetition["records"]
        )
        all_measured_records = [item for repetition in measured for item in repetition["records"]]
        if llm is not None:
            peak_allocated = int(torch.cuda.max_memory_allocated())
            peak_reserved = int(torch.cuda.max_memory_reserved())
            llm.exit()
            llm = None
        if original_finalize is not None and finalize_cls is not None:
            finalize_cls.finalize_output = original_finalize
            original_finalize = None
        if original_postprocess is not None and scheduler_cls is not None:
            scheduler_cls.postprocess = original_postprocess
            original_postprocess = None
        child_finished_perf = time.perf_counter()
        result = {
            "schema": "nvarc-uno-grid-benchmark-repeat-cell-v1",
            "status": "complete",
            "created_unix": child_started_unix,
            "finished_unix": time.time(),
            "case": case,
            "scope": "Synthetic grid-copy throughput only; no ARC score",
            "model": str(model),
            "adapter": str(adapter) if args.decoder == "uno" else None,
            "warmup_generations": WARMUP_GENERATIONS,
            "measured_repetitions": int(args.repetitions),
            "order_balance": {
                "load_order": int(case["load_order"]),
                # The two resident loads at each concurrency are deliberately
                # interleaved as ABBA (c1) or BAAB (c15).  Keep this metadata
                # aligned with the actual case order; the old labels described
                # the superseded four-load design and were misleading.
                "within_concurrency": "ABBA" if case["concurrency"] == 1 else "BAAB",
            },
            "prefix_cache_policy": "preserved_between_repetitions_warm_cache",
            "runtime": {
                "source_root": str(source_root),
                "weight_staging": staging_meta,
                "attention_backend": base.ATTENTION_BACKEND,
                "max_model_len": base.EXPECTED_MAX_MODEL_LEN,
                "max_num_batched_tokens": base.MAX_NUM_BATCHED_TOKENS,
                "max_num_seqs": int(case["concurrency"]),
                "gpu_memory_utilization": base.GPU_MEMORY_UTILIZATION,
                "tensor_parallel_size": 1,
                "adapter_active": args.decoder == "uno",
                "decode_timing": True,
            },
            "sampling": {
                "temperature": 0.0,
                "top_k": None,
                "top_p": None,
                "max_tokens": base.EXPECTED_MAX_NEW_TOKENS,
                "stop_token_ids": [base.STOP_TOKEN_ID],
                "mask_token_id": base.MASK_TOKEN_ID,
                "noise_mode": "random_uniform",
                "diffusion_block_size": block,
                "seed": base.EXPECTED_SEED,
            },
            "timing": {
                "child_process_wall_seconds": child_finished_perf - child_started_perf,
                "model_load_seconds": load_finished - load_started,
                "warmup_generation_seconds_excluded": warmup["generation_seconds"],
                "measured_generation_seconds": measured_generation_seconds,
                "measured_timing": measured_timing,
                "cuda_timing_enabled": True,
            },
            "memory": {
                "peak_allocated_bytes": peak_allocated,
                "peak_reserved_bytes": peak_reserved,
            },
            "warmup": warmup,
            "repetitions": measured,
            "aggregate": {
                "exact_expected_count_total": sum(item["exact_expected_count"] for item in measured),
                "exact_expected_count_per_repetition": [item["exact_expected_count"] for item in measured],
                "eos_count_total": sum(item["eos_count"] for item in measured),
                "cap_count_total": sum(item["cap_count"] for item in measured),
                "forward_count_total": measured_timing["forward_count"],
                "accepted_count_total": sum(item["accepted_count"] for item in measured),
                "returned_output_tokens_total": measured_output_tokens,
                "output_tokens_per_measured_second": measured_output_tokens / measured_generation_seconds,
            },
            "input_binding": input_meta,
            "warmup_excluded_from_measured_totals": True,
        }
        # Keep this explicit check near the result writer: timing is a required
        # mechanism observation, while exactness remains a reported outcome.
        if not all(item["decode_timing"].get("enabled") is True for item in measured):
            raise RepeatBenchmarkError("one or more measured repetitions lack enabled decode timing")
        atomic_json(stage_dir / "result.json", result)
        atomic_json(
            stage_dir / "PROGRESS.json",
            {
                "status": "complete",
                "completed_requests": len(prompts),
                "total_requests": len(prompts),
                "measured_repetitions": int(args.repetitions),
                "exact_expected_count_per_repetition": result["aggregate"]["exact_expected_count_per_repetition"],
                "updated_unix": time.time(),
            },
        )
        base.write_stage_status(
            stage_dir,
            status="complete",
            result_path=str(stage_dir / "result.json"),
            measured_repetitions=int(args.repetitions),
            finished_unix=time.time(),
        )
        return 0
    except BaseException as exc:
        if llm is not None:
            try:
                llm.exit()
            except BaseException:
                pass
        if original_finalize is not None and finalize_cls is not None:
            try:
                finalize_cls.finalize_output = original_finalize
            except BaseException:
                pass
        if original_postprocess is not None and scheduler_cls is not None:
            try:
                scheduler_cls.postprocess = original_postprocess
            except BaseException:
                pass
        base.atomic_object(
            stage_dir / "FAILED.json",
            {
                "schema": "nvarc-uno-grid-benchmark-repeat-cell-v1",
                "status": "failed",
                "failed_stage": stage,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "created_unix": child_started_unix,
                "finished_unix": time.time(),
            },
        )
        base.write_stage_status(
            stage_dir,
            status="failed",
            failed_stage=stage,
            error_type=type(exc).__name__,
            error=str(exc),
            failure_path=str(stage_dir / "FAILED.json"),
            finished_unix=time.time(),
        )
        return 1


def build_child_command(
    *,
    runtime_python: Path,
    script: Path,
    plan_path: Path,
    prompts_path: Path,
    prior_comparison: Path,
    source: Path,
    model: Path,
    adapter: Path,
    stage: Path,
    case: dict[str, Any],
    repetitions: int = DEFAULT_REPETITIONS,
) -> list[str]:
    return [
        str(runtime_python),
        str(script),
        "--child",
        "--plan",
        str(plan_path),
        "--prompts",
        str(prompts_path),
        "--prior-comparison",
        str(prior_comparison),
        "--source",
        str(source),
        "--model",
        str(model),
        "--adapter",
        str(adapter),
        "--case",
        case_name(case),
        "--decoder",
        str(case["decoder"]),
        "--concurrency",
        str(case["concurrency"]),
        "--block-size",
        str(case["block_size"]),
        "--repetitions",
        str(int(repetitions)),
        "--stage",
        str(stage),
    ]


def build_run_plan(
    *,
    plan: dict[str, Any],
    input_meta: dict[str, Any],
    source_meta: dict[str, Any],
    checkpoint_meta: dict[str, Any],
    adapter_meta: dict[str, Any],
    smoke_meta: dict[str, Any],
    prior_meta: dict[str, Any],
    runtime_python: Path,
    source_root: Path,
    model_path: Path,
    adapter_path: Path,
    repetitions: int,
) -> dict[str, Any]:
    return {
        "schema": "nvarc-uno-grid-benchmark-repeats-v1",
        "status": "prepared_not_launched",
        "created_unix": time.time(),
        "scope": "Synthetic grid-copy throughput only; no ARC score",
        "quality_claim": "none; repeatability and timing instrumentation only",
        "frozen_input_plan": plan,
        "input_binding": input_meta,
        "prior_completed_run": prior_meta,
        "source": source_meta,
        "checkpoint": checkpoint_meta,
        "adapter": adapter_meta,
        "adapter_smoke_admission": smoke_meta,
        "runtime": {
            "python": str(runtime_python),
            "source_root": str(source_root),
            "model": str(model_path),
            "adapter": str(adapter_path),
            "attention_backend": base.ATTENTION_BACKEND,
            "max_model_len": base.EXPECTED_MAX_MODEL_LEN,
            "max_num_batched_tokens": base.MAX_NUM_BATCHED_TOKENS,
            "gpu_memory_utilization": base.GPU_MEMORY_UTILIZATION,
            "tensor_parallel_size": 1,
            "temperature": 0.0,
            "decode_timing": True,
        },
        "warmup_generations": WARMUP_GENERATIONS,
        "measured_repetitions": int(repetitions),
        "matrix": balanced_cases(),
        "load_order": [case_name(case) for case in balanced_cases()],
        "order_balance": {
            "c1": [case_name(case) for case in balanced_cases() if case["concurrency"] == 1],
            "c15": [case_name(case) for case in balanced_cases() if case["concurrency"] == 15],
            "patterns": {"c1": "ABBA", "c15": "BAAB"},
            "resident_engine_scope": "one engine per child; warm-up and all measured repetitions use that resident engine",
            "rationale": "ABBA/BAAB balances first-load effects within each concurrency without keeping two 4B engines resident simultaneously.",
        },
        "prefix_cache_policy": "preserve resident-engine prompt prefix cache and explicitly measure warm-cache repetitions",
        "measurements": {
            "warmup": "one generation per resident engine, recorded but excluded from measured totals",
            "per_repetition": "outputs, raw/returned token IDs, exactness, EOS/stop/cap, forwards, accepts, CUDA model GPU ms, decode-step wall ms",
            "measured_totals": "sum of measured repetitions only; warm-up excluded",
        },
        "disclosure": "Synthetic-copy prompts are not ARC quality evidence; prior run was exact 15/15 for both decoders at c1 and c15.",
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "helper_sha256": sha256_file(Path(base.__file__).resolve()),
    }


def prepare_preflight(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], Path, Path, Path]:
    output = _require_8t(Path(args.output), "output")
    if output.exists():
        raise RepeatBenchmarkError(f"output already exists; refusing overwrite: {output}")
    plan_path = _require_8t(Path(args.plan), "frozen input plan")
    prompts_path = _require_8t(Path(args.prompts), "frozen prompts")
    source_root = _require_8t(Path(args.source), "source")
    model_path = _require_8t(Path(args.model), "model")
    adapter_path = _require_8t(Path(args.adapter), "adapter")
    prior_path = _require_8t(Path(args.prior_comparison), "prior comparison")
    runtime_python = base.validate_runtime_python(Path(args.runtime_python))
    plan, prompts, input_meta = validate_repeat_inputs(plan_path, prompts_path, prior_path)
    smoke_meta = base.validate_smoke_admission(Path(args.smoke_output).resolve())
    ar = _load_ar_module()
    expected_source = (ar.BASE / "source").resolve()
    if source_root != expected_source:
        raise RepeatBenchmarkError(f"source differs from pinned AR source: {source_root} != {expected_source}")
    source_meta = ar.validate_source(source_root)
    checkpoint_meta = base.bind_checkpoint_hashes(model_path, Path(args.checkpoint_receipt))
    adapter_meta = base.bind_adapter(adapter_path)
    prior_meta = input_meta["prior_comparison"]
    run_plan = build_run_plan(
        plan=plan,
        input_meta=input_meta,
        source_meta=source_meta,
        checkpoint_meta=checkpoint_meta,
        adapter_meta=adapter_meta,
        smoke_meta=smoke_meta,
        prior_meta=prior_meta,
        runtime_python=runtime_python,
        source_root=source_root,
        model_path=model_path,
        adapter_path=adapter_path,
        repetitions=int(args.repetitions),
    )
    run_plan["prompt_count"] = len(prompts)
    run_plan["prompt_file_copy"] = "PROMPTS.json"
    return run_plan, {"plan": plan, "prompts": prompts}, output, runtime_python, source_root


def build_comparisons(output: Path) -> dict[str, Any]:
    results = {case_name(case): read_json(output / case_name(case) / "result.json") for case in balanced_cases()}
    comparisons = []
    for concurrency in (1, 15):
        group = [case for case in balanced_cases() if int(case["concurrency"]) == concurrency]
        ar_cases = [case for case in group if case["decoder"] == "ar"]
        uno_cases = [case for case in group if case["decoder"] == "uno"]
        ar_results = [results[case_name(case)] for case in ar_cases]
        uno_results = [results[case_name(case)] for case in uno_cases]
        if len(ar_results) != 2 or len(uno_results) != 2:
            raise RepeatBenchmarkError(f"expected two resident loads per decoder at c{concurrency}")
        repetitions = []
        for decoder, decoder_cases, decoder_results in (("ar", ar_cases, ar_results), ("uno", uno_cases, uno_results)):
            for case, result in zip(decoder_cases, decoder_results, strict=True):
                for repetition in result["repetitions"]:
                    repetitions.append(
                        {
                            "decoder": decoder,
                            "case": case_name(case),
                            "engine_occurrence": case["engine_occurrence"],
                            "repetition": repetition["repetition"],
                            "generation_seconds": repetition["generation_seconds"],
                            "exact_expected_count": repetition["exact_expected_count"],
                            "cap_count": repetition["cap_count"],
                            "timing_summary": repetition["timing_summary"],
                        }
                    )

        def measured_summary(
            decoder_cases: list[dict[str, Any]],
            decoder_results: list[dict[str, Any]],
        ) -> dict[str, Any]:
            reps = [rep for result in decoder_results for rep in result["repetitions"]]
            generation_seconds = sum(float(rep["generation_seconds"]) for rep in reps)
            timing_keys = (
                "decode_step_wall_seconds",
                "model_gpu_seconds",
                "exposed_non_model_seconds",
                "forward_count",
                "decode_steps",
                "step_wall_ms_total",
                "model_gpu_ms_total",
                "exposed_non_model_ms_total",
            )
            timing = {key: sum(float(rep["timing_summary"][key]) for rep in reps) for key in timing_keys}
            exact = sum(int(rep["exact_expected_count"]) for rep in reps)
            caps = sum(int(rep["cap_count"]) for rep in reps)
            outputs = sum(
                int(record["returned_token_count"])
                for result in decoder_results
                for rep in result["repetitions"]
                for record in rep["records"]
            )
            return {
                "resident_load_count": len(decoder_results),
                "measured_repetition_count": len(reps),
                "generation_seconds_total": generation_seconds,
                "generation_seconds_mean": generation_seconds / len(reps),
                "exact_expected_count_total": exact,
                "exact_expected_count_per_repetition": [int(rep["exact_expected_count"]) for rep in reps],
                "cap_count_total": caps,
                "returned_output_tokens_total": outputs,
                "output_tokens_per_measured_second": outputs / generation_seconds if generation_seconds else 0.0,
                "timing_total": timing,
                "per_resident_load": [
                    {
                        "case": case_name(case),
                        "engine_occurrence": case["engine_occurrence"],
                        "warmup_generation_seconds_excluded": result["timing"]["warmup_generation_seconds_excluded"],
                        "measured_generation_seconds": result["timing"]["measured_generation_seconds"],
                        "exact_expected_count_per_repetition": result["aggregate"]["exact_expected_count_per_repetition"],
                    }
                    for case, result in zip(decoder_cases, decoder_results, strict=True)
                ],
            }
        comparisons.append(
            {
                "concurrency": concurrency,
                "ar_cases": [case_name(case) for case in ar_cases],
                "uno_cases": [case_name(case) for case in uno_cases],
                "ar_aggregate": measured_summary(ar_cases, ar_results),
                "uno_aggregate": measured_summary(uno_cases, uno_results),
                "repetitions": repetitions,
            }
        )
    return {
        "schema": "nvarc-uno-grid-benchmark-repeats-comparison-v1",
        "status": "complete",
        "scope": "Synthetic grid-copy throughput only; no ARC score",
        "quality_claim": "none; repeatability and timing instrumentation only",
        "warmup_excluded_from_measured_totals": True,
        "order_balance": {"c1": "ABBA", "c15": "BAAB"},
        "prefix_cache_policy": "preserved resident-engine prompt prefix cache; warm-cache repetitions are measured explicitly",
        "comparisons": comparisons,
    }


def run_parent(args: argparse.Namespace) -> int:
    run_plan, frozen, output, runtime_python, source_root = prepare_preflight(args)
    model_path = _require_8t(Path(args.model), "model")
    adapter_path = _require_8t(Path(args.adapter), "adapter")
    plan_path = _require_8t(Path(args.plan), "frozen input plan")
    prompts_path = _require_8t(Path(args.prompts), "frozen prompts")
    prior_path = _require_8t(Path(args.prior_comparison), "prior comparison")
    ar = _load_ar_module()
    q = ar.q
    q._require_8t_mounted()
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "PLAN.json", run_plan)
    atomic_json(output / "PROMPTS.json", frozen["prompts"])
    started = time.perf_counter()
    run_status: dict[str, Any] = {
        "schema": "nvarc-uno-grid-benchmark-repeats-status-v1",
        "status": "prepared",
        "scope": "Synthetic grid-copy throughput only; no ARC score",
        "cases_total": len(BALANCED_ORDER),
        "cases_completed": 0,
        "current_case": None,
        "cases": [
            {"name": case_name(case), "decoder": case["decoder"], "concurrency": case["concurrency"], "status": "pending"}
            for case in balanced_cases()
        ],
        "updated_unix": time.time(),
    }
    atomic_json(output / "STATUS.json", run_status)
    try:
        with q.owned_lock(Path(args.gpu_lock), require_8t=False):
            for index, case in enumerate(balanced_cases()):
                name = case_name(case)
                stage_dir = output / name
                stage_dir.mkdir(parents=False, exist_ok=False)
                command = build_child_command(
                    runtime_python=runtime_python,
                    script=Path(__file__).resolve(),
                    plan_path=plan_path,
                    prompts_path=prompts_path,
                    prior_comparison=prior_path,
                    source=source_root,
                    model=model_path,
                    adapter=adapter_path,
                    stage=stage_dir,
                    case=case,
                    repetitions=int(args.repetitions),
                )
                atomic_json(stage_dir / "COMMAND.json", {"argv": command, "case": case, "created_unix": time.time()})
                run_status["status"] = "running"
                run_status["current_case"] = name
                run_status["cases"][index].update(status="waiting_for_gpu", started_unix=time.time())
                run_status["updated_unix"] = time.time()
                atomic_json(output / "STATUS.json", run_status)
                base.write_stage_status(stage_dir, schema="nvarc-uno-grid-benchmark-repeat-stage-status-v1", status="waiting_for_gpu", case=case)
                q.wait_for_empty_gpu(wait_seconds=float(args.gpu_wait_seconds))
                run_status["cases"][index].update(status="running", launched_unix=time.time())
                run_status["updated_unix"] = time.time()
                atomic_json(output / "STATUS.json", run_status)
                base.write_stage_status(stage_dir, status="running", launched_unix=time.time())
                log_path = stage_dir / "runner.log"
                stage_started = time.perf_counter()
                with log_path.open("w", encoding="utf-8") as log:
                    completed = subprocess.run(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                        env={**q._base_environment(), "PYTHONUNBUFFERED": "1"},
                    )
                elapsed = time.perf_counter() - stage_started
                if completed.returncode != 0 or not (stage_dir / "result.json").is_file():
                    run_status["status"] = "failed"
                    run_status["error"] = f"{name} exited {completed.returncode}"
                    run_status["cases"][index].update(status="failed", returncode=completed.returncode, wall_seconds=elapsed)
                    run_status["updated_unix"] = time.time()
                    atomic_json(output / "STATUS.json", run_status)
                    raise RepeatBenchmarkError(f"{name} failed; inspect {log_path}")
                result = read_json(stage_dir / "result.json")
                if not isinstance(result, dict) or result.get("status") != "complete":
                    raise RepeatBenchmarkError(f"{name} result is not complete")
                run_status["cases"][index].update(status="complete", returncode=0, wall_seconds=elapsed)
                run_status["cases_completed"] = index + 1
                run_status["updated_unix"] = time.time()
                atomic_json(output / "STATUS.json", run_status)
                base.write_stage_status(stage_dir, status="complete", result_path=str(stage_dir / "result.json"), wall_seconds=elapsed)
        comparison = build_comparisons(output)
        atomic_json(output / "COMPARISON.json", comparison)
        run_status.update(
            status="complete",
            current_case=None,
            finished_unix=time.time(),
            wall_seconds=time.perf_counter() - started,
            comparisons_path=str(output / "COMPARISON.json"),
            updated_unix=time.time(),
        )
        atomic_json(output / "STATUS.json", run_status)
        return 0
    except BaseException as exc:
        run_status.update(status="failed", error_type=type(exc).__name__, error=str(exc), finished_unix=time.time(), wall_seconds=time.perf_counter() - started, updated_unix=time.time())
        atomic_json(output / "STATUS.json", run_status)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PREPARED / "INPUT_PLAN.json")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PREPARED / "PROMPTS.json")
    parser.add_argument("--prior-comparison", type=Path, default=DEFAULT_PRIOR_COMPARISON)
    parser.add_argument("--source", type=Path, default=base.DEFAULT_SOURCE)
    parser.add_argument("--model", type=Path, default=base.DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=base.DEFAULT_ADAPTER)
    parser.add_argument("--smoke-output", type=Path, default=base.DEFAULT_SMOKE)
    parser.add_argument("--checkpoint-receipt", type=Path, default=base.DEFAULT_AR_PLAN)
    parser.add_argument("--runtime-python", type=Path, default=base.DEFAULT_RUNTIME_PYTHON)
    parser.add_argument("--gpu-lock", type=Path, default=base.DEFAULT_GPU_LOCK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--gpu-wait-seconds", type=float, default=30.0)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case")
    parser.add_argument("--decoder", choices=("ar", "uno"))
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--stage", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 2 <= int(args.repetitions) <= 10:
        raise SystemExit("--repetitions must be between 2 and 10")
    if args.child:
        required = (args.case, args.decoder, args.concurrency, args.block_size, args.stage)
        if any(value is None for value in required):
            raise SystemExit("--child requires --case, --decoder, --concurrency, --block-size, and --stage")
        return run_child(args)
    if args.validate_only:
        plan, _prompts, input_meta = validate_repeat_inputs(args.plan, args.prompts, args.prior_comparison)
        print(json.dumps({
            "status": "validated_not_launched",
            "cases": balanced_cases(),
            "repetitions": int(args.repetitions),
            "warmup_generations": WARMUP_GENERATIONS,
            "plan_sha256": input_meta["plan_sha256"],
            "prompts_sha256": input_meta["prompts_sha256"],
            "prior_comparison_sha256": input_meta["prior_comparison"]["sha256"],
            "quality_claim": "none; repeatability and timing instrumentation only",
            "frozen_plan_status": plan.get("status"),
        }, indent=2))
        return 0
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
