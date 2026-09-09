#!/usr/bin/env python3
"""Run the frozen NVARC 4B AR/Uno synthetic grid benchmark.

The benchmark is deliberately a launcher rather than a model implementation:
the pinned Nano-Uno source remains untouched and every matrix cell runs in a
fresh child process.  The parent owns the shared local GPU lease, records
durable stage state, and writes a comparison only after all four cells have
completed.  This measures synthetic grid-copy throughput and output
compatibility; it does not score ARC.

The default input directory is the root-prepared, immutable plan.  The
default output directory is a separate fresh directory on the approved 8T
volume.  A second invocation against an existing output directory is refused
so a partial run cannot be silently overwritten or resumed with different
settings.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Iterable


RUN_ROOT = Path(__file__).resolve().parents[1]
RUN_BASE = Path("/media/jcole75/8T/arc2026-runs")
DEFAULT_PREPARED = RUN_BASE / "nvarc_uno_grid_benchmark_20260909_prepared"
DEFAULT_OUTPUT = RUN_BASE / "nvarc_uno_grid_benchmark_20260909"
DEFAULT_SMOKE = RUN_BASE / "nvarc_uno_adapter_smoke_20260909"
DEFAULT_AR_PLAN = RUN_BASE / "nvarc_uno_ar_canary_20260909_retry2" / "PLAN.json"
DEFAULT_RUNTIME_PYTHON = Path(
    "/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python"
)
DEFAULT_GPU_LOCK = Path(
    "/home/jcole75/arc2026/work/runtime/arc-local3090-research.lock"
)
DEFAULT_SOURCE = RUN_BASE / "uno_feasibility_20260908" / "source"
DEFAULT_MODEL = Path(
    "/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle"
)
DEFAULT_ADAPTER = RUN_BASE / "nvarc_uno_bf16_canary_20260909" / "adapter"

EXPECTED_ITEMS = 15
EXPECTED_PROMPT_LENGTH = 383
EXPECTED_OUTPUT_LENGTH = 71
EXPECTED_MAX_NEW_TOKENS = 256
EXPECTED_MAX_MODEL_LEN = 1024
EXPECTED_SEED = 20260909
STOP_TOKEN_ID = 15
MASK_TOKEN_ID = 13
# One unchunked prefill can admit all 15 x 383-token prompts.  The model
# context remains 1024; this only controls the prefill batch budget.
MAX_NUM_BATCHED_TOKENS = 8192
GPU_MEMORY_UTILIZATION = 0.6
ATTENTION_BACKEND = "fa2"
MATRIX = (
    {"decoder": "ar", "concurrency": 1, "block_size": 1},
    {"decoder": "uno", "concurrency": 1, "block_size": 4},
    {"decoder": "ar", "concurrency": 15, "block_size": 1},
    {"decoder": "uno", "concurrency": 15, "block_size": 4},
)


class BenchmarkError(RuntimeError):
    """A fail-closed input, admission, or stage error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise BenchmarkError(f"missing JSON file: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"cannot read JSON file {path}: {exc}") from exc


def atomic_value(path: Path, value: Any) -> None:
    """Atomically write a JSON object or list below an already approved root."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def atomic_object(path: Path, value: dict[str, Any]) -> None:
    atomic_value(path, value)


def is_under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def require_8t(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if not is_under(resolved, Path("/media/jcole75/8T")):
        raise BenchmarkError(f"{label} must remain on /media/jcole75/8T: {resolved}")
    return resolved


def require_existing_file(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_file():
        raise BenchmarkError(f"{label} is missing: {resolved}")
    return resolved


def expected_cases(plan: dict[str, Any]) -> list[dict[str, Any]]:
    matrix = plan.get("matrix")
    if not isinstance(matrix, list):
        raise BenchmarkError("frozen plan matrix is missing")
    normalized = [
        {
            "decoder": str(item.get("decoder")),
            "concurrency": int(item.get("concurrency", -1)),
            "block_size": int(item.get("block_size", -1)),
        }
        for item in matrix
        if isinstance(item, dict)
    ]
    if normalized != [dict(item) for item in MATRIX]:
        raise BenchmarkError(
            f"frozen matrix differs from required AR/Uno c1/c15 matrix: {matrix!r}"
        )
    return normalized


def validate_plan_and_prompts(
    plan_path: Path,
    prompts_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    plan_path = require_existing_file(plan_path.resolve(), "frozen plan")
    prompts_path = require_existing_file(prompts_path.resolve(), "frozen prompts")
    plan = read_json(plan_path)
    prompts = read_json(prompts_path)
    if not isinstance(plan, dict):
        raise BenchmarkError("frozen plan must be a JSON object")
    if plan.get("status") != "prepared_not_launched":
        raise BenchmarkError(
            "refusing a plan that is not root-prepared/not-launched: "
            f"{plan.get('status')!r}"
        )
    if not isinstance(prompts, list) or len(prompts) != EXPECTED_ITEMS:
        raise BenchmarkError(
            f"frozen prompts must contain exactly {EXPECTED_ITEMS} items"
        )
    prompt_digest = sha256_file(prompts_path)
    if prompt_digest != plan.get("prompt_sha256"):
        raise BenchmarkError(
            "PROMPTS.json does not match the frozen plan prompt_sha256: "
            f"{prompt_digest} != {plan.get('prompt_sha256')}"
        )
    if int(plan.get("items", -1)) != EXPECTED_ITEMS:
        raise BenchmarkError("frozen plan item count is not 15")
    if plan.get("prompt_lengths") != [EXPECTED_PROMPT_LENGTH]:
        raise BenchmarkError("frozen plan prompt length is not [383]")
    if int(plan.get("expected_output_length", -1)) != EXPECTED_OUTPUT_LENGTH:
        raise BenchmarkError("frozen expected output length is not 71")
    if int(plan.get("max_new_tokens", -1)) != EXPECTED_MAX_NEW_TOKENS:
        raise BenchmarkError("frozen max_new_tokens is not 256")
    if int(plan.get("max_model_len", -1)) != EXPECTED_MAX_MODEL_LEN:
        raise BenchmarkError("frozen max_model_len is not 1024")
    if int(plan.get("seed", -1)) != EXPECTED_SEED:
        raise BenchmarkError("frozen seed differs from 20260909")
    cases = expected_cases(plan)

    ids: list[str] = []
    for index, item in enumerate(prompts):
        if not isinstance(item, dict):
            raise BenchmarkError(f"prompt {index} is not an object")
        prompt_id = item.get("id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise BenchmarkError(f"prompt {index} has no stable id")
        if prompt_id in ids:
            raise BenchmarkError(f"duplicate prompt id: {prompt_id}")
        ids.append(prompt_id)
        prompt_ids = item.get("prompt_ids")
        expected_ids = item.get("expected_copy_ids")
        if (
            not isinstance(prompt_ids, list)
            or len(prompt_ids) != EXPECTED_PROMPT_LENGTH
            or any(isinstance(value, bool) or not isinstance(value, int) for value in prompt_ids)
            or any(value < 0 or value > 15 for value in prompt_ids)
        ):
            raise BenchmarkError(f"prompt {prompt_id} does not contain 383 compact ids")
        if (
            not isinstance(expected_ids, list)
            or len(expected_ids) != EXPECTED_OUTPUT_LENGTH
            or any(isinstance(value, bool) or not isinstance(value, int) for value in expected_ids)
            or any(value < 0 or value > 15 for value in expected_ids)
        ):
            raise BenchmarkError(f"prompt {prompt_id} does not contain 71 expected ids")
        if int(item.get("prompt_length", -1)) != EXPECTED_PROMPT_LENGTH:
            raise BenchmarkError(f"prompt {prompt_id} prompt_length is not 383")

    return plan, prompts, {
        "plan_path": str(plan_path),
        "prompts_path": str(prompts_path),
        "plan_sha256": sha256_file(plan_path),
        "prompts_sha256": prompt_digest,
        "prompt_ids": ids,
        "cases": cases,
    }


def validate_smoke_admission(smoke_root: Path) -> dict[str, Any]:
    """Require the completed two-prompt exact AR/Uno adapter smoke."""

    smoke_root = require_existing_file(smoke_root / "STATUS.json", "adapter smoke status").parent
    status = read_json(smoke_root / "STATUS.json")
    if not isinstance(status, dict) or status.get("status") != "complete":
        raise BenchmarkError(
            "adapter smoke is not complete; refusing grid benchmark: "
            f"{status.get('status') if isinstance(status, dict) else status!r}"
        )
    if status.get("adapter_engine_load_verified") is not True:
        raise BenchmarkError("adapter smoke did not verify engine adapter loading")
    exact = status.get("exact_match")
    if exact != [True, True] and exact != (True, True):
        raise BenchmarkError(f"adapter smoke admission is not exact 2/2: {exact!r}")
    arm_files: dict[str, Any] = {}
    for arm in ("ar", "uno"):
        path = smoke_root / f"{arm}.json"
        result = read_json(path)
        if not isinstance(result, dict) or result.get("status") != "complete":
            raise BenchmarkError(f"adapter smoke {arm} result is not complete")
        normalized = result.get("normalized_token_ids")
        if not isinstance(normalized, list) or len(normalized) != 2:
            raise BenchmarkError(f"adapter smoke {arm} did not return two outputs")
        arm_files[arm] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "status": result.get("status"),
            "output_count": len(normalized),
        }
    return {
        "status_path": str(smoke_root / "STATUS.json"),
        "status_sha256": sha256_file(smoke_root / "STATUS.json"),
        "status": status,
        "arms": arm_files,
    }


def bind_checkpoint_hashes(
    model_path: Path,
    receipt_path: Path = DEFAULT_AR_PLAN,
) -> dict[str, Any]:
    """Bind the known model files to the verified prior AR checkpoint receipt.

    The prior AR plan already hashed both multi-gigabyte shards.  Reusing that
    receipt avoids an unnecessary second full read of the 8T disk before the
    benchmark.  File presence and exact model-path identity are checked here;
    the receipt itself is hash-bound in the output run plan.
    """

    model_path = require_8t(model_path, "model")
    receipt_path = require_existing_file(receipt_path, "checkpoint hash receipt")
    receipt = read_json(receipt_path)
    if not isinstance(receipt, dict):
        raise BenchmarkError("checkpoint hash receipt is not an object")
    declared_model = Path(str(receipt.get("model", ""))).resolve()
    if declared_model != model_path:
        raise BenchmarkError(
            f"checkpoint receipt model differs from requested model: {declared_model} != {model_path}"
        )
    entries = receipt.get("model_files_sha256")
    if not isinstance(entries, dict) or not entries:
        raise BenchmarkError("checkpoint receipt has no model_files_sha256")
    required = {
        "config.json",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    if not required.issubset(entries):
        raise BenchmarkError("checkpoint receipt omits required model files")
    bindings: dict[str, Any] = {}
    for name, expected in sorted(entries.items()):
        relative = Path(str(name))
        if relative.is_absolute() or ".." in relative.parts:
            raise BenchmarkError(f"unsafe checkpoint receipt path: {name!r}")
        path = model_path / relative
        if not path.is_file():
            raise BenchmarkError(f"checkpoint file is missing: {path}")
        bindings[str(name)] = {
            "path": str(path),
            "sha256": str(expected),
            "bytes": path.stat().st_size,
        }
    return {
        "model": str(model_path),
        "source_receipt": str(receipt_path),
        "source_receipt_sha256": sha256_file(receipt_path),
        "hashes_reused_from_verified_receipt": True,
        "files": bindings,
    }


def bind_adapter(adapter_path: Path) -> dict[str, Any]:
    adapter_path = require_8t(adapter_path, "adapter")
    if not adapter_path.is_dir():
        raise BenchmarkError(f"adapter directory is missing: {adapter_path}")
    required = ("adapter_config.json", "adapter_model.safetensors")
    files: dict[str, Any] = {}
    for name in required:
        path = require_existing_file(adapter_path / name, f"adapter file {name}")
        files[name] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    return {"path": str(adapter_path), "files": files}


def load_ar_module() -> Any:
    """Import only the pinned AR canary module, which exposes the queue helper."""

    base = RUN_BASE / "uno_feasibility_20260908"
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))
    try:
        import run_nvarc_uno_ar_canary_20260909 as ar
    except ImportError as exc:
        raise BenchmarkError(f"cannot import pinned AR canary helper: {exc}") from exc
    return ar


def validate_runtime_python(runtime_python: Path) -> Path:
    # Keep the declared venv launcher path.  It is a symlink to the pinned UV
    # interpreter; resolving it would make a valid runtime appear outside the
    # canonical ext4 runtime prefix.
    resolved = runtime_python.absolute()
    expected_prefix = Path("/home/jcole75/arc2026/work/runtime").absolute()
    try:
        resolved.relative_to(expected_prefix)
    except ValueError:
        raise BenchmarkError(f"runtime Python must be under pinned ext4 runtime: {resolved}")
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise BenchmarkError(f"runtime Python is missing or not executable: {resolved}")
    return resolved


def case_name(case: dict[str, Any]) -> str:
    return f"{case['decoder']}_c{case['concurrency']}"


def build_run_plan(
    *,
    plan: dict[str, Any],
    input_meta: dict[str, Any],
    source_meta: dict[str, Any],
    checkpoint_meta: dict[str, Any],
    adapter_meta: dict[str, Any],
    smoke_meta: dict[str, Any],
    runtime_python: Path,
    source_root: Path,
    model_path: Path,
    adapter_path: Path,
) -> dict[str, Any]:
    source_meta = dict(source_meta)
    source_receipt = Path(str(source_meta.get("source_receipt", "")))
    if source_receipt.is_file():
        source_meta["source_receipt_sha256"] = sha256_file(source_receipt)
    return {
        "schema": "nvarc-uno-grid-benchmark-run-v1",
        "status": "prepared_not_launched",
        "created_unix": time.time(),
        "scope": plan.get("scope"),
        "quality_claim": "none; synthetic grid-copy throughput only; no ARC score",
        "frozen_input_plan": plan,
        "input_binding": input_meta,
        "source": source_meta,
        "checkpoint": checkpoint_meta,
        "adapter": adapter_meta,
        "adapter_smoke_admission": smoke_meta,
        "runtime": {
            "python": str(runtime_python),
            "source_root": str(source_root),
            "model": str(model_path),
            "adapter": str(adapter_path),
            "attention_backend": ATTENTION_BACKEND,
            "max_model_len": EXPECTED_MAX_MODEL_LEN,
            "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "tensor_parallel_size": 1,
            "hf_local_files_only": True,
            "temperature": 0.0,
            "top_k": None,
            "top_p": None,
            "stop_token_ids": [STOP_TOKEN_ID],
            "mask_token_id": MASK_TOKEN_ID,
            "noise_mode": "random_uniform",
        },
        "seed": EXPECTED_SEED,
        "matrix": [
            {**case, "name": case_name(case)}
            for case in expected_cases(plan)
        ],
        "measurements": {
            "startup_inclusive_wall": "parent subprocess wall from launch through terminal result",
            "model_load": "child LLM construction through CUDA synchronize",
            "generation": "child LLM.generate through CUDA synchronize",
            "output": "raw and finalized token IDs, EOS/stop/cap, failures, per-sequence stats",
            "accepted_tokens_per_forward": "stats.accepts / stats.forwards, per sequence and aggregate",
        },
        "disclosure": (
            "Each matrix cell loads a fresh engine. Fixed order is AR then Uno at c1, "
            "then AR then Uno at c15; cold-load/order effects are retained in timings."
        ),
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }


def write_stage_status(stage_dir: Path, **updates: Any) -> None:
    current: dict[str, Any] = {}
    status_path = stage_dir / "STATUS.json"
    if status_path.is_file():
        loaded = read_json(status_path)
        if isinstance(loaded, dict):
            current.update(loaded)
    current.update(updates)
    current["updated_unix"] = time.time()
    atomic_object(status_path, current)


def _capture_runtime_output_metadata():
    """Capture scheduler finish reasons inside this child process only.

    ``LLMEngine.finalize_output`` intentionally removes terminal IDs before it
    returns.  Length-based inference would confuse an EOS finish with a token
    cap, especially for block decoding, so the wrapper records the scheduler's
    actual stop/cap decision before calling the untouched implementation.
    """

    from nano_vllm_uno.engine.llm_engine import LLMEngine
    from nano_vllm_uno.engine.scheduler import Scheduler

    original_finalize = LLMEngine.finalize_output
    original_postprocess = Scheduler.postprocess
    finish_by_sequence: dict[int, dict[str, Any]] = {}
    finalize_queue: list[dict[str, Any]] = []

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
                reason = (
                    "max_token_cap"
                    if seq.num_completion_tokens >= int(limit)
                    else None
                )
            finish_by_sequence[int(seq.seq_id)] = {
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
        output = original_finalize(
            self, token_ids, stats, sampling_params, detokenize=detokenize
        )
        if not finalize_queue:
            # Sequence IDs are assigned in prompt order in this fresh child.
            finalize_queue.extend(
                finish_by_sequence[key]
                for key in sorted(finish_by_sequence)
            )
        output["_benchmark_raw_token_ids"] = raw
        output["_benchmark_finish_metadata"] = (
            finalize_queue.pop(0) if finalize_queue else None
        )
        return output

    Scheduler.postprocess = wrapped_postprocess
    LLMEngine.finalize_output = wrapped_finalize
    return LLMEngine, original_finalize, Scheduler, original_postprocess


def _safe_decode_timing(llm: Any) -> dict[str, Any] | None:
    getter = getattr(llm, "get_decode_timing", None)
    if not callable(getter):
        return None
    try:
        timing = getter()
    except Exception as exc:  # Runtime may not expose timing in all builds.
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    if isinstance(timing, dict):
        return {"available": True, **timing}
    return {"available": True, "value": repr(timing)}


def run_child(args: argparse.Namespace) -> int:
    """Run one isolated AR or Uno cell and write only its stage directory."""

    stage_dir = require_8t(Path(args.stage), "stage output")
    stage_dir.mkdir(parents=True, exist_ok=True)
    child_started_unix = time.time()
    child_started_perf = time.perf_counter()
    llm = None
    original_finalize = None
    finalize_cls = None
    original_postprocess = None
    scheduler_cls = None
    stage = "imports"
    try:
        plan, prompts, input_meta = validate_plan_and_prompts(
            Path(args.plan), Path(args.prompts)
        )
        cases = expected_cases(plan)
        matches = [case for case in cases if case_name(case) == args.case]
        if len(matches) != 1:
            raise BenchmarkError(f"unknown or duplicate case: {args.case}")
        case = matches[0]
        if args.decoder != case["decoder"] or int(args.concurrency) != case["concurrency"]:
            raise BenchmarkError("child case arguments do not match frozen matrix")
        if int(args.block_size) != case["block_size"]:
            raise BenchmarkError("child block size does not match frozen matrix")
        model = require_8t(Path(args.model), "model")
        adapter = require_8t(Path(args.adapter), "adapter")
        source_root = require_8t(Path(args.source), "source")
        if not model.is_dir() or not source_root.is_dir() or not adapter.is_dir():
            raise BenchmarkError("child model/source/adapter path is not a directory")

        # Imports and all runtime patches are local to this child process.
        ar = load_ar_module()
        sys.path.insert(0, str(source_root))
        import torch

        random.seed(EXPECTED_SEED)
        torch.manual_seed(EXPECTED_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(EXPECTED_SEED)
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
        ) = _capture_runtime_output_metadata()
        block = int(case["block_size"])
        sampling_params = SamplingParams(
            temperature=0.0,
            top_k=None,
            top_p=None,
            max_tokens=EXPECTED_MAX_NEW_TOKENS,
            stop_token_ids=[STOP_TOKEN_ID],
            mask_token_id=MASK_TOKEN_ID,
            noise_mode="random_uniform",
            diffusion_block_size=block,
        )
        prompt_ids = [list(item["prompt_ids"]) for item in prompts]
        request_max_tokens = [EXPECTED_MAX_NEW_TOKENS] * len(prompt_ids)
        common_kwargs: dict[str, Any] = {
            "model": str(model),
            "tokenizer_path": str(model),
            "hf_local_files_only": True,
            "max_num_seqs": int(case["concurrency"]),
            "max_model_len": EXPECTED_MAX_MODEL_LEN,
            "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "attention_backend": ATTENTION_BACKEND,
            "max_diffusion_block_size": block,
            "cuda_graph_block_sizes": [block],
            "tensor_parallel_size": 1,
        }
        if args.decoder == "uno":
            common_kwargs.update(
                gated_lora_path=str(adapter),
                gated_lora_revision=None,
            )
        decoder_context = (
            install_model_runner_decoder(source_root=ar.BASE / "source")
            if args.decoder == "ar"
            else nullcontext()
        )
        progress_count = 0
        progress_stats = {"forwards": 0, "accepts": 0, "lookaheads": 0}

        def progress_callback(completed_stats: list[dict[str, Any]]) -> None:
            nonlocal progress_count
            progress_count += len(completed_stats)
            for stats in completed_stats:
                for key in progress_stats:
                    progress_stats[key] += int(stats.get(key, 0))
            atomic_object(
                stage_dir / "PROGRESS.json",
                {
                    "status": "generating",
                    "decoder": args.decoder,
                    "concurrency": int(args.concurrency),
                    "completed_requests": progress_count,
                    "total_requests": len(prompt_ids),
                    "aggregate_stats": progress_stats,
                    "updated_unix": time.time(),
                },
            )

        load_started = time.perf_counter()
        with decoder_context:
            llm = LLM(**common_kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            load_finished = time.perf_counter()
            stage = "generation"
            generation_started = time.perf_counter()
            outputs = llm.generate(
                prompt_ids,
                sampling_params,
                request_max_tokens=request_max_tokens,
                use_tqdm=False,
                detokenize=True,
                progress_callback=progress_callback,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            generation_finished = time.perf_counter()
            decode_timing = _safe_decode_timing(llm)
        peak_allocated = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
        peak_reserved = int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else None
        llm.exit()
        llm = None
        if original_finalize is not None and finalize_cls is not None:
            finalize_cls.finalize_output = original_finalize
            original_finalize = None
        if original_postprocess is not None and scheduler_cls is not None:
            scheduler_cls.postprocess = original_postprocess
            original_postprocess = None

        if len(outputs) != len(prompts):
            raise BenchmarkError(
                f"runtime returned {len(outputs)} outputs for {len(prompts)} prompts"
            )
        stop_token_ids = [STOP_TOKEN_ID]
        records: list[dict[str, Any]] = []
        for index, (prompt, output) in enumerate(zip(prompts, outputs, strict=True)):
            returned_ids = [int(value) for value in output.get("token_ids", [])]
            raw_ids = [
                int(value)
                for value in output.get("_benchmark_raw_token_ids", returned_ids)
            ]
            stats = {
                key: int(output.get("stats", {}).get(key, 0))
                for key in ("forwards", "accepts", "lookaheads")
            }
            eos_id = STOP_TOKEN_ID
            finish_metadata = output.get("_benchmark_finish_metadata")
            if isinstance(finish_metadata, dict):
                terminal_id = finish_metadata.get("terminal_token_id")
                terminal_id = None if terminal_id is None else int(terminal_id)
                terminal_reason = str(
                    finish_metadata.get("scheduler_reason") or "unknown"
                )
                hit_cap = terminal_reason == "max_token_cap"
            else:
                # Never infer EOS from the returned length: finalized runtime
                # outputs intentionally omit the stop token.
                terminal_id = None
                terminal_reason = "runtime_finish_metadata_missing"
                hit_cap = False
            forwards = stats["forwards"]
            accepts = stats["accepts"]
            records.append(
                {
                    "index": index,
                    "prompt_id": prompt["id"],
                    "prompt_token_ids": prompt["prompt_ids"],
                    "expected_copy_ids": prompt["expected_copy_ids"],
                    "raw_token_ids": raw_ids,
                    "token_ids": returned_ids,
                    "text": output.get("text", ""),
                    "eos_token_id": eos_id,
                    "terminal_token_id": terminal_id,
                    "terminal_reason": terminal_reason,
                    "hit_max_token_cap": hit_cap,
                    "finish_metadata": finish_metadata,
                    "returned_token_count": len(returned_ids),
                    "raw_token_count": len(raw_ids),
                    "expected_token_count": len(prompt["expected_copy_ids"]),
                    "exact_expected_copy": returned_ids == prompt["expected_copy_ids"],
                    "stats": stats,
                    "accepted_tokens_per_forward": accepts / forwards if forwards else 0.0,
                    "failure": None,
                }
            )
        aggregate = {
            key: sum(record["stats"][key] for record in records)
            for key in ("forwards", "accepts", "lookaheads")
        }
        child_finished_perf = time.perf_counter()
        result = {
            "schema": "nvarc-uno-grid-benchmark-cell-v1",
            "status": "complete",
            "created_unix": child_started_unix,
            "finished_unix": time.time(),
            "case": {
                "name": args.case,
                "decoder": args.decoder,
                "concurrency": int(args.concurrency),
                "block_size": block,
            },
            "scope": "Synthetic grid-copy throughput only; no ARC score",
            "model": str(model),
            "adapter": str(adapter) if args.decoder == "uno" else None,
            "runtime": {
                "source_root": str(source_root),
                "weight_staging": staging_meta,
                "attention_backend": ATTENTION_BACKEND,
                "max_model_len": EXPECTED_MAX_MODEL_LEN,
                "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
                "max_num_seqs": int(case["concurrency"]),
                "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
                "tensor_parallel_size": 1,
                "dtype": "model-configured; unchanged between AR/Uno",
                "adapter_active": args.decoder == "uno",
                "generic_hf_generation": False,
            },
            "sampling": {
                "temperature": 0.0,
                "top_k": None,
                "top_p": None,
                "max_tokens": EXPECTED_MAX_NEW_TOKENS,
                "stop_token_ids": stop_token_ids,
                "mask_token_id": MASK_TOKEN_ID,
                "noise_mode": "random_uniform",
                "diffusion_block_size": block,
                "seed": EXPECTED_SEED,
            },
            "timing": {
                "child_process_wall_seconds": child_finished_perf - child_started_perf,
                "model_load_seconds": load_finished - load_started,
                "generation_seconds": generation_finished - generation_started,
                "startup_inclusive_wall_seconds": child_finished_perf - child_started_perf,
                "model_load_includes_cuda_graph_capture": True,
                "generation_includes_cuda_graph_replay": True,
                "decode_timing": decode_timing,
            },
            "memory": {
                "peak_allocated_bytes": peak_allocated,
                "peak_reserved_bytes": peak_reserved,
            },
            "aggregate_stats": {
                **aggregate,
                "accepted_tokens_per_forward": (
                    aggregate["accepts"] / aggregate["forwards"]
                    if aggregate["forwards"]
                    else 0.0
                ),
                "returned_output_tokens": sum(record["returned_token_count"] for record in records),
                "raw_output_tokens": sum(record["raw_token_count"] for record in records),
                "output_tokens_per_generation_second": (
                    sum(record["returned_token_count"] for record in records)
                    / (generation_finished - generation_started)
                    if generation_finished > generation_started
                    else 0.0
                ),
            },
            "records": records,
            "failures": [],
            "input_binding": input_meta,
        }
        atomic_object(stage_dir / "result.json", result)
        atomic_object(
            stage_dir / "PROGRESS.json",
            {
                "status": "complete",
                "completed_requests": len(records),
                "total_requests": len(records),
                "aggregate_stats": aggregate,
                "updated_unix": time.time(),
            },
        )
        write_stage_status(
            stage_dir,
            status="complete",
            result_path=str(stage_dir / "result.json"),
            completed_requests=len(records),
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
        failure = {
            "schema": "nvarc-uno-grid-benchmark-cell-v1",
            "status": "failed",
            "failed_stage": stage,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "created_unix": child_started_unix,
            "finished_unix": time.time(),
            "case": {
                "name": args.case,
                "decoder": args.decoder,
                "concurrency": int(args.concurrency),
                "block_size": int(args.block_size),
            },
            "scope": "Synthetic grid-copy throughput only; no ARC score",
        }
        atomic_object(stage_dir / "FAILED.json", failure)
        write_stage_status(
            stage_dir,
            status="failed",
            failed_stage=stage,
            error_type=type(exc).__name__,
            error=str(exc),
            failure_path=str(stage_dir / "FAILED.json"),
            finished_unix=time.time(),
        )
        return 1


def _child_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", required=False)
    parser.add_argument("--decoder", choices=("ar", "uno"), required=False)
    parser.add_argument("--concurrency", type=int, required=False)
    parser.add_argument("--block-size", type=int, required=False)
    parser.add_argument("--stage", type=Path, required=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PREPARED / "PLAN.json")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PREPARED / "PROMPTS.json")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--smoke-output", type=Path, default=DEFAULT_SMOKE)
    parser.add_argument("--checkpoint-receipt", type=Path, default=DEFAULT_AR_PLAN)
    parser.add_argument("--runtime-python", type=Path, default=DEFAULT_RUNTIME_PYTHON)
    parser.add_argument("--gpu-lock", type=Path, default=DEFAULT_GPU_LOCK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpu-wait-seconds", type=float, default=30.0)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    _child_parser(parser)
    return parser


def build_child_command(
    *,
    runtime_python: Path,
    script: Path,
    plan_path: Path,
    prompts_path: Path,
    source: Path,
    model: Path,
    adapter: Path,
    stage: Path,
    case: dict[str, Any],
) -> list[str]:
    return [
        str(runtime_python),
        str(script),
        "--child",
        "--plan",
        str(plan_path),
        "--prompts",
        str(prompts_path),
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
        "--stage",
        str(stage),
    ]


def prepare_preflight(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], Path, Path, Path]:
    """Validate all immutable inputs before creating any output directory."""

    plan_path = require_8t(Path(args.plan), "plan")
    prompts_path = require_8t(Path(args.prompts), "prompts")
    source_root = require_8t(Path(args.source), "source")
    model_path = require_8t(Path(args.model), "model")
    adapter_path = require_8t(Path(args.adapter), "adapter")
    runtime_python = validate_runtime_python(Path(args.runtime_python))
    output = require_8t(Path(args.output), "output")
    if output.exists():
        raise BenchmarkError(f"output directory already exists; refusing overwrite: {output}")
    if not source_root.is_dir() or not model_path.is_dir() or not adapter_path.is_dir():
        raise BenchmarkError("source, model, and adapter must be existing directories")
    plan, prompts, input_meta = validate_plan_and_prompts(plan_path, prompts_path)
    if str(Path(plan.get("adapter", "")).resolve()) != str(adapter_path):
        raise BenchmarkError("--adapter differs from the path frozen in PLAN.json")
    smoke_meta = validate_smoke_admission(Path(args.smoke_output).resolve())
    ar = load_ar_module()
    expected_source = (ar.BASE / "source").resolve()
    if source_root != expected_source:
        raise BenchmarkError(f"source differs from pinned AR canary source: {source_root} != {expected_source}")
    source_meta = ar.validate_source(source_root)
    checkpoint_meta = bind_checkpoint_hashes(model_path, Path(args.checkpoint_receipt))
    adapter_meta = bind_adapter(adapter_path)
    run_plan = build_run_plan(
        plan=plan,
        input_meta=input_meta,
        source_meta=source_meta,
        checkpoint_meta=checkpoint_meta,
        adapter_meta=adapter_meta,
        smoke_meta=smoke_meta,
        runtime_python=runtime_python,
        source_root=source_root,
        model_path=model_path,
        adapter_path=adapter_path,
    )
    run_plan["prompt_count"] = len(prompts)
    run_plan["prompt_file_copy"] = "PROMPTS.json"
    return run_plan, {"plan": plan, "prompts": prompts, "input_meta": input_meta}, output, runtime_python, source_root


def run_parent(args: argparse.Namespace) -> int:
    run_plan, frozen, output, runtime_python, source_root = prepare_preflight(args)
    model_path = require_8t(Path(args.model), "model")
    adapter_path = require_8t(Path(args.adapter), "adapter")
    plan_path = require_8t(Path(args.plan), "plan")
    prompts_path = require_8t(Path(args.prompts), "prompts")
    ar = load_ar_module()
    q = ar.q
    q._require_8t_mounted()

    # The output directory is the only newly created run root.  The prepared
    # directory and all input files remain untouched.
    output.mkdir(parents=True, exist_ok=False)
    atomic_object(output / "PLAN.json", run_plan)
    atomic_value(output / "PROMPTS.json", frozen["prompts"])
    started_unix = time.time()
    started_perf = time.perf_counter()
    cases = [dict(case) for case in run_plan["matrix"]]
    run_status: dict[str, Any] = {
        "schema": "nvarc-uno-grid-benchmark-status-v1",
        "status": "prepared",
        "scope": "Synthetic grid-copy throughput only; no ARC score",
        "started_unix": started_unix,
        "plan_sha256": run_plan["input_binding"]["plan_sha256"],
        "prompts_sha256": run_plan["input_binding"]["prompts_sha256"],
        "cases_total": len(cases),
        "cases_completed": 0,
        "current_case": None,
        "cases": [
            {"name": case_name(case), "decoder": case["decoder"], "concurrency": case["concurrency"], "status": "pending"}
            for case in cases
        ],
        "updated_unix": time.time(),
    }
    atomic_object(output / "STATUS.json", run_status)

    try:
        with q.owned_lock(Path(args.gpu_lock), require_8t=False):
            for index, case in enumerate(cases):
                name = case_name(case)
                stage_dir = output / name
                stage_dir.mkdir(parents=False, exist_ok=False)
                command = build_child_command(
                    runtime_python=runtime_python,
                    script=Path(__file__).resolve(),
                    plan_path=plan_path,
                    prompts_path=prompts_path,
                    source=source_root,
                    model=model_path,
                    adapter=adapter_path,
                    stage=stage_dir,
                    case=case,
                )
                atomic_object(
                    stage_dir / "COMMAND.json",
                    {"argv": command, "created_unix": time.time(), "case": case},
                )
                run_status["status"] = "running"
                run_status["current_case"] = name
                run_status["cases"][index].update(status="waiting_for_gpu", started_unix=time.time())
                run_status["updated_unix"] = time.time()
                atomic_object(output / "STATUS.json", run_status)
                write_stage_status(
                    stage_dir,
                    schema="nvarc-uno-grid-benchmark-stage-status-v1",
                    status="waiting_for_gpu",
                    case=case,
                    started_unix=time.time(),
                )
                q.wait_for_empty_gpu(wait_seconds=float(args.gpu_wait_seconds))
                run_status["cases"][index].update(status="running", launched_unix=time.time())
                run_status["updated_unix"] = time.time()
                atomic_object(output / "STATUS.json", run_status)
                write_stage_status(stage_dir, status="running", launched_unix=time.time())
                stage_started_perf = time.perf_counter()
                stage_started_unix = time.time()
                log_path = stage_dir / "runner.log"
                with log_path.open("w") as log:
                    completed = subprocess.run(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                        env={**q._base_environment(), "PYTHONUNBUFFERED": "1"},
                    )
                stage_finished_perf = time.perf_counter()
                stage_finished_unix = time.time()
                run_status["cases"][index]["startup_inclusive_wall_seconds"] = stage_finished_perf - stage_started_perf
                run_status["cases"][index]["finished_unix"] = stage_finished_unix
                if completed.returncode != 0:
                    run_status["status"] = "failed"
                    run_status["error"] = f"{name} exited {completed.returncode}"
                    run_status["cases"][index].update(status="failed", returncode=completed.returncode)
                    run_status["updated_unix"] = time.time()
                    atomic_object(output / "STATUS.json", run_status)
                    write_stage_status(
                        stage_dir,
                        status="failed",
                        returncode=completed.returncode,
                        runner_log=str(log_path),
                        startup_inclusive_wall_seconds=stage_finished_perf - stage_started_perf,
                    )
                    raise BenchmarkError(f"{name} failed; inspect {log_path}")
                result_path = stage_dir / "result.json"
                if not result_path.is_file():
                    raise BenchmarkError(f"{name} exited successfully without result.json")
                result = read_json(result_path)
                if not isinstance(result, dict) or result.get("status") != "complete":
                    raise BenchmarkError(f"{name} result is not complete")
                run_status["cases"][index].update(status="complete", returncode=0)
                run_status["cases_completed"] = index + 1
                run_status["updated_unix"] = time.time()
                atomic_object(output / "STATUS.json", run_status)
                write_stage_status(
                    stage_dir,
                    status="complete",
                    returncode=0,
                    result_path=str(result_path),
                    runner_log=str(log_path),
                    startup_inclusive_wall_seconds=stage_finished_perf - stage_started_perf,
                )

        comparisons = build_comparisons(output, cases)
        atomic_object(output / "COMPARISON.json", comparisons)
        run_status.update(
            status="complete",
            current_case=None,
            finished_unix=time.time(),
            startup_inclusive_wall_seconds=time.perf_counter() - started_perf,
            comparisons_path=str(output / "COMPARISON.json"),
            updated_unix=time.time(),
        )
        atomic_object(output / "STATUS.json", run_status)
        return 0
    except BaseException as exc:
        run_status.update(
            status="failed",
            error_type=type(exc).__name__,
            error=str(exc),
            finished_unix=time.time(),
            startup_inclusive_wall_seconds=time.perf_counter() - started_perf,
            updated_unix=time.time(),
        )
        atomic_object(output / "STATUS.json", run_status)
        return 1


def build_comparisons(output: Path, cases: list[dict[str, Any]]) -> dict[str, Any]:
    results = {case_name(case): read_json(output / case_name(case) / "result.json") for case in cases}
    comparisons: list[dict[str, Any]] = []
    for concurrency in (1, 15):
        ar_result = results[f"ar_c{concurrency}"]
        uno_result = results[f"uno_c{concurrency}"]
        ar_records = ar_result.get("records", [])
        uno_records = uno_result.get("records", [])
        rows: list[dict[str, Any]] = []
        for ar_record, uno_record in zip(ar_records, uno_records, strict=True):
            rows.append(
                {
                    "index": ar_record["index"],
                    "prompt_id": ar_record["prompt_id"],
                    "ar_exact_expected": ar_record["exact_expected_copy"],
                    "uno_exact_expected": uno_record["exact_expected_copy"],
                    "ar_vs_uno_exact": ar_record["token_ids"] == uno_record["token_ids"],
                    "ar_terminal_reason": ar_record["terminal_reason"],
                    "uno_terminal_reason": uno_record["terminal_reason"],
                    "ar_returned_token_count": ar_record["returned_token_count"],
                    "uno_returned_token_count": uno_record["returned_token_count"],
                }
            )
        comparisons.append(
            {
                "concurrency": concurrency,
                "ar_case": f"ar_c{concurrency}",
                "uno_case": f"uno_c{concurrency}",
                "ar_exact_expected_count": sum(row["ar_exact_expected"] for row in rows),
                "uno_exact_expected_count": sum(row["uno_exact_expected"] for row in rows),
                "ar_vs_uno_exact_count": sum(row["ar_vs_uno_exact"] for row in rows),
                "ar_timing": ar_result.get("timing"),
                "uno_timing": uno_result.get("timing"),
                "ar_aggregate_stats": ar_result.get("aggregate_stats"),
                "uno_aggregate_stats": uno_result.get("aggregate_stats"),
                "rows": rows,
            }
        )
    return {
        "schema": "nvarc-uno-grid-benchmark-comparison-v1",
        "status": "complete",
        "scope": "Synthetic grid-copy throughput only; no ARC score",
        "quality_claim": "none",
        "comparisons": comparisons,
        "disclosure": "AR precedes Uno within each concurrency; cold-load/order effects remain in recorded timings.",
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.child:
        required = (args.case, args.decoder, args.concurrency, args.block_size, args.stage)
        if any(value is None for value in required):
            raise SystemExit("--child requires --case, --decoder, --concurrency, --block-size, and --stage")
        return run_child(args)
    if args.validate_only:
        run_plan, frozen, output, runtime_python, source_root = prepare_preflight(args)
        print(json.dumps({
            "status": "validated_not_launched",
            "output": str(output),
            "runtime_python": str(runtime_python),
            "source": str(source_root),
            "plan_sha256": run_plan["input_binding"]["plan_sha256"],
            "prompts_sha256": run_plan["input_binding"]["prompts_sha256"],
            "cases": run_plan["matrix"],
            "adapter_smoke_admission": run_plan["adapter_smoke_admission"],
            "quality_claim": "none; synthetic grid-copy throughput only; no ARC score",
        }, indent=2))
        return 0
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
