#!/usr/bin/env python3
"""Run a small TEMPO-ARC smoke experiment with Qwen3.5-0.8B."""

from __future__ import annotations

import argparse
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime
import gc
import gzip
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.arc_multimodal import legacy_nvarc_row_to_image_task  # noqa: E402
from src.modules.tempo_arc import (  # noqa: E402
    DEFAULT_QWEN35_SMALL_MODEL,
    HybridCritic,
    arc_reward,
    build_arc_prompt,
    build_leave_one_out_dataset,
    rank_final_candidates,
    tempo_arc_solve_task,
)
from src.modules.tempo_arc_lora import weighted_sft_lora_update  # noqa: E402
from src.modules.tempo_arc_parse import parse_grid_from_text  # noqa: E402


DATASETS = {
    "arc1": (
        PROJECT_ROOT / "data" / "arc-agi-1_training_challenges.json",
        PROJECT_ROOT / "data" / "arc-agi-1_training_solutions.json",
    ),
    "arc2": (
        PROJECT_ROOT / "data" / "arc-agi-2_training_challenges.json",
        PROJECT_ROOT / "data" / "arc-agi-2_training_solutions.json",
    ),
}
DEFAULT_CHALLENGES, DEFAULT_SOLUTIONS = DATASETS["arc1"]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "benchmark_results" / "tempo_arc_qwen35_smoke"
DEFAULT_NVARC_ARC2_WARMUP = PROJECT_ROOT / "data" / "pretraining" / "nvarc_augmented_codet5" / "arc2_training.jsonl.gz"


@dataclass
class TaskResult:
    task_id: str
    base_id: str
    test_idx: int
    exact_top1: bool
    exact_top2: bool
    seconds: float
    target_grid: list[list[int]]
    attempts: list[list[list[int]]]
    checkpoint_dir: str
    error: str | None
    timed_out: bool


class HfArcActor:
    def __init__(self, model: Any, tokenizer: Any, args: argparse.Namespace):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args
        self.device = args.device if args.device != "auto" else "cuda"

    def generate_texts(self, prompt: str, n: int, mode: Any) -> list[str]:
        import torch

        prompt_text = self._format_prompt(prompt)
        encoded = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=not self.args.use_chat_template)
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        prompt_tokens = int(encoded["input_ids"].shape[-1])
        gen_kwargs = self._generation_kwargs(n, mode)
        with torch.inference_mode():
            generated = self.model.generate(**encoded, **gen_kwargs)
        return [
            self.tokenizer.decode(row[prompt_tokens:], skip_special_tokens=False)
            for row in generated[: max(1, int(n))]
        ]

    def weighted_sft_lora_update(
        self,
        examples: list[dict[str, Any]],
        *,
        stage: str = "sft",
        sft_steps: int | None = None,
        wandb_run: Any | None = None,
    ) -> dict[str, Any]:
        prepared_examples: list[dict[str, Any]] = []
        for example in examples:
            item = dict(example)
            apply_actor_format = bool(item.pop("apply_actor_format", True))
            already_formatted = bool(item.pop("formatted_prompt", False))
            if apply_actor_format and not already_formatted:
                item["prompt"] = self._format_prompt(str(item["prompt"]))
            prepared_examples.append(item)

        def loss_callback(payload: dict[str, Any]) -> None:
            _wandb_log(
                wandb_run,
                {
                    f"sft/{stage}/loss": payload["loss"],
                    f"sft/{stage}/step": payload["step"],
                    f"sft/{stage}/examples": payload["examples"],
                    f"sft/{stage}/tokenized_examples": payload["tokenized_examples"],
                },
            )

        backend = {
            "model": self.model,
            "tokenizer": self.tokenizer,
            "device": self.device,
            "max_length": self.args.max_length,
            "learning_rate": self.args.learning_rate,
            "sft_steps": int(sft_steps if sft_steps is not None else self.args.sft_steps),
            "batch_size": self.args.sft_batch_size,
            "lora_r": self.args.lora_r,
            "lora_alpha": self.args.lora_alpha,
            "stage": stage,
            "loss_callback": loss_callback if wandb_run is not None else None,
        }
        weighted_sft_lora_update(backend, prepared_examples)
        self.model = backend["model"]
        self._prepare_for_inference()
        stats = dict(backend.get("last_lora_stats") or {})
        if "last_lora_error" in backend:
            print(f"LoRA update skipped/failed: {backend['last_lora_error']}", flush=True)
            stats["error"] = backend["last_lora_error"]
        return stats

    def _prepare_for_inference(self) -> None:
        with suppress(Exception):
            self.model.gradient_checkpointing_disable()
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = True
        with suppress(Exception):
            self.model.eval()

    def _format_prompt(self, prompt: str) -> str:
        if self.args.answer_contract == "grid_tags":
            prompt = (
                f"{prompt.rstrip()}\n\n"
                "Use exactly this answer format and nothing else:\n"
                "<grid>\n"
                "012\n"
                "345\n"
                "</grid>\n"
            )
        if not self.args.use_chat_template or not hasattr(self.tokenizer, "apply_chat_template"):
            return prompt
        messages = [
            {
                "role": "system",
                "content": (
                    "You solve ARC grid transformations. Output only digits arranged as the final grid. "
                    "If tags are requested, put only the grid rows inside the tags."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _generation_kwargs(self, n: int, mode: Any) -> dict[str, Any]:
        kwargs = {
            "max_new_tokens": self.args.max_new_tokens,
            "num_return_sequences": max(1, int(n)),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        mode_name = str(mode.get("name") if isinstance(mode, dict) else mode).lower()
        if mode_name == "greedy":
            kwargs["do_sample"] = False
        else:
            kwargs.update(
                {
                    "do_sample": True,
                    "temperature": float(mode.get("temperature", 0.7) if isinstance(mode, dict) else 0.7),
                    "top_p": float(mode.get("top_p", 0.9) if isinstance(mode, dict) else 0.9),
                }
            )
        if kwargs["num_return_sequences"] > 1 and not kwargs.get("do_sample"):
            kwargs["do_sample"] = True
            kwargs["temperature"] = 0.4
            kwargs["top_p"] = 0.9
        return kwargs


def _grid_cells(grid: Any) -> int:
    if not isinstance(grid, list) or not grid or not isinstance(grid[0], list):
        return 0
    return len(grid) * len(grid[0])


def _max_task_cells(task: dict[str, Any], target: list[list[int]]) -> int:
    values = [_grid_cells(target)]
    for ex in task.get("train", []) or []:
        values.append(_grid_cells(ex.get("input")))
        values.append(_grid_cells(ex.get("output")))
    for ex in task.get("test", []) or []:
        values.append(_grid_cells(ex.get("input")))
    return max(values or [0])


def _dataset_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.challenges or args.solutions:
        if not (args.challenges and args.solutions):
            raise ValueError("--challenges and --solutions must be supplied together")
        return Path(args.challenges), Path(args.solutions)
    return DATASETS[args.dataset]


def _load_eval_tasks(args: argparse.Namespace) -> list[tuple[str, int, dict[str, Any], list[list[int]]]]:
    challenges_path, solutions_path = _dataset_paths(args)
    challenges = json.loads(challenges_path.read_text())
    solutions = json.loads(solutions_path.read_text())
    wanted = set(args.task_id or [])
    rows = []
    for base_id in sorted(challenges):
        if wanted and base_id not in wanted:
            continue
        task = challenges[base_id]
        targets = solutions.get(base_id)
        if not isinstance(targets, list):
            continue
        train = task.get("train", []) or []
        tests = task.get("test", []) or []
        if len(train) < args.min_train_pairs:
            continue
        for test_idx, target in enumerate(targets):
            if test_idx >= len(tests):
                continue
            one_task = {"id": f"{base_id}_{test_idx}", "train": train, "test": [tests[test_idx]]}
            if _max_task_cells(one_task, target) > args.max_grid_cells:
                continue
            rows.append((base_id, test_idx, one_task, target))
            if args.tasks and len(rows) >= args.tasks:
                return rows
    return rows


def _grid_answer(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(int(cell)) for cell in row) for row in grid)


def _format_answer(grid: list[list[int]], args: argparse.Namespace) -> str:
    body = _grid_answer(grid)
    if args.answer_contract == "grid_tags":
        body = f"<grid>\n{body}\n</grid>"
    return f"{body}<|im_end|>"


def _sft_steps_for_stage(args: argparse.Namespace, stage: str) -> int:
    if stage == "nvarc":
        value = args.nvarc_sft_steps
    elif stage == "loo":
        value = args.loo_sft_steps
    else:
        value = None
    return int(value if value is not None else args.sft_steps)


def _compact_sft_stats(stats: dict[str, Any]) -> dict[str, Any]:
    losses = [float(value) for value in stats.get("losses", [])]
    compact = {key: value for key, value in stats.items() if key != "losses"}
    compact["loss_count"] = len(losses)
    if losses:
        compact["first_loss"] = losses[0]
        compact["last_loss"] = losses[-1]
        compact["mean_loss"] = sum(losses) / len(losses)
    return compact


def _save_stage_adapter(actor: HfArcActor, run_dir: Path, stage: str, args: argparse.Namespace) -> dict[str, Any]:
    if args.no_save_adapters:
        return {"adapter_saved": False, "adapter_skip_reason": "disabled"}
    if not hasattr(actor.model, "peft_config"):
        return {"adapter_saved": False, "adapter_skip_reason": "model_has_no_peft_config"}
    adapter_dir = run_dir / "adapters" / stage
    try:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        actor.model.save_pretrained(adapter_dir)
        with suppress(Exception):
            actor.tokenizer.save_pretrained(adapter_dir)
        return {"adapter_saved": True, "adapter_dir": str(adapter_dir)}
    except Exception as exc:  # pragma: no cover - filesystem/model-stack dependent
        return {"adapter_saved": False, "adapter_error": f"{type(exc).__name__}: {exc}"}


def _release_cuda_cache() -> None:
    gc.collect()
    with suppress(Exception):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_sft_stage(
    actor: HfArcActor,
    examples: list[dict[str, Any]],
    args: argparse.Namespace,
    run_dir: Path,
    wandb_run: Any | None,
    *,
    stage: str,
) -> dict[str, Any]:
    steps = _sft_steps_for_stage(args, stage)
    stats: dict[str, Any] = {
        "stage": stage,
        "examples": len(examples),
        "requested_steps": steps,
    }
    if not examples:
        return stats
    print(f"Running {stage} SFT warmup on {len(examples)} examples for {steps} steps...", flush=True)
    _release_cuda_cache()
    update_stats = actor.weighted_sft_lora_update(
        examples,
        stage=stage,
        sft_steps=steps,
        wandb_run=wandb_run,
    )
    sft_stats_path = run_dir / f"{stage}_sft_stats.json"
    sft_stats_path.write_text(json.dumps(update_stats, indent=2))
    stats["sft_stats"] = _compact_sft_stats(update_stats)
    stats["sft_stats_path"] = str(sft_stats_path)
    stats.update(_save_stage_adapter(actor, run_dir, stage, args))
    _release_cuda_cache()
    _wandb_log(
        wandb_run,
        {
            f"sft/{stage}/examples_final": len(examples),
            f"sft/{stage}/steps_final": steps,
            f"sft/{stage}/first_loss": stats["sft_stats"].get("first_loss"),
            f"sft/{stage}/last_loss": stats["sft_stats"].get("last_loss"),
            f"sft/{stage}/mean_loss": stats["sft_stats"].get("mean_loss"),
        },
    )
    return stats


def _multi_task_warmup(
    actor: HfArcActor,
    tasks: list[tuple[str, int, dict[str, Any], list[list[int]]]],
    args: argparse.Namespace,
    run_dir: Path,
    wandb_run: Any | None,
) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "enabled": args.multi_task_warmup_items > 0,
        "requested_items": args.multi_task_warmup_items,
        "examples": 0,
        "source": "multi_task_loo_gold",
    }
    if args.multi_task_warmup_items <= 0:
        return stats
    examples = []
    for _base_id, _test_idx, task, _target in tasks[: args.multi_task_warmup_items]:
        for row in build_leave_one_out_dataset(task):
            examples.append(
                {
                    "prompt": row["prompt"],
                    "answer": _format_answer(row["target_grid"], args),
                    "target_grid": row["target_grid"],
                    "weight": 1.0,
                    "source": "multi_task_loo_gold",
                }
            )
    stats["examples"] = len(examples)
    if not examples:
        return stats
    stats["update"] = _run_sft_stage(actor, examples, args, run_dir, wandb_run, stage="loo")
    return stats


def _open_jsonl_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open("rt")


def _sample_jsonl_rows(path: Path, sample_count: int, seed: int, sample_mode: str) -> tuple[list[dict[str, Any]], int]:
    rng = random.Random(seed)
    total = 0
    rows: list[dict[str, Any]] = []
    with _open_jsonl_text(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if sample_count <= 0:
                rows.append(row)
                continue
            if sample_mode == "head":
                if len(rows) < sample_count:
                    rows.append(row)
                else:
                    break
                continue
            if len(rows) < sample_count:
                rows.append(row)
                continue
            replace_idx = rng.randrange(total)
            if replace_idx < sample_count:
                rows[replace_idx] = row
    return rows, total


def _nvarc_row_to_arc_task(row: dict[str, Any], row_idx: int) -> tuple[dict[str, Any], list[list[int]]] | None:
    prompt = str(row.get("prompt") or "")
    answer = str(row.get("correct_answer") or row.get("answer") or "")
    parsed = legacy_nvarc_row_to_image_task(prompt, answer)
    if parsed is None or parsed.target_output is None:
        return None
    train = [
        {"input": input_grid, "output": output_grid}
        for input_grid, output_grid in zip(parsed.train_inputs, parsed.train_outputs, strict=False)
    ]
    if not train or not parsed.test_inputs:
        return None
    task_id = str(row.get("puzzle_name") or f"nvarc_{row_idx}")
    task = {"id": task_id, "train": train, "test": [{"input": parsed.test_inputs[0]}]}
    return task, parsed.target_output


def _nvarc_row_to_sft_example(
    row: dict[str, Any],
    row_idx: int,
    args: argparse.Namespace,
    source_path: Path,
) -> dict[str, Any] | None:
    if args.nvarc_warmup_format == "raw":
        prompt = str(row.get("prompt") or "")
        answer = str(row.get("correct_answer") or row.get("answer") or "")
        if not prompt or not answer:
            return None
        return {
            "prompt": prompt,
            "answer": f"{answer.strip()}<|im_end|>",
            "weight": args.nvarc_warmup_weight,
            "source": "nvarc_raw",
            "source_path": str(source_path),
            "apply_actor_format": False,
        }

    parsed = _nvarc_row_to_arc_task(row, row_idx)
    if parsed is None:
        return None
    task, target_grid = parsed
    max_cells = int(args.nvarc_warmup_max_grid_cells or 0)
    if max_cells > 0 and _max_task_cells(task, target_grid) > max_cells:
        return None
    return {
        "prompt": build_arc_prompt(task),
        "answer": _format_answer(target_grid, args),
        "target_grid": target_grid,
        "weight": args.nvarc_warmup_weight,
        "source": "nvarc_arc_prompt",
        "source_path": str(source_path),
    }


def _nvarc_warmup(
    actor: HfArcActor,
    args: argparse.Namespace,
    run_dir: Path,
    wandb_run: Any | None,
) -> dict[str, Any]:
    paths = [Path(item) for item in args.nvarc_warmup]
    stats: dict[str, Any] = {
        "enabled": bool(paths),
        "paths": [str(path) for path in paths],
        "requested_rows_per_path": args.nvarc_warmup_rows,
        "sample_mode": args.nvarc_warmup_sample_mode,
        "format": args.nvarc_warmup_format,
        "loaded_rows": 0,
        "total_rows_seen": 0,
        "converted_examples": 0,
        "weight": args.nvarc_warmup_weight,
    }
    if not paths:
        return stats

    examples: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"NVARC warmup path not found: {path}")
        rows, total = _sample_jsonl_rows(
            path,
            args.nvarc_warmup_rows,
            args.nvarc_warmup_seed,
            args.nvarc_warmup_sample_mode,
        )
        stats["loaded_rows"] += len(rows)
        stats["total_rows_seen"] += total
        for row_idx, row in enumerate(rows):
            example = _nvarc_row_to_sft_example(row, row_idx, args, path)
            if example is not None:
                examples.append(example)

    stats["converted_examples"] = len(examples)
    manifest_path = run_dir / "nvarc_warmup_manifest.json"
    manifest_path.write_text(json.dumps({**stats, "preview": examples[:5]}, indent=2))
    stats["manifest"] = str(manifest_path)
    if not examples:
        print("NVARC warmup requested, but no examples converted.", flush=True)
        return stats

    print(
        f"Prepared {len(examples)} NVARC warmup examples "
        f"from {len(paths)} file(s) using {args.nvarc_warmup_format} format.",
        flush=True,
    )
    stats["update"] = _run_sft_stage(actor, examples, args, run_dir, wandb_run, stage="nvarc")
    return stats


def _dtype_from_arg(value: str):
    import torch

    value = str(value).lower()
    if value == "auto":
        return "auto"
    if value in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if value in {"fp16", "float16"}:
        return torch.float16
    if value in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {value}")


def _load_actor(args: argparse.Namespace) -> HfArcActor:
    if args.disable_implicit_hf_token:
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_auth = {"token": False} if args.disable_implicit_hf_token else {}
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        **hf_auth,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    model_kwargs = {
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": args.local_files_only,
        "torch_dtype": _dtype_from_arg(args.dtype),
        **hf_auth,
    }
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["device_map"] = args.device_map

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)
    except ValueError as exc:
        if "model type `qwen3_5`" in str(exc) or "qwen3_5" in str(exc):
            raise RuntimeError(
                "This Transformers install does not recognize Qwen3.5. Install a source build, for example: "
                "python -m pip install --upgrade 'transformers @ git+https://github.com/huggingface/transformers.git@main'"
            ) from exc
        raise

    if not args.load_in_4bit and args.device != "auto":
        model.to(args.device)
    with suppress(Exception):
        model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = True

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return HfArcActor(model=model, tokenizer=tokenizer, args=args)


def _configure_tempo_env(args: argparse.Namespace, run_dir: Path) -> None:
    os.environ["TEMPO_ARC_CHECKPOINT_DIR"] = str(run_dir / "checkpoints")
    os.environ["TEMPO_ARC_LOO_ROLLOUTS"] = str(args.loo_rollouts)
    os.environ["TEMPO_ARC_TEST_ROLLOUTS"] = str(args.test_rollouts)
    os.environ["TEMPO_ARC_CANDIDATE_BATCH_SIZE"] = str(args.candidate_batch_size)
    os.environ["TEMPO_ARC_ITERATIONS"] = str(args.iterations)
    os.environ["TEMPO_ARC_PSEUDO_LABEL_THRESHOLD"] = str(args.pseudo_label_threshold)
    os.environ["TEMPO_ARC_SMALL_MODEL"] = args.model_id
    if args.no_lora_update:
        os.environ["TEMPO_ARC_MIN_SECONDS_FOR_UPDATE"] = "999999"
    else:
        os.environ["TEMPO_ARC_MIN_SECONDS_FOR_UPDATE"] = str(args.min_seconds_for_update)


def _wandb_config(args: argparse.Namespace, run_id: str, run_dir: Path) -> dict[str, Any]:
    config = {key: value for key, value in vars(args).items() if not key.startswith("_")}
    config["run_id"] = run_id
    config["run_dir"] = str(run_dir)
    return config


def _init_wandb(args: argparse.Namespace, run_id: str, run_dir: Path) -> Any | None:
    if not args.wandb:
        return None
    try:
        import wandb
    except ImportError as exc:
        message = "W&B logging requested, but wandb is not installed."
        if args.wandb_required:
            raise RuntimeError(message) from exc
        print(f"{message} Continuing without W&B.", flush=True)
        return None

    kwargs = {
        "project": args.wandb_project,
        "name": args.wandb_run_name or f"tempo-arc-{args.dataset}-{run_id}",
        "config": _wandb_config(args, run_id, run_dir),
        "dir": str(run_dir),
        "mode": args.wandb_mode,
    }
    if args.wandb_entity:
        kwargs["entity"] = args.wandb_entity
    try:
        return wandb.init(**kwargs)
    except Exception as exc:
        message = f"W&B init failed: {type(exc).__name__}: {exc}"
        if args.wandb_required:
            raise RuntimeError(message) from exc
        print(f"{message}. Continuing without W&B.", flush=True)
        return None


def _wandb_log(run: Any | None, payload: dict[str, Any], step: int | None = None) -> None:
    if run is None:
        return
    with suppress(Exception):
        run.log(payload, step=step)


def _wandb_finish(run: Any | None) -> None:
    if run is None:
        return
    with suppress(Exception):
        run.finish()


def _run_one(actor: HfArcActor, row: tuple[str, int, dict[str, Any], list[list[int]]], args) -> TaskResult:
    base_id, test_idx, task, target = row
    started = time.perf_counter()
    if args.method == "baseline":
        result = _baseline_solve_task(task, actor, args)
    else:
        result = tempo_arc_solve_task(task, actor, None, time_budget=args.per_task_seconds)
    seconds = time.perf_counter() - started
    attempts = result.get("attempts") or []
    exact_top1 = bool(attempts and attempts[0] == target)
    exact_top2 = bool(any(attempt == target for attempt in attempts[:2]))
    return TaskResult(
        task_id=task["id"],
        base_id=base_id,
        test_idx=test_idx,
        exact_top1=exact_top1,
        exact_top2=exact_top2,
        seconds=seconds,
        target_grid=target,
        attempts=attempts[:2],
        checkpoint_dir=str(result.get("checkpoint_dir") or ""),
        error=result.get("error"),
        timed_out=bool(result.get("timed_out")),
    )


def _baseline_solve_task(task: dict[str, Any], actor: HfArcActor, args: argparse.Namespace) -> dict[str, Any]:
    prompt = build_arc_prompt(task)
    modes: list[Any] = [{"name": "greedy", "do_sample": False}]
    if args.test_rollouts > 1:
        modes.append({"name": "sample", "do_sample": True, "temperature": 0.7, "top_p": 0.9})
    candidates = []
    for mode in modes:
        sample_count = 1 if mode["name"] == "greedy" else max(1, args.test_rollouts - 1)
        for sample_idx, text in enumerate(actor.generate_texts(prompt, sample_count, mode)):
            candidates.append(
                {
                    "prompt_idx": 0,
                    "prompt": prompt,
                    "mode": mode["name"],
                    "sample_idx": sample_idx,
                    "text": text,
                    "grid": parse_grid_from_text(text),
                }
            )
    ranked = rank_final_candidates(candidates, HybridCritic(), task.get("train", []) or [])
    attempts = [row["grid"] for row in ranked[:2]]
    while len(attempts) < 2:
        attempts.append(attempts[0] if attempts else (task.get("test", [{}])[0].get("input") or [[0]]))
    return {
        "attempts": attempts[:2],
        "best_grid": attempts[0],
        "ranked": ranked,
        "checkpoint_dir": "",
        "error": None,
        "timed_out": False,
    }


def _shape_matches(pred_grid: Any, target_grid: list[list[int]]) -> bool:
    return (
        isinstance(pred_grid, list)
        and isinstance(target_grid, list)
        and len(pred_grid) == len(target_grid)
        and all(isinstance(row, list) for row in pred_grid)
        and all(len(row) == len(target_row) for row, target_row in zip(pred_grid, target_grid, strict=False))
    )


def _row_pixel_accuracy(pred_row: Any, target_row: list[int]) -> float:
    if not target_row or not isinstance(pred_row, list):
        return 0.0
    overlap = min(len(pred_row), len(target_row))
    matches = sum(1 for idx in range(overlap) if pred_row[idx] == target_row[idx])
    return matches / len(target_row)


def _rowwise_pixel_accuracy(pred_grid: Any, target_grid: list[list[int]]) -> float:
    if not isinstance(target_grid, list) or not target_grid:
        return 0.0
    rows = []
    for idx, target_row in enumerate(target_grid):
        pred_row = pred_grid[idx] if isinstance(pred_grid, list) and idx < len(pred_grid) else []
        rows.append(_row_pixel_accuracy(pred_row, target_row))
    return sum(rows) / len(rows)


def _task_reward_metrics(row: TaskResult) -> dict[str, Any]:
    attempts = row.attempts or []
    rewards = [arc_reward(attempt, row.target_grid) for attempt in attempts]
    pixel_accs = [_rowwise_pixel_accuracy(attempt, row.target_grid) for attempt in attempts]
    top1_reward = rewards[0] if rewards else 0.0
    topk_best_reward = max(rewards) if rewards else 0.0
    top1_pixel_acc = pixel_accs[0] if pixel_accs else 0.0
    topk_best_pixel_acc = max(pixel_accs) if pixel_accs else 0.0
    top1_shape_ok = bool(attempts and _shape_matches(attempts[0], row.target_grid))
    topk_shape_ok = any(_shape_matches(attempt, row.target_grid) for attempt in attempts)
    return {
        "task_id": row.task_id,
        "base_id": row.base_id,
        "test_idx": row.test_idx,
        "exact_top1": row.exact_top1,
        "exact_top2": row.exact_top2,
        "parse_ok": bool(attempts and attempts[0]),
        "top1_shape_ok": top1_shape_ok,
        "topk_shape_ok": topk_shape_ok,
        "top1_reward": top1_reward,
        "topk_best_reward": topk_best_reward,
        "top1_pixel_acc": top1_pixel_acc,
        "topk_best_pixel_acc": topk_best_pixel_acc,
        "seconds": row.seconds,
        "timed_out": row.timed_out,
    }


def _aggregate_task_metrics(per_task: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(per_task)
    if total <= 0:
        return {
            "parse_ok": 0,
            "top1_shape_ok": 0,
            "topk_shape_ok": 0,
            "mean_top1_reward": 0.0,
            "mean_topk_best_reward": 0.0,
            "mean_top1_pixel_acc": 0.0,
            "mean_topk_best_pixel_acc": 0.0,
        }
    return {
        "parse_ok": sum(int(row["parse_ok"]) for row in per_task),
        "top1_shape_ok": sum(int(row["top1_shape_ok"]) for row in per_task),
        "topk_shape_ok": sum(int(row["topk_shape_ok"]) for row in per_task),
        "mean_top1_reward": sum(float(row["top1_reward"]) for row in per_task) / total,
        "mean_topk_best_reward": sum(float(row["topk_best_reward"]) for row in per_task) / total,
        "mean_top1_pixel_acc": sum(float(row["top1_pixel_acc"]) for row in per_task) / total,
        "mean_topk_best_pixel_acc": sum(float(row["topk_best_pixel_acc"]) for row in per_task) / total,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_QWEN35_SMALL_MODEL)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="arc1")
    parser.add_argument("--challenges", default=None)
    parser.add_argument("--solutions", default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--method", choices=["baseline", "tempo"], default="tempo")
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--tasks", type=int, default=3)
    parser.add_argument("--min-train-pairs", type=int, default=3)
    parser.add_argument("--max-grid-cells", type=int, default=100)
    parser.add_argument("--per-task-seconds", type=float, default=240)
    parser.add_argument("--loo-rollouts", type=int, default=2)
    parser.add_argument("--test-rollouts", type=int, default=4)
    parser.add_argument("--candidate-batch-size", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--use-chat-template", action="store_true")
    parser.add_argument("--answer-contract", choices=["rows", "grid_tags"], default="grid_tags")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--disable-implicit-hf-token", action="store_true", default=True)
    parser.add_argument("--no-lora-update", action="store_true")
    parser.add_argument("--min-seconds-for-update", type=float, default=60)
    parser.add_argument("--pseudo-label-threshold", type=float, default=0.70)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--sft-steps", type=int, default=4)
    parser.add_argument("--nvarc-sft-steps", type=int, default=None)
    parser.add_argument("--loo-sft-steps", type=int, default=None)
    parser.add_argument("--sft-batch-size", type=int, default=1)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--no-save-adapters", action="store_true")
    parser.add_argument("--multi-task-warmup-items", type=int, default=0)
    parser.add_argument("--nvarc-warmup", action="append", default=[])
    parser.add_argument("--nvarc-warmup-rows", type=int, default=0)
    parser.add_argument("--nvarc-warmup-seed", type=int, default=2026)
    parser.add_argument("--nvarc-warmup-sample-mode", choices=["head", "reservoir"], default="reservoir")
    parser.add_argument("--nvarc-warmup-format", choices=["arc_prompt", "raw"], default="arc_prompt")
    parser.add_argument("--nvarc-warmup-weight", type=float, default=1.0)
    parser.add_argument("--nvarc-warmup-max-grid-cells", type=int, default=0)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default=os.getenv("WANDB_PROJECT", "arc2026-tempo"))
    parser.add_argument("--wandb-entity", default=os.getenv("WANDB_ENTITY"))
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-mode", default=os.getenv("WANDB_MODE", "online"))
    parser.add_argument("--wandb-required", action="store_true")
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _configure_tempo_env(args, run_dir)
    tasks = _load_eval_tasks(args)
    if not tasks:
        raise RuntimeError("No labeled ARC tasks matched the requested filters.")

    wandb_run = _init_wandb(args, run_id, run_dir)
    actor = _load_actor(args)
    warmup_stats = {
        "nvarc": _nvarc_warmup(actor, args, run_dir, wandb_run),
        "multi_task_loo": _multi_task_warmup(actor, tasks, args, run_dir, wandb_run),
    }
    args._warmup_stats = warmup_stats
    _wandb_log(
        wandb_run,
        {
            "warmup/nvarc_examples": warmup_stats["nvarc"]["converted_examples"],
            "warmup/multi_task_loo_examples": warmup_stats["multi_task_loo"]["examples"],
            "warmup/tasks": len(tasks),
        },
    )
    results = []
    for idx, row in enumerate(tasks, start=1):
        print(f"[{idx}/{len(tasks)}] solving {row[0]}_{row[1]}", flush=True)
        task_result = _run_one(actor, row, args)
        results.append(task_result)
        task_metrics = _task_reward_metrics(task_result)
        print(
            f"  top1={int(task_result.exact_top1)} top2={int(task_result.exact_top2)} "
            f"reward={task_metrics['topk_best_reward']:.3f} "
            f"pixel={task_metrics['topk_best_pixel_acc']:.3f} "
            f"shape={int(task_metrics['top1_shape_ok'])} "
            f"seconds={task_result.seconds:.1f} timed_out={task_result.timed_out}",
            flush=True,
        )
        summary = _build_summary(args, results, run_id)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        _wandb_log(
            wandb_run,
            {
                "task/exact_top1": int(task_result.exact_top1),
                "task/exact_top2": int(task_result.exact_top2),
                "task/top1_reward": task_metrics["top1_reward"],
                "task/topk_best_reward": task_metrics["topk_best_reward"],
                "task/top1_pixel_acc": task_metrics["top1_pixel_acc"],
                "task/topk_best_pixel_acc": task_metrics["topk_best_pixel_acc"],
                "task/top1_shape_ok": int(task_metrics["top1_shape_ok"]),
                "task/topk_shape_ok": int(task_metrics["topk_shape_ok"]),
                "task/seconds": task_result.seconds,
                "task/timed_out": int(task_result.timed_out),
                "cumulative/top1": summary["top1"],
                "cumulative/top2": summary["top2"],
                "cumulative/tasks": summary["tasks"],
                "cumulative/top1_rate": summary["top1"] / max(1, summary["tasks"]),
                "cumulative/top2_rate": summary["top2"] / max(1, summary["tasks"]),
                "cumulative/mean_topk_best_reward": summary["metrics"]["mean_topk_best_reward"],
                "cumulative/mean_topk_best_pixel_acc": summary["metrics"]["mean_topk_best_pixel_acc"],
            },
        )

    summary = _build_summary(args, results, run_id)
    out_path = run_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    _wandb_log(
        wandb_run,
        {
            "final/top1": summary["top1"],
            "final/top2": summary["top2"],
            "final/tasks": summary["tasks"],
            "final/top1_rate": summary["top1"] / max(1, summary["tasks"]),
            "final/top2_rate": summary["top2"] / max(1, summary["tasks"]),
            "final/mean_topk_best_reward": summary["metrics"]["mean_topk_best_reward"],
            "final/mean_topk_best_pixel_acc": summary["metrics"]["mean_topk_best_pixel_acc"],
            "final/top1_shape_ok": summary["metrics"]["top1_shape_ok"],
        },
    )
    _wandb_finish(wandb_run)
    print(f"Wrote {out_path}")
    print(f"Top-1 {summary['top1']}/{summary['tasks']} | Top-2 {summary['top2']}/{summary['tasks']}")
    return 0


def _build_summary(args: argparse.Namespace, results: list[TaskResult], run_id: str) -> dict[str, Any]:
    challenges_path, solutions_path = _dataset_paths(args)
    per_task_metrics = [_task_reward_metrics(row) for row in results]
    return {
        "run_id": run_id,
        "model_id": args.model_id,
        "dataset": args.dataset,
        "challenges": str(challenges_path),
        "solutions": str(solutions_path),
        "method": args.method,
        "tasks": len(results),
        "top1": sum(int(row.exact_top1) for row in results),
        "top2": sum(int(row.exact_top2) for row in results),
        "metrics": _aggregate_task_metrics(per_task_metrics),
        "per_task_metrics": per_task_metrics,
        "warmup": getattr(args, "_warmup_stats", {}),
        "settings": {key: value for key, value in vars(args).items() if not key.startswith("_")},
        "results": [asdict(row) for row in results],
    }


if __name__ == "__main__":
    raise SystemExit(main())
