#!/usr/bin/env python3
"""Evaluate long pretraining checkpoints with zero-shot and TTT/AIRV metrics."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "spiece.model",
)


def _parse_steps(raw: str) -> list[int]:
    steps: list[int] = []
    for part in str(raw or "").split(","):
        text = part.strip()
        if not text:
            continue
        steps.append(int(text))
    return steps


def _parse_checkpoint_specs(raw: str) -> dict[int, str]:
    specs: dict[int, str] = {}
    for part in str(raw or "").split(","):
        text = part.strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(f"Invalid checkpoint spec {text!r}; expected STEP=PATH")
        step_text, path_text = text.split("=", 1)
        step = int(step_text.strip())
        path = path_text.strip()
        if not path:
            raise ValueError(f"Invalid checkpoint spec {text!r}; empty path")
        specs[step] = path
    return specs


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_task_ids(args: argparse.Namespace) -> list[str]:
    if args.task_ids:
        return [part.strip() for part in args.task_ids.split(",") if part.strip()]
    if args.task_ids_file:
        path = Path(args.task_ids_file)
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    data = _read_json(Path(args.data_path))
    return list(data)[: int(args.num_tasks)]


def _selected_task_ids(args: argparse.Namespace) -> str:
    ids = _read_task_ids(args)
    if args.num_tasks and int(args.num_tasks) > 0:
        ids = ids[: int(args.num_tasks)]
    if not ids:
        raise RuntimeError("No eval task IDs selected.")
    return ",".join(ids)


def _has_adapter(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "adapter_config.json").is_file()
        and ((path / "adapter_model.safetensors").is_file() or (path / "adapter_model.bin").is_file())
    )


def _has_tokenizer(path: Path) -> bool:
    return any((path / name).is_file() for name in TOKENIZER_FILES)


def _copy_tokenizer_files(target: Path, sources: list[Path]) -> None:
    if not target.is_dir() or _has_tokenizer(target):
        return
    for source in sources:
        if not source.is_dir():
            continue
        copied = 0
        for name in TOKENIZER_FILES:
            src = source / name
            if not src.is_file():
                continue
            shutil.copy2(src, target / name)
            copied += 1
        if copied:
            print(f"Copied {copied} tokenizer file(s) into {target}", flush=True)
            return


def _checkpoint_for_step(args: argparse.Namespace, step: int) -> Path | str | None:
    explicit = _parse_checkpoint_specs(args.checkpoint_specs)
    if step in explicit:
        candidate = Path(explicit[step])
        _copy_tokenizer_files(candidate, [Path(args.checkpoint_root), Path(args.base_model)])
        return explicit[step]
    if step == 0:
        return args.base_model
    root = Path(args.checkpoint_root)
    for name in (f"checkpoint-{step}", f"checkpoint-{step:06d}"):
        candidate = root / name
        if candidate.is_dir():
            _copy_tokenizer_files(candidate, [root, Path(args.base_model)])
            return candidate
    if args.allow_missing_checkpoints:
        return None
    raise FileNotFoundError(f"Checkpoint for step {step} not found under {root}")


def _extract_best_score(report_path: Path) -> dict[str, Any]:
    data = _read_json(report_path)
    rows = data.get("combinations") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"No combinations found in report {report_path}")
    successful = [row for row in rows if row.get("status") == "success" and isinstance(row.get("score"), dict)]
    if not successful:
        raise RuntimeError(f"No successful scored combinations found in report {report_path}")
    return max(
        successful,
        key=lambda row: (
            float(row["score"].get("top2_score") or 0.0),
            float(row["score"].get("top1_score") or 0.0),
            float(row["score"].get("pixel_acc_top2") or 0.0),
        ),
    )


def _latest_report(prefix: str, start_time: float) -> Path:
    candidates = [
        path
        for path in (PROJECT_ROOT / "test_reports").glob(f"{prefix}_*.json")
        if path.stat().st_mtime >= start_time - 1.0
    ]
    if not candidates:
        raise RuntimeError(f"No report JSON found for prefix {prefix}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _run_streamed(cmd: list[str], *, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("+ " + " ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _grid_env(
    args: argparse.Namespace,
    *,
    model_path: Path | str,
    task_ids: str,
    ttt_items: int,
    inf_per_item: int,
) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": f"{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}",
            "PYTHONUNBUFFERED": "1",
            "ARC_SKIP_GIT_CHANGES_ARCHIVE": env.get("ARC_SKIP_GIT_CHANGES_ARCHIVE", "1"),
            "ARC_DISABLE_UNSLOTH_IMPORT": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "DATA_PATH": str(args.data_path),
            "ARC_DATA_PATH": str(args.data_path),
            "SOLUTIONS_PATH": str(args.solutions_path),
            "TEST_MODE": "true",
            "DETECT_TEST_MODE_ID": "false",
            "TEST_MODE_TASK_IDS": task_ids,
            "TEST_MODE_NUM_TASKS": str(args.num_tasks),
            "TEST_MODE_SAMPLE_SEED": str(args.seed),
            "TEST_MODE_TTT_ITEMS": str(ttt_items),
            "TEST_MODE_INFERENCE_ITEMS": str(inf_per_item),
            "GLOBAL_TTT_ENABLED": "true",
            "ARC_PRETRAIN_ONLY": "0",
            "ARC_EXIT_AFTER_PRETRAINING": "0",
            "PRESERVE_FINETUNED_MODEL": "false",
            "MODEL_CONFIG_MODULES": args.model_config_module,
            "MODEL_PATHS": str(model_path),
            "T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH": str(model_path),
            "PRETRAINING_EXAMPLES": "0",
            "PRETRAINING_STEPS": "0",
            "T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES": "0",
            "T5GEMMA2_1B_NVARC_PRETRAIN_STEPS": "0",
            "T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS": "false",
            "T5GEMMA2_1B_TTT_ENABLED": "true",
            "T5GEMMA2_1B_AIRV_ENABLED": "true",
            "T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP": str(ttt_items),
            "T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP": str(ttt_items),
            "T5GEMMA2_1B_GRID_TTT_ITEMS_PER_GROUP": str(ttt_items),
            "T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM": str(inf_per_item),
            "T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM": str(inf_per_item),
            "T5GEMMA2_1B_GRID_INFERENCE_ITEMS_PER_TEST_ITEM": str(inf_per_item),
            "T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE": args.support_pair_mode,
            "T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE": args.support_pair_mode,
            "T5GEMMA2_1B_TTT_SUPPORT_PACK_POLICY": args.support_pack_policy,
            "T5GEMMA2_1B_INFERENCE_SUPPORT_PACK_POLICY": args.support_pack_policy,
            "T5GEMMA2_1B_TTT_MAX_SUPPORT_PAIRS": str(args.max_support_pairs),
            "T5GEMMA2_1B_INFERENCE_MAX_SUPPORT_PAIRS": str(args.max_support_pairs),
            "T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS": "true",
            "T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK": "none",
            "T5GEMMA2_1B_TASK_GROUP_SIZE": str(args.task_group_size),
            "T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS": "true",
            "T5GEMMA2_1B_REUSE_FINETUNED_BASE_BETWEEN_GROUPS": "false",
            "T5GEMMA2_1B_GROUP_TTT_BATCHES": "false",
            "T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT": "false",
            "T5GEMMA2_1B_MAX_INPUT_LENGTH": str(args.max_input_length),
            "T5GEMMA2_1B_MAX_TARGET_LENGTH": str(args.max_target_length),
            "T5GEMMA2_1B_MAX_GENERATION_LENGTH": str(args.max_generation_length),
            "T5GEMMA2_1B_LEFT_TRUNCATION": "true",
            "T5GEMMA2_1B_GENERATION_USE_CACHE": "true",
            "T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING": "false",
            "T5GEMMA2_1B_TRAIN_BATCH_SIZE": str(args.train_batch_size),
            "T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS": str(args.gradient_accumulation_steps),
            "T5GEMMA2_1B_EVAL_BATCH_SIZE": str(args.eval_batch_size),
            "T5GEMMA2_1B_LEARNING_RATE": str(args.ttt_learning_rate),
            "T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD": "true",
            "T5GEMMA2_1B_LORA_MODULES_TO_SAVE": "embed_tokens,lm_head",
            "ARC_ENABLE_WANDB": "false",
            "WANDB_DISABLED": "true",
            "TOTAL_TIME_HOURS": str(args.eval_total_time_hours),
            "BUFFER_TIME_MINUTES": str(args.eval_buffer_time_minutes),
        }
    )
    return env


def _run_grid_eval(
    args: argparse.Namespace,
    *,
    step: int,
    stage: str,
    model_path: Path | str,
    task_ids: str,
    ttt_items: int,
    inf_per_item: int,
) -> dict[str, Any]:
    run_root = Path(args.run_root) / f"eval_step_{step:07d}" / stage
    run_root.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.report_prefix}_{stage}_step{step:07d}_{int(time.time())}"
    env = _grid_env(
        args,
        model_path=model_path,
        task_ids=task_ids,
        ttt_items=ttt_items,
        inf_per_item=inf_per_item,
    )
    env["ARC_LOG_DIR"] = str(run_root / "logs")
    env["ARC_TRAINING_LOG_DIR"] = str(run_root / "training_logs")
    env["RELOAD_PATH"] = str(run_root / "reload")
    start = time.time()
    cmd = [
        args.python_bin,
        "-m",
        "src.main_implicit_grid_search",
        "--report-prefix",
        prefix,
        "--title",
        f"{args.title} {stage} step {step}",
        "--run-title",
        f"{args.report_prefix}_{stage}_step{step}_combo{{combo_id}}",
    ]
    _run_streamed(cmd, env=env, log_path=run_root / f"{stage}.log")
    report = _latest_report(prefix, start)
    best = _extract_best_score(report)
    score = dict(best["score"])
    score["duration_sec"] = float(best.get("duration_sec") or 0.0)
    score["report_path"] = str(report)
    score["stage"] = stage
    score["step"] = step
    return score


def _eval_loss(args: argparse.Namespace, *, model_path: Path | str, task_ids: list[str]) -> dict[str, Any]:
    if args.skip_loss:
        return {}

    import torch

    from src.modules.grid_utils import grid_to_nvarc_string, makeprompt
    from src.modules.hf_compat import (
        apply_seq2seq_decoder_label_prep_compat,
        configure_tokenizer_context_limits,
        load_auto_tokenizer_with_local_fallback,
        load_seq2seq_model_with_local_bin_fallback,
        suppress_hf_progress_bars,
    )

    model_path_str = str(model_path)
    adapter_path: str | None = None
    load_path = model_path_str
    tokenizer_source = model_path_str
    path_obj = Path(model_path_str)
    if _has_adapter(path_obj):
        adapter_path = model_path_str
        adapter_cfg = _read_json(path_obj / "adapter_config.json")
        load_path = str(adapter_cfg.get("base_model_name_or_path") or args.base_model)
        tokenizer_source = model_path_str if _has_tokenizer(path_obj) else load_path

    tokenizer = load_auto_tokenizer_with_local_fallback(tokenizer_source)
    configure_tokenizer_context_limits(
        tokenizer,
        max_input_length=int(args.max_input_length),
        max_target_length=int(args.max_target_length),
        left_truncation=True,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    with suppress_hf_progress_bars():
        model = load_seq2seq_model_with_local_bin_fallback(
            load_path,
            trust_remote_code=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=False,
            device_map=None,
            attn_implementation=os.environ.get("T5GEMMA2_1B_ATTN_IMPLEMENTATION", "sdpa"),
        )
    if adapter_path:
        from peft import PeftModel  # type: ignore

        with suppress_hf_progress_bars():
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    apply_seq2seq_decoder_label_prep_compat(model)
    if hasattr(model, "config"):
        model.config.use_cache = False

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    challenges = _read_json(Path(args.data_path))
    solutions = _read_json(Path(args.solutions_path))
    prompts: list[str] = []
    targets: list[str] = []
    for task_id in task_ids:
        task = challenges.get(task_id)
        if not isinstance(task, dict):
            continue
        task_solutions = solutions.get(task_id)
        if not isinstance(task_solutions, list):
            continue
        for idx, test_ex in enumerate(task.get("test") or []):
            if idx >= len(task_solutions) or not isinstance(test_ex, dict):
                continue
            target_grid = task_solutions[idx]
            prompt_task = {
                "train": task.get("train") or [],
                "test": [{"input": test_ex.get("input")}],
            }
            prompts.append(makeprompt(prompt_task, style="digits_holdout").rstrip())
            targets.append(grid_to_nvarc_string(target_grid))

    if not prompts:
        return {"eval_loss": None, "eval_loss_items": 0}

    total_loss = 0.0
    total_tokens = 0
    batch_size = max(1, int(args.loss_eval_batch_size))
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        batch_targets = targets[start : start + batch_size]
        enc = tokenizer(
            batch_prompts,
            max_length=int(args.max_input_length),
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        labels = tokenizer(
            text_target=batch_targets,
            max_length=int(args.max_target_length),
            truncation=True,
            padding=True,
            return_tensors="pt",
        )["input_ids"]
        labels = labels.to(device)
        label_mask = labels.ne(tokenizer.pad_token_id)
        labels = labels.masked_fill(~label_mask, -100)
        enc = {key: value.to(device) for key, value in enc.items()}
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            outputs = model(**enc, labels=labels)
        token_count = int(label_mask.sum().item())
        total_loss += float(outputs.loss.detach().float().item()) * max(1, token_count)
        total_tokens += token_count

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "eval_loss": total_loss / max(1, total_tokens),
        "eval_loss_items": len(prompts),
        "eval_loss_tokens": total_tokens,
    }


def _wandb_run(args: argparse.Namespace):
    if not args.wandb:
        return None
    try:
        import wandb
    except Exception as exc:
        print(f"W&B import failed; continuing without eval logging: {exc}", flush=True)
        return None
    os.environ.setdefault("WANDB_MODE", args.wandb_mode)
    return wandb.init(
        project=args.wandb_project,
        name=args.wandb_name,
        group=args.wandb_group,
        job_type="checkpoint-eval",
        id=args.wandb_run_id or None,
        resume="allow" if args.wandb_run_id else None,
        config={
            "eval_steps": args.eval_steps,
            "data_path": args.data_path,
            "solutions_path": args.solutions_path,
            "ttt_items": args.ttt_items,
            "airv_items_per_test_item": args.inference_items_per_test_item,
            "max_input_length": args.max_input_length,
        },
    )


def _log_metrics(run: Any, *, step: int, payload: dict[str, Any]) -> None:
    printable = json.dumps(payload, sort_keys=True)
    print(f"[eval step {step}] {printable}", flush=True)
    if run is not None:
        run.log(payload, step=step)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", default=os.environ.get("LONG_EVAL_RUN_ROOT", "runs/long_pretrain_eval"))
    parser.add_argument("--base-model", default=os.environ.get("BASE_MODEL", "mindware/t5gemma2-1b-1b-custom-numericchars-dropvision"))
    parser.add_argument("--checkpoint-root", default=os.environ.get("CHECKPOINT_ROOT", "model_pretrained"))
    parser.add_argument("--eval-steps", default=os.environ.get("LONG_EVAL_STEPS", "0,20000"))
    parser.add_argument("--checkpoint-specs", default=os.environ.get("LONG_EVAL_CHECKPOINT_SPECS", ""))
    parser.add_argument("--allow-missing-checkpoints", action="store_true")
    parser.add_argument("--data-path", default=os.environ.get("ARC2_DATA", "/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30/arc-agi-2_evaluation_holdout30_challenges.json"))
    parser.add_argument("--solutions-path", default=os.environ.get("ARC2_SOLUTIONS", "/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30/arc-agi-2_evaluation_holdout30_solutions.json"))
    parser.add_argument("--task-ids-file", default=os.environ.get("HOLDOUT_IDS_FILE", "/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30/holdout_ids.txt"))
    parser.add_argument("--task-ids", default=os.environ.get("TEST_MODE_TASK_IDS", ""))
    parser.add_argument("--num-tasks", type=int, default=int(os.environ.get("LONG_EVAL_NUM_TASKS", "30")))
    parser.add_argument("--ttt-items", type=int, default=int(os.environ.get("LONG_EVAL_TTT_ITEMS", "500")))
    parser.add_argument("--inference-items-per-test-item", type=int, default=int(os.environ.get("LONG_EVAL_AIRV_ITEMS", "50")))
    parser.add_argument("--train-batch-size", type=int, default=int(os.environ.get("LONG_EVAL_TRAIN_BATCH_SIZE", "2")))
    parser.add_argument("--gradient-accumulation-steps", type=int, default=int(os.environ.get("LONG_EVAL_GRAD_ACC", "1")))
    parser.add_argument("--eval-batch-size", type=int, default=int(os.environ.get("LONG_EVAL_BATCH_SIZE", "50")))
    parser.add_argument("--loss-eval-batch-size", type=int, default=int(os.environ.get("LONG_LOSS_EVAL_BATCH_SIZE", "4")))
    parser.add_argument("--max-input-length", type=int, default=int(os.environ.get("LONG_EVAL_MAX_INPUT_LENGTH", "2048")))
    parser.add_argument("--max-target-length", type=int, default=int(os.environ.get("LONG_EVAL_MAX_TARGET_LENGTH", "1024")))
    parser.add_argument("--max-generation-length", type=int, default=int(os.environ.get("LONG_EVAL_MAX_GENERATION_LENGTH", "1024")))
    parser.add_argument("--ttt-learning-rate", default=os.environ.get("LONG_EVAL_TTT_LR", "5e-5"))
    parser.add_argument("--support-pair-mode", default=os.environ.get("LONG_EVAL_SUPPORT_PAIR_MODE", "original"))
    parser.add_argument(
        "--support-pack-policy",
        default=os.environ.get("LONG_EVAL_SUPPORT_PACK_POLICY", "anchor_then_left_trunc"),
    )
    parser.add_argument("--max-support-pairs", type=int, default=int(os.environ.get("LONG_EVAL_MAX_SUPPORT_PAIRS", "-1")))
    parser.add_argument("--task-group-size", type=int, default=int(os.environ.get("LONG_EVAL_TASK_GROUP_SIZE", "1")))
    parser.add_argument("--eval-total-time-hours", type=float, default=float(os.environ.get("LONG_EVAL_TOTAL_TIME_HOURS", "48")))
    parser.add_argument("--eval-buffer-time-minutes", type=float, default=float(os.environ.get("LONG_EVAL_BUFFER_TIME_MINUTES", "20")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("LONG_EVAL_SEED", "42")))
    parser.add_argument("--python-bin", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--model-config-module", default=os.environ.get("LONG_EVAL_MODEL_CONFIG", "t5gemma2_1b_numericchars_nvarc_ttt_airv_grid"))
    parser.add_argument("--report-prefix", default=os.environ.get("LONG_EVAL_REPORT_PREFIX", "t5gemma2_1b_longmix_ckpt_eval"))
    parser.add_argument("--title", default=os.environ.get("LONG_EVAL_TITLE", "T5Gemma2 1B Long Pretrain Checkpoint Eval"))
    parser.add_argument("--skip-zero-shot", action="store_true")
    parser.add_argument("--skip-ttt-airv", action="store_true")
    parser.add_argument("--skip-loss", action="store_true")
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=os.environ.get("LONG_EVAL_WANDB", "true").lower() not in {"0", "false", "no", "off"})
    parser.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "online"))
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "arc2026-t5gemma"))
    parser.add_argument("--wandb-group", default=os.environ.get("WANDB_RUN_GROUP", "t5gemma2-long-pretrain"))
    parser.add_argument("--wandb-name", default=os.environ.get("LONG_EVAL_WANDB_NAME", "t5gemma2-long-pretrain-eval"))
    parser.add_argument("--wandb-run-id", default=os.environ.get("LONG_EVAL_WANDB_RUN_ID", ""))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    Path(args.run_root).mkdir(parents=True, exist_ok=True)
    task_ids_list = _read_task_ids(args)[: int(args.num_tasks)]
    task_ids_csv = ",".join(task_ids_list)
    run = _wandb_run(args)
    for step in _parse_steps(args.eval_steps):
        model_path = _checkpoint_for_step(args, step)
        if model_path is None:
            print(f"[eval step {step}] checkpoint missing; skipped", flush=True)
            continue

        payload: dict[str, Any] = {
            "eval/pretrain_step": step,
            "eval/model_path": str(model_path),
        }
        try:
            loss_metrics = _eval_loss(args, model_path=model_path, task_ids=task_ids_list)
            for key, value in loss_metrics.items():
                payload[f"eval_loss/{key}"] = value
        except Exception as exc:
            payload["eval_loss/error"] = str(exc)
            print(f"Loss eval failed for step {step}: {exc}", flush=True)

        if not args.skip_zero_shot:
            zero = _run_grid_eval(
                args,
                step=step,
                stage="zero_shot",
                model_path=model_path,
                task_ids=task_ids_csv,
                ttt_items=0,
                inf_per_item=0,
            )
            for key, value in zero.items():
                payload[f"zero_shot/{key}"] = value

        if not args.skip_ttt_airv:
            airv = _run_grid_eval(
                args,
                step=step,
                stage="ttt_airv",
                model_path=model_path,
                task_ids=task_ids_csv,
                ttt_items=int(args.ttt_items),
                inf_per_item=int(args.inference_items_per_test_item),
            )
            for key, value in airv.items():
                payload[f"ttt_airv/{key}"] = value

        _log_metrics(run, step=step, payload=payload)

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
