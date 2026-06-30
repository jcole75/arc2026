"""Utility helpers for managing scaling runs and telemetry."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any


try:  # transformers is optional at runtime
    from transformers import AutoTokenizer  # type: ignore
except Exception:  # pragma: no cover - allow environments without transformers
    AutoTokenizer = None  # type: ignore

from . import config
from .config import USE_FLAX, USE_TPU
from .data_loader import load_data
from .dataset_generator import make_datasets
from .distributed_executor import predict_distributed
from .grid_utils import makeprompt, prompt_style_uses_compact_suffix
from .refine_utils import ensure_general_prompt_prefix
from .scaling_logging import (
    SCALING_CSV_COLUMNS,
    PhaseContext,
    ScalingMetricsCollector,
    resolve_task_log_dir,
    stage_scaling_logs,
)
from .scoring import get_solutions_path, score_if_solutions_available
from .submission_handler import make_submission
from .git_utils import get_uncommitted_changes


TOKENIZER_CACHE: dict[str, Any] = {}


def _get_prompt_prefixes(model_path: str) -> tuple[str, str]:
    settings = getattr(config, "MODEL_SETTINGS", {}).get(model_path, {}) or {}
    general_settings = settings.get("general", {}) or {}
    prompt_settings = general_settings.get("prompt_settings") or {}
    general_prefix = str(prompt_settings.get("general_prefix") or "")
    refine_prefix = str(prompt_settings.get("refine_prefix") or general_prefix)
    return general_prefix, refine_prefix


def _contains_unresolved_template(value: str | None) -> bool:
    if not value:
        return False
    return ("${" in value and "}" in value) or ("{{" in value and "}}" in value)


def _expand_path(raw: str | None) -> Path | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    expanded = os.path.expandvars(os.path.expanduser(text))
    if _contains_unresolved_template(expanded):
        return None
    try:
        return Path(expanded)
    except Exception:
        return None


def resolve_scaling_log_dir() -> Path | None:
    """Identify the scaling telemetry directory if one was created."""
    candidates: list[Path] = []
    scaling_dir_env = _expand_path(os.environ.get("ARC_SCALING_LOG_DIR"))
    if scaling_dir_env:
        candidates.append(scaling_dir_env)
    arc_log_dir = _expand_path(os.environ.get("ARC_LOG_DIR"))
    if arc_log_dir:
        candidates.append(arc_log_dir / "scaling")
    task_dir = resolve_task_log_dir()
    if task_dir is not None:
        candidates.append(task_dir / "scaling")
    candidates.append(Path("run_logs") / "scaling")
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


def export_scaling_artifacts(run_id: str) -> None:
    source = resolve_scaling_log_dir()
    if source is None:
        return
    stage_scaling_logs(source, run_id, force=True)


def collect_repo_state() -> dict[str, Any]:
    info: dict[str, Any] = {
        "commit_sha": None,
        "short_sha": None,
        "git_branch": None,
        "git_dirty": None,
        "status_porcelain": None,
        "status_summary": None,
        "modified_files": [],
        "untracked_files": [],
        "staged_files": [],
        "diff_head": None,
        "diff_cached": None,
    }

    with suppress(Exception):
        commit_sha = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
            .strip()
        )
        info["commit_sha"] = commit_sha
        info["short_sha"] = commit_sha[:8]
    with suppress(Exception):
        info["git_branch"] = (
            subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL, text=True)
            .strip()
        )
    with suppress(Exception):
        status = subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True)
        info["status_porcelain"] = status
        info["git_dirty"] = bool(status.strip())
    with suppress(Exception):
        summary = subprocess.check_output(["git", "status", "-sb"], stderr=subprocess.DEVNULL, text=True)
        info["status_summary"] = summary
    with suppress(Exception):
        staged = subprocess.check_output(["git", "diff", "--name-only", "--cached"], stderr=subprocess.DEVNULL, text=True)
        info["staged_files"] = [line.strip() for line in staged.splitlines() if line.strip()]
    with suppress(Exception):
        modified, untracked = get_uncommitted_changes()
        info["modified_files"] = modified
        info["untracked_files"] = untracked
        info["git_dirty"] = info.get("git_dirty") or bool(modified or untracked)
    with suppress(Exception):
        diff_head = subprocess.check_output(["git", "diff", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        info["diff_head"] = diff_head
    with suppress(Exception):
        diff_cached = subprocess.check_output(["git", "diff", "--cached", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        info["diff_cached"] = diff_cached
    return info


def collect_device_summary(torch_module: Any = None) -> dict[str, Any]:
    """Gather device information for scaling telemetry."""
    info: dict[str, Any] = {
        "device_type": None,
        "vram_gb": None,
        "driver_version": None,
        "cuda_rocm_xla_version": None,
        "devices_per_host": None,
    }
    torch_ref = torch_module
    if torch_ref is None and not USE_FLAX:
        try:  # Lazy import to avoid forcing dependency for TPU runs
            import torch as torch_ref  # type: ignore
        except Exception:  # pragma: no cover - torch unavailable environments
            torch_ref = None
    with suppress(Exception):
        if torch_ref and torch_ref.cuda.is_available():
            name = torch_ref.cuda.get_device_name(0)
            props = torch_ref.cuda.get_device_properties(0)
            info["device_type"] = name
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["driver_version"] = torch_ref.version.cuda
            info["cuda_rocm_xla_version"] = torch_ref.version.cuda
            info["devices_per_host"] = torch_ref.cuda.device_count()
        elif USE_FLAX:
            info["device_type"] = "tpu" if USE_TPU else "flax-gpu"
    return info


def finalize_pretrain_scaling(
    scaling_collector: ScalingMetricsCollector | None,
    context: PhaseContext | None,
    *,
    repo_state: dict[str, Any],
    device_summary: dict[str, Any],
    world_size: int,
    train_metrics: dict[str, Any] | None,
    model_name: str,
    success: bool,
    error_message: str | None = None,
) -> None:
    if scaling_collector is None or context is None:
        return
    phase_end = time.time()
    devices_per_host = device_summary.get("devices_per_host")
    host_count: int | None = None
    try:
        if devices_per_host and devices_per_host > 0:
            host_count = max(1, world_size // devices_per_host)
    except Exception:
        host_count = None
    metrics_row: dict[str, Any] = {
        "time_start": context.time_start,
        "time_end": phase_end,
        "commit_sha": repo_state.get("commit_sha"),
        "git_branch": repo_state.get("git_branch"),
        "git_dirty": repo_state.get("git_dirty"),
        "model_name": model_name,
        "scaling_enabled": True,
        "scaling_phases": "pretrain",
        "ttt_enabled": True,
        "airv_enabled": False,
        "host_count": host_count,
        **device_summary,
        "world_size": world_size,
        "tokens_total": train_metrics.get("tokens_total") or 0 if train_metrics else 0,
        "steps_total": train_metrics.get("steps_total") or 0 if train_metrics else 0,
        "loss_train_final": train_metrics.get("loss_train_final") if train_metrics else None,
        "loss_train_min": train_metrics.get("loss_train_min") if train_metrics else None,
        "duration_s": max(0.0, phase_end - context.time_start),
    }
    if train_metrics:
        for key in ["lr", "grad_norm_mean", "grad_norm_std", "throughput_tokens_per_s", "device_hours"]:
            if key in train_metrics and train_metrics[key] is not None:
                metrics_row[key] = train_metrics[key]
    summary_payload: dict[str, Any] = {
        "run_id": context.run_id,
        "phase": context.phase,
        "model": model_name,
        "tokens_total": metrics_row.get("tokens_total", 0),
        "steps_total": metrics_row.get("steps_total", 0),
        "success": success,
    }
    if error_message:
        summary_payload["error"] = error_message
        metrics_row.setdefault("delta_vs_prev_phase_json", json.dumps({"error": error_message}))
    try:
        scaling_collector.finalize_phase(metrics_row, summary=summary_payload)
    except Exception as exc:
        print(f"⚠️ Pretrain phase scaling finalization failed: {exc}")


def _estimate_inference_token_stats(
    inf_payload: dict[str, dict[str, Any]],
    model_path: str,
) -> dict[str, Any]:
    tokenizer = TOKENIZER_CACHE.get(model_path)
    if tokenizer is None and AutoTokenizer is not None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            TOKENIZER_CACHE[model_path] = tokenizer
        except Exception:
            tokenizer = None
    total_prompts = 0
    total_chars = 0
    total_tokens = 0
    general_prefix, refine_prefix = _get_prompt_prefixes(model_path)
    prompt_format = str(
        getattr(config, "MODEL_SETTINGS", {}).get(model_path, {}).get("general", {}).get("prompt_format")
        or "legacy"
    ).lower()
    for entry in inf_payload.values():
        for task in entry.get("tasks", []):
            try:
                prompt_raw = makeprompt(task, style=prompt_format)
                prompt_prefixed = ensure_general_prompt_prefix(prompt_raw, general_prefix, refine_prefix).rstrip()
                prompt = (
                    prompt_prefixed
                    if prompt_style_uses_compact_suffix(prompt_format)
                    else f"{prompt_prefixed} "
                )
            except Exception:
                prompt = ""
            total_prompts += 1
            total_chars += len(prompt)
            if tokenizer is not None:
                try:
                    total_tokens += len(tokenizer.encode(prompt, add_special_tokens=False))
                except Exception:
                    tokenizer = None
                    total_tokens = 0
            if tokenizer is None:
                total_tokens += len(prompt) // 4
    if total_prompts == 0:
        return {"prompts": 0, "avg_chars": 0.0, "tokens_est": 0, "avg_tokens": 0.0}
    avg_chars = total_chars / total_prompts
    avg_tokens = (total_tokens / total_prompts) if total_prompts else 0.0
    return {
        "prompts": total_prompts,
        "avg_chars": avg_chars,
        "tokens_est": int(total_tokens),
        "avg_tokens": avg_tokens,
    }


def load_ood_panel(panel_cfg: dict) -> dict | None:
    if not panel_cfg or not panel_cfg.get("enabled"):
        return None
    resource = panel_cfg.get("resource")
    if not resource:
        print("⚠️ OOD panel enabled but no resource path provided.")
        return None
    challenges_path = Path(resource)
    if challenges_path.is_dir():
        challenges_path = challenges_path / "challenges.json"
    challenges_path = challenges_path.resolve()
    if not challenges_path.exists():
        print(f"⚠️ OOD panel challenges file not found: {challenges_path}")
        return None
    try:
        panel_tasks = load_data(str(challenges_path), limit=None)
    except Exception as exc:
        print(f"⚠️ Failed loading OOD panel from {challenges_path}: {exc}")
        return None
    if not panel_tasks:
        print(f"⚠️ OOD panel dataset at {challenges_path} is empty.")
        return None
    solutions_path = get_solutions_path(str(challenges_path))
    if not solutions_path or not os.path.exists(solutions_path):
        print(f"⚠️ OOD panel solutions file not found for {challenges_path}")
        return None
    target_inf = int(panel_cfg.get("target_inference", 20))
    return {
        "data_path": str(challenges_path),
        "tasks": panel_tasks,
        "keys": list(panel_tasks.keys()),
        "target_inference": target_inf,
    }


def _evaluate_ood_panel(
    phase_name: str,
    model_path: str,
    current_model_settings: dict,
    ood_panel_info: dict,
    *,
    airv_enabled: bool,
    baseline_score: float | None,
    get_setting: Callable[[str, str | None, Any], Any],
    build_inference_settings_fn: Callable[[dict, str, bool], dict],
    postprocess_fn: Callable,
) -> dict[str, Any]:
    try:
        panel_tasks = ood_panel_info.get("tasks") or {}
        panel_keys = ood_panel_info.get("keys") or []
        if not panel_tasks or not panel_keys:
            return {}

        def _S(name: str, section: str | None = None, default: Any = None):
            return get_setting(name, section, default)

        target_inf = int(ood_panel_info.get("target_inference", 20) or 20)
        max_in = _S("max_input_length", "general", 2048)
        max_tg = _S("max_target_length", "general", 512)
        panel_subset = {k: panel_tasks[k] for k in panel_keys if k in panel_tasks}
        if not panel_subset:
            return {}
        _, inf_data, _ = make_datasets(
            panel_subset,
            list(panel_subset.keys()),
            0,
            target_inf,
            max_in,
            max_tg,
            model_path,
            airv_enabled_for_model=airv_enabled,
            enable_token_filtering=_S("enable_token_filtering", "general", True),
        )
        inf_payload = {k: v for k, v in inf_data.items() if v.get("tasks")}
        if not inf_payload:
            return {}
        inf_settings = build_inference_settings_fn(current_model_settings, model_path, airv_enabled)
        raw_pred = predict_distributed(
            model_path,
            inf_payload,
            list(inf_payload.keys()),
            inf_settings,
        )
        tmp_per_run = {0: {}}
        tmp_per_model = {0: {k: [] for k in panel_subset}}
        tmp_aggregated = {k: [] for k in panel_subset}
        counters = {"total_raw": 0, "total_parsed": 0, "total_valid": 0}
        postprocess_fn(
            raw_pred,
            os.path.basename(model_path),
            current_model_settings,
            tmp_per_run,
            tmp_per_model,
            tmp_aggregated,
            model_idx=0,
            run_idx=0,
            counters=counters,
            enable_self_ensemble=True,
            enable_model_ensemble=True,
        )
        tmpdir = Path(tempfile.mkdtemp(prefix=f"ood_{phase_name}_"))
        try:
            ood_submission = tmpdir / "submission.json"
            make_submission(tmp_aggregated, list(panel_subset.keys()), str(ood_submission))
            scoring = score_if_solutions_available(
                str(ood_submission),
                ood_panel_info["data_path"],
                list(panel_subset.keys()),
                {"phase": f"ood_{phase_name}"},
                None,
                tmp_aggregated,
                skip_visuals=True,
            )
        finally:
            with suppress(Exception):
                shutil.rmtree(tmpdir)
        if not scoring:
            return {}
        overall = scoring.get("overall_stats") or {}
        top2 = overall.get("overall_top2_score")
        if top2 is None:
            return {}
        panel_loss = 1.0 - float(top2)
        offset = None if baseline_score is None else (float(baseline_score) - float(top2))
        return {
            "ood_panel_loss": panel_loss,
            "ood_offset_vs_indist": offset,
            "summary": {"ood_panel_score": top2},
        }
    except Exception as exc:
        print(f"⚠️ OOD panel evaluation for '{phase_name}' failed: {exc}")
        return {}


def run_scaling_inference_phase(
    phase_name: str,
    model_path: str,
    current_model_settings: dict,
    all_task_data: dict,
    task_keys_for_submission: list[str],
    active_task_keys: list[str],
    scaling_collector: ScalingMetricsCollector | None,
    run_logger,
    repo_state: dict,
    device_summary: dict,
    world_size: int,
    *,
    airv_enabled: bool,
    data_path: str,
    get_setting: Callable[[str, str | None, Any], Any],
    build_inference_settings_fn: Callable[[dict, str, bool], dict],
    postprocess_fn: Callable,
    ood_panel_info: dict | None = None,
    extra_metrics: dict[str, Any] | None = None,
    ttft_task_rows: list[dict[str, Any]] | None = None,
) -> None:
    if scaling_collector is None:
        return
    phase_context = PhaseContext(
        run_logger.run_id,
        phase_name,
        {
            "model_name": os.path.basename(model_path),
            "scaling_enabled": True,
        },
        time_start=time.time(),
    )
    scaling_collector.start_phase(phase_context)
    phase_start = phase_context.time_start
    try:
        data_for_keys = {k: all_task_data[k] for k in active_task_keys if k in all_task_data}
        if not data_for_keys:
            raise RuntimeError("No active tasks available for scaling phase")

        def _S(name: str, section: str | None = None, default: Any = None):
            return get_setting(name, section, default)

        target_inf = _S("target_total_inference_items", "inference", 0)
        max_in = _S("max_input_length", "general", 2048)
        max_tg = _S("max_target_length", "general", 512)
        _ttt_unused, inf_data, ds_stats = make_datasets(
            data_for_keys,
            list(data_for_keys.keys()),
            0,
            target_inf,
            max_in,
            max_tg,
            model_path,
            airv_enabled_for_model=airv_enabled,
            enable_token_filtering=_S("enable_token_filtering", "general", True),
        )
        inf_payload = {k: v for k, v in inf_data.items() if v.get("tasks")}
        if not inf_payload:
            raise RuntimeError("No inference payload generated for scaling phase")
        inf_settings = build_inference_settings_fn(current_model_settings, model_path, airv_enabled)
        raw_pred = predict_distributed(
            model_path,
            inf_payload,
            list(inf_payload.keys()),
            inf_settings,
        )
        tmp_per_run = {0: {}}
        tmp_per_model = {0: {k: [] for k in task_keys_for_submission}}
        tmp_aggregated = {k: [] for k in task_keys_for_submission}
        counters = {
            "total_raw": 0,
            "total_parsed": 0,
            "total_valid": 0,
            "empty_samples": 0,
            "max_empty_samples": 5,
        }
        postprocess_fn(
            raw_pred,
            os.path.basename(model_path),
            current_model_settings,
            tmp_per_run,
            tmp_per_model,
            tmp_aggregated,
            model_idx=0,
            run_idx=0,
            counters=counters,
            enable_self_ensemble=True,
            enable_model_ensemble=True,
        )
        inference_stats = _estimate_inference_token_stats(inf_payload, model_path)
        with tempfile.TemporaryDirectory(prefix=f"scaling_{phase_name}_") as tmpdir:
            submission_path = os.path.join(tmpdir, f"submission_{phase_name}.json")
            make_submission(tmp_aggregated, task_keys_for_submission, submission_path)
            run_aug_meta = {
                "total_model_outputs": counters["total_raw"],
                "unparseable_outputs": counters["total_raw"] - counters["total_parsed"],
                "phase": phase_name,
                "augmentation_stats": ds_stats,
            }
            scoring = score_if_solutions_available(
                submission_path,
                data_path,
                list(data_for_keys.keys()),
                run_aug_meta,
                run_logger.run_data,
                tmp_aggregated,
                skip_visuals=True,
            )
        overall = scoring.get("overall_stats", {}) if scoring else {}
        solved = None
        total_tasks = None
        top2 = None
        top1 = None
        if overall:
            top2 = overall.get("overall_top2_score")
            top1 = overall.get("overall_top1_score")
            total_tasks = overall.get("total_tasks")
            task_res = scoring.get("task_results", []) if scoring else []
            solved = sum(1 for t in task_res if t.get("task_score", 0) > 0)
        devices_per_host = device_summary.get("devices_per_host")
        host_count = None
        try:
            if devices_per_host and devices_per_host > 0:
                host_count = max(1, world_size // devices_per_host)
        except Exception:
            host_count = None
        metrics_row: dict[str, Any] = {
            "time_start": phase_start,
            "time_end": time.time(),
            "commit_sha": repo_state.get("commit_sha"),
            "git_branch": repo_state.get("git_branch"),
            "git_dirty": repo_state.get("git_dirty"),
            "host_count": host_count,
            "devices_per_host": devices_per_host,
            "world_size": world_size,
            "device_type": device_summary.get("device_type"),
            "vram_gb": device_summary.get("vram_gb"),
            "driver_version": device_summary.get("driver_version"),
            "cuda_rocm_xla_version": device_summary.get("cuda_rocm_xla_version"),
            "scaling_enabled": True,
            "scaling_phases": phase_name,
            "model_name": os.path.basename(model_path),
            "airv_enabled": airv_enabled,
            "items_solved": solved,
            "items_scored": total_tasks,
            "items_failed": (total_tasks - solved) if (total_tasks is not None and solved is not None) else None,
            "top1_pass": top1,
            "top2_pass": top2,
            "beam_size": _S("num_beams", "inference", 1),
            "temperature": _S("temperature", "inference", None),
            "top_p": _S("top_p", "inference", None),
            "dataset_mixture_json": json.dumps({}),
            "delta_vs_prev_phase_json": json.dumps({}),
            "determinism_flags_json": json.dumps({"beam_size": _S("num_beams", "inference", 1)}),
            "shape_metadata_json": json.dumps({"model_type": _S("model_type", "general", "seq2seq")}),
            "precision_metadata_json": json.dumps(
                {
                    "use_bf16": _S("use_bf16", "training", False),
                    "use_fp16": _S("use_fp16", "training", False),
                }
            ),
        }
        if inference_stats:
            if metrics_row.get("tokens_total") is None:
                metrics_row["tokens_total"] = inference_stats.get("tokens_est")
            metrics_row.setdefault("seq_len_effective_mean", inference_stats.get("avg_chars"))
            if metrics_row.get("time_end") and metrics_row.get("time_start"):
                # Estimate throughput tokens/s if duration is known
                duration = max(0.0, metrics_row["time_end"] - metrics_row["time_start"])
                if duration > 0 and inference_stats.get("tokens_est"):
                    metrics_row["throughput_tokens_per_s"] = inference_stats["tokens_est"] / duration
        if ood_panel_info:
            baseline = overall.get("overall_top2_score") if overall else None
            ood_metrics = _evaluate_ood_panel(
                phase_name,
                model_path,
                current_model_settings,
                ood_panel_info,
                airv_enabled=airv_enabled,
                baseline_score=baseline,
                get_setting=get_setting,
                build_inference_settings_fn=build_inference_settings_fn,
                postprocess_fn=postprocess_fn,
            )
        else:
            ood_metrics = {}
        if extra_metrics:
            for key, value in extra_metrics.items():
                if key in SCALING_CSV_COLUMNS and value is not None:
                    metrics_row[key] = value
        summary_payload = {
            "run_id": run_logger.run_id,
            "phase": phase_name,
            "model": os.path.basename(model_path),
            "items_solved": solved,
            "items_scored": total_tasks,
            "score_top2": top2,
            "duration_s": time.time() - phase_start,
            "ood_panel_loss": ood_metrics.get("ood_panel_loss") if ood_metrics else None,
        }
        scaling_collector.finalize_phase(
            metrics_row,
            summary=summary_payload,
            ttft_tasks=ttft_task_rows,
        )
    except Exception as exc:
        metrics_row = {
            "time_start": phase_start,
            "time_end": time.time(),
            "commit_sha": repo_state.get("commit_sha"),
            "git_branch": repo_state.get("git_branch"),
            "git_dirty": repo_state.get("git_dirty"),
            "scaling_enabled": True,
            "scaling_phases": phase_name,
            "model_name": os.path.basename(model_path),
            "delta_vs_prev_phase_json": json.dumps({"error": str(exc)}),
        }
        summary_payload = {
            "run_id": run_logger.run_id,
            "phase": phase_name,
            "model": os.path.basename(model_path),
            "status": "error",
            "message": str(exc),
        }
        scaling_collector.finalize_phase(metrics_row, summary=summary_payload)
        print(f"⚠️ Scaling phase '{phase_name}' failed: {exc}")


def build_ttft_task_rows(
    ttt_items: list[dict] | None,
    metrics: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not ttt_items or not metrics:
        return []
    counts: dict[str, int] = {}
    for item in ttt_items:
        key = item.get("task_key") or item.get("task_id") or item.get("task") or "unknown"
        counts[key] = counts.get(key, 0) + 1
    rows: list[dict[str, Any]] = []
    for task_id, count in counts.items():
        rows.append(
            {
                "task_id": task_id,
                "ttft_steps": metrics.get("ttft_steps"),
                "ttft_tokens": metrics.get("ttft_tokens"),
                "ttft_time_s": metrics.get("ttft_time_s"),
                "train_loss_first": metrics.get("train_loss_first"),
                "train_loss_last": metrics.get("loss_train_final"),
                "early_stop": False,
                "items_solved_after_ttft": None,
                "airv_vote_entropy_after_ttft": None,
                "ttft_dataset_examples": count,
                "ttft_dataset_unique_tokens": None,
            }
        )
    return rows


__all__ = [
    "build_ttft_task_rows",
    "collect_device_summary",
    "collect_repo_state",
    "export_scaling_artifacts",
    "finalize_pretrain_scaling",
    "load_ood_panel",
    "resolve_scaling_log_dir",
    "run_scaling_inference_phase",
]
