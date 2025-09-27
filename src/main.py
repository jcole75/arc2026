#!/usr/bin/env python3
"""
Main solution script for ARC Prize 2025
Kaggle submission entry point
Refactor notes:
- Consolidated repeated TTRL/TTT dataset prep, task_id creation, CSV/HTML artifacts, TTRL dispatch,
  inference settings build, prediction post-processing, and augmentation stats updates into helpers.
- Fixed several obvious issues (e.g., duplicate imports, undefined IS_KAGGLE -> is_kaggle, added GPU clears for performance).
- Reduced lines by removing redundancies, combining prints, and simplifying conditional logic.
- Performance: Added more frequent _safe_gpu_clear() calls after resource-intensive operations.
"""
import os
import sys
import time
import json
import gc
import traceback
import csv
import glob
import math
import subprocess
import tempfile
import shutil
from typing import Optional, Dict, List, Any
from pathlib import Path
from datetime import datetime
import pandas as pd
# --- Imports from project modules ---
from .modules.config import *  # noqa: F401,F403 (RUN_TITLE, MODEL_PATHS, etc.)
from .modules import config
from .modules.config import get_ensemble_settings, is_ttrl_enabled, get_nested_setting, get_ttrl_config, get_scaling_settings
from .modules.scaling_logging import (
    PhaseContext,
    ScalingMetricsCollector,
    SCALING_CSV_COLUMNS,
    stage_scaling_logs,
    resolve_task_log_dir,
)
from .modules.data_loader import load_data
from .modules.dataset_generator import make_datasets, prep_ttt_dataset
from .modules.distributed_executor import train_distributed, predict_distributed
from .modules.ttrl_executor import run_ttrl_for_model
from .modules.submission_handler import make_submission
from .modules.confidence_filter import apply_confidence_filter
try:
    from .modules.utils import (
        setup_multiprocessing, cleanup_directories, setup_kaggle_environment,
        display_working_directory_contents, average_model_weights, validate_models_for_averaging,
        get_model_ensemble_paths, cleanup_ensemble_models, debug_print
    )
except ImportError:
    from .modules.utils import (
        setup_multiprocessing, cleanup_directories, setup_kaggle_environment,
        display_working_directory_contents, average_model_weights, validate_models_for_averaging,
        get_model_ensemble_paths, cleanup_ensemble_models
    )
    def debug_print(*args, **kwargs):
        if ('DEBUG_MODE' in globals() and DEBUG_MODE) or ('VERBOSE_LOGGING' in globals() and VERBOSE_LOGGING):
            print(*args, **kwargs)
from .modules.scoring import score_if_solutions_available, get_solutions_path
from .modules.session_logger import initialize_session_logger, finalize_session_logger, get_session_logger


def _find_real_task_dir_for_pretrained():
    """Delegate to the shared resolver so pretrain logic uses the same heuristics."""
    return resolve_task_log_dir()
from .modules.config import RunLogger
from .modules.grid_utils import (
    output_to_grid,
    is_valid_prediction,
    is_grid,
    makeprompt,
    output_prefix,
    grid_to_string,
    resize_grid,
    scramble_grid_cells,
    prompt_to_arc_task,
)
from .modules.transformations import apply_decoder_description
from .modules.refine_utils import build_refine_prompt, build_grid_state_refine_prompt
DISABLE_REFINEMENT = str(os.environ.get('DISABLE_REFINEMENT', '0')).strip().lower() in {'1', 'true', 'yes', 'on'}
# --- Torch lazy import ---
if not USE_FLAX:
    try:
        import torch  # type: ignore
    except ImportError:
        torch = None
else:
    torch = None
# ======================================================================================
# Small utilities
# ======================================================================================
def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")
def _safe_gpu_clear():
    gc.collect()
    if torch and torch.cuda.is_available():
        torch.cuda.empty_cache()

_MODEL_FILE_PATTERNS = [
    "pytorch_model.bin",
    "pytorch_model-*.bin",
    "pytorch_model-*-of-*.bin",
    "pytorch_model.safetensors",
    "pytorch_model-*.safetensors",
    "model.safetensors",
    "model-*.safetensors",
    "model.bin",
    "flax_model.msgpack",
]


def _directory_has_model_weights(directory: Optional[str]) -> bool:
    if not directory or not os.path.isdir(directory):
        return False
    for pattern in _MODEL_FILE_PATTERNS:
        if glob.glob(os.path.join(directory, pattern)):
            return True
    return False


def _estimate_global_batch(per_device_bs: int, grad_accum: int) -> int:
    world_size = 1
    try:
        env_ws = os.environ.get('WORLD_SIZE')
        if env_ws:
            world_size = max(1, int(env_ws))
        elif torch and torch.cuda.is_available():
            detected = torch.cuda.device_count()
            if detected:
                world_size = detected
    except Exception:
        pass
    per_device_bs = max(1, int(per_device_bs or 1))
    grad_accum = max(1, int(grad_accum or 1))
    return max(1, per_device_bs * grad_accum * world_size)


def _collect_repo_state() -> dict:
    info = {'commit_sha': None, 'git_branch': None, 'git_dirty': None}
    try:
        info['commit_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        pass
    try:
        info['git_branch'] = subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        pass
    try:
        status = subprocess.check_output(['git', 'status', '--porcelain'], stderr=subprocess.DEVNULL).decode()
        info['git_dirty'] = bool(status.strip())
    except Exception:
        info['git_dirty'] = None
    return info


TOKENIZER_CACHE: Dict[str, Any] = {}


def _contains_unresolved_template(value: Optional[str]) -> bool:
    if not value:
        return False
    return ('${' in value and '}' in value) or ('{{' in value and '}}' in value)


def _expand_path(raw: Optional[str]) -> Optional[Path]:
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


def _resolve_scaling_log_dir() -> Optional[Path]:
    """Identify the scaling telemetry directory if one was created."""
    candidates: List[Path] = []
    scaling_dir_env = _expand_path(os.environ.get('ARC_SCALING_LOG_DIR'))
    if scaling_dir_env:
        candidates.append(scaling_dir_env)
    arc_log_dir = _expand_path(os.environ.get('ARC_LOG_DIR'))
    if arc_log_dir:
        candidates.append(arc_log_dir / 'scaling')
    task_dir = resolve_task_log_dir()
    if task_dir is not None:
        candidates.append(task_dir / 'scaling')
    candidates.append(Path('run_logs') / 'scaling')
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


def _export_scaling_artifacts(run_id: str) -> None:
    source = _resolve_scaling_log_dir()
    if source is None:
        return
    stage_scaling_logs(source, run_id, force=True)


def _collect_device_summary() -> dict:
    info = {
        'device_type': None,
        'vram_gb': None,
        'driver_version': None,
        'cuda_rocm_xla_version': None,
        'devices_per_host': None,
    }
    try:
        if torch and torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info['device_type'] = name
            info['vram_gb'] = round(props.total_memory / (1024 ** 3), 2)
            info['driver_version'] = torch.version.cuda
            info['cuda_rocm_xla_version'] = torch.version.cuda
            info['devices_per_host'] = torch.cuda.device_count()
        elif USE_FLAX:
            info['device_type'] = 'tpu' if USE_TPU else 'flax-gpu'
    except Exception:
        pass
    return info


def _finalize_pretrain_scaling(
    scaling_collector: Optional[ScalingMetricsCollector],
    context: Optional[PhaseContext],
    *,
    repo_state: Dict[str, Any],
    device_summary: Dict[str, Any],
    world_size: int,
    train_metrics: Optional[Dict[str, Any]],
    model_name: str,
    success: bool,
    error_message: Optional[str] = None,
) -> None:
    if scaling_collector is None or context is None:
        return
    phase_end = time.time()
    devices_per_host = device_summary.get('devices_per_host')
    host_count: Optional[int] = None
    try:
        if devices_per_host and devices_per_host > 0:
            host_count = max(1, world_size // devices_per_host)
    except Exception:
        host_count = None
    metrics_row: Dict[str, Any] = {
        'time_start': context.time_start,
        'time_end': phase_end,
        'commit_sha': repo_state.get('commit_sha'),
        'git_branch': repo_state.get('git_branch'),
        'git_dirty': repo_state.get('git_dirty'),
        'model_name': model_name,
        'scaling_enabled': True,
        'scaling_phases': 'pretrain',
        'ttt_enabled': True,
        'airv_enabled': False,
        'host_count': host_count,
        **device_summary,
        'world_size': world_size,
        'tokens_total': train_metrics.get('tokens_total') or 0 if train_metrics else 0,
        'steps_total': train_metrics.get('steps_total') or 0 if train_metrics else 0,
        'loss_train_final': train_metrics.get('loss_train_final') if train_metrics else None,
        'loss_train_min': train_metrics.get('loss_train_min') if train_metrics else None,
        'duration_s': max(0.0, phase_end - context.time_start),
    }
    if train_metrics:
        for key in ['lr', 'grad_norm_mean', 'grad_norm_std', 'throughput_tokens_per_s', 'device_hours']:
            if key in train_metrics and train_metrics[key] is not None:
                metrics_row[key] = train_metrics[key]
    summary_payload: Dict[str, Any] = {
        'run_id': context.run_id,
        'phase': context.phase,
        'model': model_name,
        'tokens_total': metrics_row.get('tokens_total', 0),
        'steps_total': metrics_row.get('steps_total', 0),
        'success': success,
    }
    if error_message:
        summary_payload['error'] = error_message
        metrics_row.setdefault('delta_vs_prev_phase_json', json.dumps({'error': error_message}))
    try:
        scaling_collector.finalize_phase(metrics_row, summary=summary_payload)
    except Exception as exc:
        print(f"⚠️ Pretrain phase scaling finalization failed: {exc}")


def _estimate_inference_token_stats(inf_payload: Dict[str, Dict[str, Any]], model_path: str) -> Dict[str, Any]:
    tokenizer = TOKENIZER_CACHE.get(model_path)
    if tokenizer is None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            TOKENIZER_CACHE[model_path] = tokenizer
        except Exception:
            tokenizer = None
    total_prompts = 0
    total_chars = 0
    total_tokens = 0
    for entry in inf_payload.values():
        for task in entry.get('tasks', []):
            try:
                prompt = makeprompt(task).rstrip() + ' '
            except Exception:
                prompt = ''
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
        return {'prompts': 0, 'avg_chars': 0.0, 'tokens_est': 0, 'avg_tokens': 0.0}
    avg_chars = total_chars / total_prompts
    avg_tokens = (total_tokens / total_prompts) if total_prompts else 0.0
    return {'prompts': total_prompts, 'avg_chars': avg_chars, 'tokens_est': int(total_tokens), 'avg_tokens': avg_tokens}


def _load_ood_panel(panel_cfg: dict) -> Optional[dict]:
    if not panel_cfg or not panel_cfg.get('enabled'):
        return None
    resource = panel_cfg.get('resource')
    if not resource:
        print("⚠️ OOD panel enabled but no resource path provided.")
        return None
    challenges_path = Path(resource)
    if challenges_path.is_dir():
        challenges_path = challenges_path / 'challenges.json'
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
    target_inf = int(panel_cfg.get('target_inference', 20))
    return {
        'data_path': str(challenges_path),
        'tasks': panel_tasks,
        'keys': list(panel_tasks.keys()),
        'target_inference': target_inf,
    }


def _run_scaling_inference_phase(
    phase_name: str,
    model_path: str,
    current_model_settings: dict,
    all_task_data: dict,
    task_keys_for_submission: list[str],
    active_task_keys: list[str],
    scaling_collector: Optional[ScalingMetricsCollector],
    run_logger: RunLogger,
    repo_state: dict,
    device_summary: dict,
    world_size: int,
    *,
    airv_enabled: bool,
    extra_metrics: Optional[Dict[str, Any]] = None,
    ttft_task_rows: Optional[List[Dict[str, Any]]] = None,
    ood_panel_info: Optional[dict] = None,
) -> None:
    if scaling_collector is None:
        return
    phase_context = PhaseContext(
        run_logger.run_id,
        phase_name,
        {
            'model_name': os.path.basename(model_path),
            'scaling_enabled': True,
        },
        time_start=time.time(),
    )
    scaling_collector.start_phase(phase_context)
    phase_start = phase_context.time_start
    try:
        data_for_keys = {k: all_task_data[k] for k in active_task_keys if k in all_task_data}
        if not data_for_keys:
            raise RuntimeError('No active tasks available for scaling phase')

        def _S(name, section=None, default=None):
            return _get_setting(current_model_settings, model_path, name, section, default)

        target_inf = _S('target_total_inference_items', 'inference', 0)
        max_in = _S('max_input_length', 'general', 2048)
        max_tg = _S('max_target_length', 'general', 512)
        scaling_cfg = _S('augmentation_scaling', 'training', {}) or {}
        aug_limits = {
            'max_ttt_augs_per_task': 0,
            'max_inference_augs_per_task': scaling_cfg.get('max_inference_augs_per_task', 50),
        }
        _ttt_unused, inf_data, ds_stats = make_datasets(
            data_for_keys,
            list(data_for_keys.keys()),
            0,
            target_inf,
            max_in,
            max_tg,
            model_path,
            airv_enabled_for_model=airv_enabled,
            augmentation_limits=aug_limits,
            filter_tokens_early=_S('filter_tokens_early', 'general', True),
            enable_token_filtering=_S('enable_token_filtering', 'general', True),
        )
        inf_payload = {k: v for k, v in inf_data.items() if v.get('tasks')}
        if not inf_payload:
            raise RuntimeError('No inference payload generated for scaling phase')
        inf_settings = build_inference_settings(current_model_settings, model_path, airv_enabled)
        raw_pred = predict_distributed(model_path, inf_payload, list(inf_payload.keys()), inf_settings)
        tmp_per_run = {0: {}}
        tmp_per_model = {0: {k: [] for k in task_keys_for_submission}}
        tmp_aggregated = {k: [] for k in task_keys_for_submission}
        counters = {'total_raw': 0, 'total_parsed': 0, 'total_valid': 0, 'empty_samples': 0, 'max_empty_samples': 5}
        postprocess_predictions(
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
                'total_model_outputs': counters['total_raw'],
                'unparseable_outputs': counters['total_raw'] - counters['total_parsed'],
                'phase': phase_name,
                'augmentation_stats': ds_stats,
            }
            scoring = score_if_solutions_available(
                submission_path,
                DATA_PATH,
                list(data_for_keys.keys()),
                run_aug_meta,
                run_logger.run_data,
                tmp_aggregated,
                skip_visuals=True,
            )
        overall = scoring.get('overall_stats', {}) if scoring else {}
        solved = None
        total_tasks = None
        top2 = None
        top1 = None
        if overall:
            top2 = overall.get('overall_top2_score')
            top1 = overall.get('overall_top1_score')
            total_tasks = overall.get('total_tasks')
            task_res = scoring.get('task_results', []) if scoring else []
            solved = sum(1 for t in task_res if t.get('task_score', 0) > 0)
        devices_per_host = device_summary.get('devices_per_host')
        host_count = None
        try:
            if devices_per_host and devices_per_host > 0:
                host_count = max(1, world_size // devices_per_host)
        except Exception:
            host_count = None
        metrics_row = {
            'time_start': phase_start,
            'time_end': time.time(),
            'commit_sha': repo_state.get('commit_sha'),
            'git_branch': repo_state.get('git_branch'),
            'git_dirty': repo_state.get('git_dirty'),
            'host_count': host_count,
            'devices_per_host': devices_per_host,
            'world_size': world_size,
            'device_type': device_summary.get('device_type'),
            'vram_gb': device_summary.get('vram_gb'),
            'driver_version': device_summary.get('driver_version'),
            'cuda_rocm_xla_version': device_summary.get('cuda_rocm_xla_version'),
            'scaling_enabled': True,
            'scaling_phases': phase_name,
            'model_name': os.path.basename(model_path),
            'airv_enabled': airv_enabled,
            'items_solved': solved,
            'items_scored': total_tasks,
            'items_failed': (total_tasks - solved) if (total_tasks is not None and solved is not None) else None,
            'top1_pass': top1,
            'top2_pass': top2,
            'beam_size': _S('num_beams', 'inference', 1),
            'temperature': _S('temperature', 'inference', None),
            'top_p': _S('top_p', 'inference', None),
            'dataset_mixture_json': json.dumps({}),
            'delta_vs_prev_phase_json': json.dumps({}),
            'determinism_flags_json': json.dumps({'beam_size': _S('num_beams', 'inference', 1)}),
            'shape_metadata_json': json.dumps({'model_type': _S('model_type', 'general', 'seq2seq')}),
            'precision_metadata_json': json.dumps({
                'use_bf16': _S('use_bf16', 'training', False),
                'use_fp16': _S('use_fp16', 'training', False),
            }),
        }
        if inference_stats:
            if metrics_row.get('tokens_total') is None:
                metrics_row['tokens_total'] = inference_stats.get('tokens_est')
            metrics_row.setdefault('seq_len_effective_mean', inference_stats.get('avg_chars'))
            if metrics_row.get('time_end') and metrics_row.get('time_start'):
                duration = metrics_row['time_end'] - metrics_row['time_start'] or 1e-6
                metrics_row.setdefault('throughput_tokens_per_s', (inference_stats.get('tokens_est') or 0) / duration)
                metrics_row.setdefault('examples_per_s', (inference_stats.get('prompts') or 0) / duration)
            metrics_row.setdefault('global_batch_size_effective', inference_stats.get('prompts'))
        if ood_panel_info:
            ood_metrics = _evaluate_ood_panel(
                phase_name,
                model_path,
                current_model_settings,
                ood_panel_info,
                airv_enabled=airv_enabled,
                baseline_score=top2,
            )
            if ood_metrics:
                if 'ood_panel_loss' in ood_metrics and ood_metrics['ood_panel_loss'] is not None:
                    metrics_row['ood_panel_loss'] = ood_metrics['ood_panel_loss']
                if 'ood_offset_vs_indist' in ood_metrics and ood_metrics['ood_offset_vs_indist'] is not None:
                    metrics_row['ood_offset_vs_indist'] = ood_metrics['ood_offset_vs_indist']
        else:
            ood_metrics = {}
        if extra_metrics:
            for key, value in extra_metrics.items():
                if key in SCALING_CSV_COLUMNS and value is not None:
                    metrics_row[key] = value
        summary_payload = {
            'run_id': run_logger.run_id,
            'phase': phase_name,
            'model': os.path.basename(model_path),
            'items_solved': solved,
            'items_scored': total_tasks,
            'score_top2': top2,
            'duration_s': time.time() - phase_start,
            'ood_panel_loss': ood_metrics.get('ood_panel_loss') if ood_metrics else None,
        }
        scaling_collector.finalize_phase(metrics_row, summary=summary_payload, ttft_tasks=ttft_task_rows)

    except Exception as exc:
        metrics_row = {
            'time_start': phase_start,
            'time_end': time.time(),
            'commit_sha': repo_state.get('commit_sha'),
            'git_branch': repo_state.get('git_branch'),
            'git_dirty': repo_state.get('git_dirty'),
            'scaling_enabled': True,
            'scaling_phases': phase_name,
            'model_name': os.path.basename(model_path),
            'delta_vs_prev_phase_json': json.dumps({'error': str(exc)}),
        }
        summary_payload = {
            'run_id': run_logger.run_id,
            'phase': phase_name,
            'model': os.path.basename(model_path),
            'status': 'error',
            'message': str(exc),
        }
        scaling_collector.finalize_phase(metrics_row, summary=summary_payload)
        print(f"⚠️ Scaling phase '{phase_name}' failed: {exc}")


def _evaluate_ood_panel(
    phase_name: str,
    model_path: str,
    current_model_settings: dict,
    ood_panel_info: dict,
    *,
    airv_enabled: bool,
    baseline_score: Optional[float],
) -> Dict[str, Any]:
    try:
        panel_tasks = ood_panel_info.get('tasks') or {}
        panel_keys = ood_panel_info.get('keys') or []
        if not panel_tasks or not panel_keys:
            return {}

        def _S(name, section=None, default=None):
            return _get_setting(current_model_settings, model_path, name, section, default)

        target_inf = int(ood_panel_info.get('target_inference', 20) or 20)
        max_in = _S('max_input_length', 'general', 2048)
        max_tg = _S('max_target_length', 'general', 512)
        scaling_cfg = _S('augmentation_scaling', 'training', {}) or {}
        aug_limits = {
            'max_ttt_augs_per_task': 0,
            'max_inference_augs_per_task': scaling_cfg.get('max_inference_augs_per_task', target_inf),
        }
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
            augmentation_limits=aug_limits,
            filter_tokens_early=_S('filter_tokens_early', 'general', True),
            enable_token_filtering=_S('enable_token_filtering', 'general', True),
        )
        inf_payload = {k: v for k, v in inf_data.items() if v.get('tasks')}
        if not inf_payload:
            return {}
        inf_settings = build_inference_settings(current_model_settings, model_path, airv_enabled)
        raw_pred = predict_distributed(model_path, inf_payload, list(inf_payload.keys()), inf_settings)
        tmp_per_run = {0: {}}
        tmp_per_model = {0: {k: [] for k in panel_subset.keys()}}
        tmp_aggregated = {k: [] for k in panel_subset.keys()}
        counters = {'total_raw': 0, 'total_parsed': 0, 'total_valid': 0}
        postprocess_predictions(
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
            ood_submission = tmpdir / 'submission.json'
            make_submission(tmp_aggregated, list(panel_subset.keys()), str(ood_submission))
            scoring = score_if_solutions_available(
                str(ood_submission),
                ood_panel_info['data_path'],
                list(panel_subset.keys()),
                {'phase': f"ood_{phase_name}"},
                None,
                tmp_aggregated,
                skip_visuals=True,
            )
        finally:
            try:
                shutil.rmtree(tmpdir)
            except Exception:
                pass
        if not scoring:
            return {}
        overall = scoring.get('overall_stats') or {}
        top2 = overall.get('overall_top2_score')
        if top2 is None:
            return {}
        panel_loss = 1.0 - float(top2)
        offset = None if baseline_score is None else (float(baseline_score) - float(top2))
        return {
            'ood_panel_loss': panel_loss,
            'ood_offset_vs_indist': offset,
            'summary': {'ood_panel_score': top2},
        }
    except Exception as exc:
        print(f"⚠️ OOD panel evaluation for '{phase_name}' failed: {exc}")
        return {}

def _build_ttft_task_rows(ttt_items: Optional[List[dict]], metrics: Optional[Dict[str, Any]]):
    if not ttt_items or not metrics:
        return []
    counts: Dict[str, int] = {}
    for item in ttt_items:
        key = item.get('task_key') or item.get('task_id') or item.get('task') or 'unknown'
        counts[key] = counts.get(key, 0) + 1
    rows = []
    for task_id, count in counts.items():
        rows.append({
            'task_id': task_id,
            'ttft_steps': metrics.get('ttft_steps'),
            'ttft_tokens': metrics.get('ttft_tokens'),
            'ttft_time_s': metrics.get('ttft_time_s'),
            'train_loss_first': metrics.get('train_loss_first'),
            'train_loss_last': metrics.get('loss_train_final'),
            'early_stop': False,
            'items_solved_after_ttft': None,
            'airv_vote_entropy_after_ttft': None,
            'ttft_dataset_examples': count,
            'ttft_dataset_unique_tokens': None,
        })
    return rows



def _apply_pretraining_step_budget(args: dict, dataset_len: int, explicit_steps: Optional[int]) -> int:
    """Populate args['max_steps'] with either explicit or auto-calculated value."""
    if explicit_steps and explicit_steps > 0:
        args['max_steps'] = int(explicit_steps)
        return int(explicit_steps)

    if dataset_len <= 0:
        return 0

    per_device = int(args.get('per_device_train_batch_size', 1) or 1)
    grad_accum = int(args.get('gradient_accumulation_steps', 1) or 1)
    global_batch = _estimate_global_batch(per_device, grad_accum)
    auto_steps = max(1, math.ceil(dataset_len / global_batch))
    args['max_steps'] = auto_steps
    return auto_steps
def _resolve_scalar(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value

def _get_setting(model_settings: dict, model_path: str, name: str, section: str | None = None, default=None):
    if section and section in model_settings and name in model_settings[section]:
        return _resolve_scalar(model_settings[section][name])
    if name in model_settings:
        return _resolve_scalar(model_settings[name])
    return _resolve_scalar(get_nested_setting(name, section, default, model_path))

def _select_mask_token_str(tokenizer) -> str:
    """Pick a single-token mask string for the given tokenizer when possible.
    Preference order: tokenizer.mask_token, '<mask>', '<extra_id_0>', else '[MASK]'.
    """
    try:
        if hasattr(tokenizer, 'mask_token') and tokenizer.mask_token:
            return str(tokenizer.mask_token)
        vocab = {}
        try:
            vocab = tokenizer.get_vocab() or {}
        except Exception:
            vocab = {}
        if '<mask>' in vocab:
            return '<mask>'
        if '<extra_id_0>' in vocab:
            return '<extra_id_0>'
    except Exception:
        pass
    return '[MASK]'

def _mask_answer_text(
    ans: str,
    frac: float,
    add_confidence_masks: bool = False,
    *,
    tokenizer=None,
    mask_token_str: str | None = None,
) -> str:
    """Mask approximately `frac` of tokens in the answer.

    - If `tokenizer` is provided, perform tokenizer-aware masking using offsets to replace
      individual subword tokens with a single mask token string.
    - Otherwise, fall back to whitespace-token masking (historical behavior).
    """
    try:
        if not isinstance(ans, str):
            ans = str(ans)
        core = ans.strip()
        if core.endswith('.'):
            core = core[:-1].rstrip()

        # Tokenizer-aware masking
        if tokenizer is not None:
            try:
                enc = tokenizer(
                    core,
                    return_offsets_mapping=True,
                    add_special_tokens=False,
                )
                offsets = enc.get('offset_mapping') or []
                ids = enc.get('input_ids') or []
                if not offsets or not ids:
                    raise ValueError('No offsets/ids from tokenizer')

                # Build candidate token indices: non-empty spans that cover non-space chars
                cand = []
                for i, (a, b) in enumerate(offsets):
                    if b <= a:
                        continue
                    span = core[a:b]
                    if span.strip() == '':  # skip pure whitespace
                        continue
                    cand.append((i, a, b))

                if not cand:
                    return mask_token_str or '[MASK]'

                import random as _rnd
                n = len(cand)
                k = max(1, int(round(float(frac) * n)))
                sel = set(_rnd.sample(range(n), k=k if k < n else n))

                # Build masked string by replacing selected spans (right-to-left to keep indices stable)
                mstr = mask_token_str or _select_mask_token_str(tokenizer)
                s = core
                for idx in sorted(sel, reverse=True):
                    _, a, b = cand[idx]
                    s = s[:a] + mstr + s[b:]
                return s
            except Exception:
                # Fallback to whitespace masking if tokenizer path fails
                pass

        # Whitespace-token masking (row-level for ARC answer strings)
        toks = [t for t in core.split(' ') if t != '']
        if not toks:
            return mask_token_str or '[MASK]'
        import random as _rnd
        n = len(toks)
        k = max(1, int(round(float(frac) * n)))
        idxs = set(_rnd.sample(range(n), k=k if k < n else n))
        mstr = mask_token_str or '[MASK]'
        out = []
        for i, t in enumerate(toks):
            if i in idxs:
                out.append(mstr)
            else:
                out.append(t)
        return ' '.join(out)
    except Exception:
        return mask_token_str or '[MASK]'

def apply_refine_training(ttt_items, model_path_for_config: str):
    """Transform a fraction of TTT items into refine training pairs.
    - Respects training.refine settings from MODEL_SETTINGS
    - Skips when TPU is enabled
    - Returns a new list of items in the same schema as input
    """
    try:
        if USE_FLAX:
            # Explicitly skip refine implementation for Flax (TPU/GPU), as requested
            return ttt_items

        settings = MODEL_SETTINGS.get(model_path_for_config, {})
        refine_cfg = (settings.get('training', {}) or {}).get('refine', {}) or {}
        if not refine_cfg.get('enabled', False):
            return ttt_items

        import random as _rnd
        import re as _re

        train_prob = float(refine_cfg.get('train_prob', 0.0) or 0.0)
        mask_start = float(refine_cfg.get('mask_frac_start', 0.5))
        mask_end = float(refine_cfg.get('mask_frac_end', 0.1))
        mask_mode = str(refine_cfg.get('mask_mode', 'random_uniform') or 'random_uniform')
        arc_only = bool(refine_cfg.get('arc_only', True))
        add_conf = bool(refine_cfg.get('add_confidence_masks', False))

        # Mode-B settings
        mode_b_enable = bool(refine_cfg.get('mode_b_enable', False))
        mode_b_fraction = float(refine_cfg.get('mode_b_fraction', 0.0))
        mode_b_init = str(refine_cfg.get('mode_b_init', 'mixed') or 'mixed')
        mode_b_corrupt_min = float(refine_cfg.get('mode_b_random_corrupt_min', 0.3))
        mode_b_corrupt_max = float(refine_cfg.get('mode_b_random_corrupt_max', 0.7))
        mode_b_zero_prob = float(refine_cfg.get('mode_b_zero_start_prob', 0.05))
        if mode_b_corrupt_min > mode_b_corrupt_max:
            mode_b_corrupt_min, mode_b_corrupt_max = mode_b_corrupt_max, mode_b_corrupt_min

        # Independent prompt masking
        prompt_mask_enable = bool(refine_cfg.get('prompt_mask_enable', False))
        pm_start = float(refine_cfg.get('prompt_mask_frac_start', 0.0))
        pm_end = float(refine_cfg.get('prompt_mask_frac_end', 0.0))
        pm_mode = str(refine_cfg.get('prompt_mask_mode', 'random_uniform') or 'random_uniform')
        pm_guard_digits = bool(refine_cfg.get('prompt_mask_guard_digits', True))
        pm_guard_pattern = str(refine_cfg.get('prompt_mask_marker_guard', '') or '')

        if mask_start < mask_end:
            mask_start, mask_end = mask_end, mask_start
        if pm_start < pm_end:
            pm_start, pm_end = pm_end, pm_start

        refine_frac = max(0.0, min(1.0, train_prob))
        if refine_frac <= 0.0:
            return ttt_items

        # Normalize item schema: dict with prompt/target
        as_dict = isinstance(ttt_items, list) and ttt_items and isinstance(ttt_items[0], dict)
        items = ttt_items[:] if ttt_items else []

        cand_idxs = []
        for i, it in enumerate(items):
            prompt_val = it.get('prompt', '') if as_dict else (
                it[0] if (isinstance(it, (list, tuple)) and len(it) >= 1) else ''
            )
            if not arc_only or (isinstance(prompt_val, str) and prompt_val.strip().startswith('solve:')):
                cand_idxs.append(i)

        if not cand_idxs:
            return ttt_items

        num_refine = max(1, int(round(refine_frac * len(items))))
        num_refine = min(num_refine, len(cand_idxs))
        refine_idxs = set(_rnd.sample(cand_idxs, k=num_refine))

        # Try to load tokenizer for tokenizer-aware masking
        tok = None
        mask_tok_str = None
        try:
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(model_path_for_config)
            mask_tok_str = _select_mask_token_str(tok)
        except Exception:
            tok = None
            mask_tok_str = None

        mask_token_for_prompt = mask_tok_str or '[MASK]'
        try:
            marker_guard_re = _re.compile(pm_guard_pattern) if pm_guard_pattern else None
        except Exception:
            marker_guard_re = None

        def _mask_prompt_text_local(prompt_text: str, frac: float) -> str:
            if not prompt_text or frac <= 0.0:
                return prompt_text
            tokens = prompt_text.split()
            if not tokens:
                return prompt_text

            def _guard(tok_text: str) -> bool:
                if marker_guard_re and marker_guard_re.match(tok_text):
                    return True
                if pm_guard_digits and tok_text.isdigit():
                    return True
                return False

            maskable = [i for i, tok_text in enumerate(tokens) if not _guard(tok_text)]
            if not maskable:
                return prompt_text

            if pm_mode == 'cosine':
                # cosine anneal between pm_start and pm_end (single-sample, so treat frac as direct sample)
                frac = (pm_start + pm_end) / 2.0 if pm_start or pm_end else frac
            elif pm_mode == 'anneal':
                frac = (pm_start + pm_end) / 2.0 if pm_start or pm_end else frac

            k = max(1, int(round(min(1.0, max(0.0, frac)) * len(maskable))))
            chosen = set(_rnd.sample(maskable, k=min(k, len(maskable))))
            for idx in chosen:
                tokens[idx] = mask_token_for_prompt
            return ' '.join(tokens)

        new_items = []
        for i, it in enumerate(items):
            if i not in refine_idxs:
                new_items.append(it)
                continue

            if as_dict:
                prompt = it.get('prompt', '')
                target = it.get('target') or it.get('correct_answer') or ''
            else:
                prompt = it[0] if (isinstance(it, (list, tuple)) and len(it) >= 1) else ''
                target = it[1] if (isinstance(it, (list, tuple)) and len(it) >= 2) else ''

            if prompt_mask_enable:
                if pm_mode == 'cosine':
                    pm_frac = (pm_start + pm_end) / 2.0
                elif pm_mode == 'anneal':
                    pm_frac = (pm_start + pm_end) / 2.0
                else:
                    pm_frac = _rnd.uniform(pm_end, pm_start) if pm_start > 0 else pm_end
                prompt = _mask_prompt_text_local(prompt, pm_frac)

            is_arc_prompt = isinstance(prompt, str) and prompt.strip().startswith('solve:')
            use_mode_b = False
            grid_state_prompt = None

            if mode_b_enable and is_arc_prompt:
                mode_b_sample = mode_b_fraction if 0.0 <= mode_b_fraction <= 1.0 else 0.0
                if _rnd.random() < mode_b_sample:
                    task = prompt_to_arc_task(prompt, target)
                    if task and task.get('test'):
                        g_true = task['test'][0]['output']
                        g_in = task['test'][0]['input']
                        if is_grid(g_true) and is_grid(g_in):
                            h, w = len(g_true), len(g_true[0])
                            mode_choice = mode_b_init
                            if mode_choice == 'mixed':
                                mode_choice = 'from_test_input' if _rnd.random() < 0.5 else 'random'

                            if _rnd.random() < max(0.0, min(1.0, mode_b_zero_prob)):
                                candidate_grid = [[0] * w for _ in range(h)]
                            elif mode_choice == 'from_test_input':
                                candidate_grid = resize_grid(g_in, h, w)
                            elif mode_choice == 'random':
                                p = _rnd.uniform(mode_b_corrupt_min, mode_b_corrupt_max)
                                candidate_grid = scramble_grid_cells(g_true, p)
                            elif mode_choice == 'zeros':
                                candidate_grid = [[0] * w for _ in range(h)]
                            else:
                                # fallback: treat mixed/random as combination
                                if _rnd.random() < 0.5:
                                    candidate_grid = resize_grid(g_in, h, w)
                                else:
                                    p = _rnd.uniform(mode_b_corrupt_min, mode_b_corrupt_max)
                                    candidate_grid = scramble_grid_cells(g_true, p)

                            grid_state = grid_to_string(candidate_grid)
                            if grid_state:
                                grid_state_prompt = build_grid_state_refine_prompt(prompt, grid_state, h, w)
                                use_mode_b = True

            if not use_mode_b:
                if mask_mode == 'cosine':
                    mask_frac = (mask_start + mask_end) / 2.0
                elif mask_mode == 'anneal':
                    mask_frac = (mask_start + mask_end) / 2.0
                else:
                    mask_frac = _rnd.uniform(float(mask_end), float(mask_start)) if mask_start > 0 else float(mask_end)

                draft = _mask_answer_text(
                    target,
                    mask_frac,
                    add_confidence_masks=add_conf,
                    tokenizer=tok,
                    mask_token_str=mask_tok_str,
                )
                refine_prompt = build_refine_prompt(prompt, draft)
            else:
                refine_prompt = grid_state_prompt or prompt

            if as_dict:
                ne = dict(it)
                ne['prompt'] = refine_prompt
                new_items.append(ne)
            else:
                new_items.append((refine_prompt, target))

        return new_items
    except Exception as _e:
        if globals().get('DEBUG_MODE') or globals().get('VERBOSE_LOGGING'):
            traceback.print_exc()
        print(f"[Refine] Warning: refine training transformation failed: {_e}", file=sys.stderr)
        return ttt_items
def _apply_persistent_overrides(is_kaggle: bool):
    cfg_file = '/kaggle/working/notebook_config.json' if is_kaggle else 'notebook_config.json'
    if os.path.exists(cfg_file):
        try:
            with open(cfg_file, 'r') as f:
                persistent = json.load(f)
            if 'DATA_PATH' in persistent:
                config.DATA_PATH = persistent['DATA_PATH']
                print(f"📁 Applied persistent DATA_PATH: {persistent['DATA_PATH']}")
        except Exception as e:
            print(f"⚠️ Failed to load persistent config: {e}")
    if os.getenv('ARC_DATA_PATH'):
        config.DATA_PATH = os.getenv('ARC_DATA_PATH')
        print(f"🌍 Applied environment DATA_PATH: {os.getenv('ARC_DATA_PATH')}")
    mp_env = os.getenv('MODEL_PATHS')
    if mp_env:
        try:
            mps = json.loads(mp_env) if mp_env.strip().startswith('[') else [p.strip() for p in mp_env.split(',') if p.strip()]
            if mps:
                config.MODEL_PATHS[:] = mps
                print(f"🌍 Applied environment MODEL_PATHS: {config.MODEL_PATHS}")
        except Exception as e:
            print(f"⚠️ Failed to parse MODEL_PATHS env var: {e}")
def _enable_test_mode_and_overrides(reason: str):
    TEST_MODE = True
    for mpath in MODEL_SETTINGS:
        if 'training' in MODEL_SETTINGS[mpath]:
            tr = MODEL_SETTINGS[mpath]['training']
            tr['target_total_ttt_items'] = TEST_MODE_TTT_ITEMS
            if 'augmentation_scaling' in tr and 'low_item_threshold' not in tr['augmentation_scaling']:
                tr['augmentation_scaling']['low_item_threshold'] = 2
        if 'inference' in MODEL_SETTINGS[mpath]:
            MODEL_SETTINGS[mpath]['inference']['target_total_inference_items'] = TEST_MODE_INFERENCE_ITEMS
    config.DATA_PATH = config.get_data_path()
    print(f"🧪 TEST_MODE enabled ({reason})")
def _maybe_enable_test_mode_via_env_or_taskid():
    env_flag = os.getenv('TEST_MODE')
    if env_flag is not None:
        if env_flag.strip().lower() in ('true', '1', 'yes', 't', 'y'):
            _enable_test_mode_and_overrides("env var")
        return
    detect_id_flag = os.getenv('DETECT_TEST_MODE_ID')
    if detect_id_flag is not None and detect_id_flag.strip().lower() in ('false', '0', 'no', 'f', 'n'):
        return
    try:
        with open(DATA_PATH, 'r') as f:
            ch = json.load(f)
        if '00576224' in ch:
            _enable_test_mode_and_overrides("found task 00576224 in challenges file")
    except Exception as e:
        print(f"Warning: Could not check for task ID 00576224: {e}")
# ======================================================================================
# TTT/TTRL dataset helpers
# ======================================================================================
def ttt_items_to_df(ttt_items):
    if not ttt_items:
        return None
    if isinstance(ttt_items[0], dict):
        df = pd.DataFrame({
            'prompt': [it.get('prompt', '') for it in ttt_items],
            'correct_answer': [it.get('target', '') for it in ttt_items],
            'task_id': [it.get('task_key', 'unknown') for it in ttt_items]
        })
    elif isinstance(ttt_items[0], tuple):
        df = pd.DataFrame({
            'prompt': [it[0] for it in ttt_items],
            'correct_answer': [it[1] for it in ttt_items],
            'task_id': ['legacy_format'] * len(ttt_items)
        })
    else:
        print(f"❌ Unknown TTT items format: {type(ttt_items[0])}")
        return None
    return df
def ensure_task_ids(df, model_path_for_config: str, expected_tasks_hint: int | None = None):
    if df is None or df.empty:
        return df
    if 'task_id' in df.columns and df['task_id'].notna().any():
        return df
    test_mode = TEST_MODE or os.getenv('TEST_MODE', '').lower() in ('true', '1', 'yes')
    n = len(df)
    if test_mode:
        ttrl_cfg = get_ttrl_config(model_path_for_config) or {}
        beam = ttrl_cfg.get('beam_search', {})
        sp = beam.get('samples_per_task')
        exp_tasks = expected_tasks_hint or TEST_MODE_NUM_TASKS
        if isinstance(sp, int) and sp > 0:
            spp = sp
            target_rows = exp_tasks * spp
            if n > target_rows:
                df = df.head(target_rows)
                n = len(df)
        else:
            exp_items = min(n, TEST_MODE_TTT_ITEMS)
            spp = max(1, exp_items // max(1, exp_tasks))
    else:
        if n <= 1000:
            spp = max(1, n // 20)
        elif n <= 10000:
            spp = 50
        else:
            spp = 100
    df = df.copy()
    df['task_id'] = (pd.RangeIndex(len(df)) // max(1, spp)).map(lambda x: f"task_{x:04d}")
    return df
def save_ttrl_artifacts(df, work_dir: str, model_basename: str, tag: str):
    os.makedirs(work_dir, exist_ok=True)
    csv_path = os.path.join(work_dir, "ttrl_training_data.csv")
    repo_root = Path(__file__).resolve().parents[1].parent
    inspect_dir = os.path.join(str(repo_root), "ttrl_datasets")
    os.makedirs(inspect_dir, exist_ok=True)
    ts = _now_stamp()
    inspect_csv = os.path.join(inspect_dir, f"ttrl_input_{model_basename}_{tag}_{ts}.csv")
    df.to_csv(csv_path, index=False)
    df.to_csv(inspect_csv, index=False)
    print(f" 📁 TTRL CSV ready: {csv_path} | 🔎 Inspect copy: {inspect_csv}")
    if 'incorrect_answer' in df.columns and df['incorrect_answer'].notna().any():
        sys.path.insert(0, str(repo_root))
        from generate_ttrl_inspection import create_ttrl_inspection_report  # type: ignore
        html_path = os.path.join(inspect_dir, f"ttrl_inspection_{model_basename}_{tag}_{ts}.html")
        create_ttrl_inspection_report(df, html_path, f"{model_basename}_{tag}")
        print(f" 📊 Visual inspection report: {html_path}")
    else:
        print(" 🔎 Skipping HTML report (no incorrect answers).")
    return csv_path
def run_ttrl(model_path_for_config: str, ttt_weights_path: str, df, work_dir: str) -> str | None:
    before = len(df)
    df = df.dropna(subset=['correct_answer']).drop_duplicates(subset=['prompt', 'correct_answer'])
    after = len(df)
    if after < before:
        print(f" Dedup/NaN cleanup: {before} -> {after} rows")
    mbase = os.path.basename(model_path_for_config)
    csv_path = save_ttrl_artifacts(df, work_dir, mbase, tag="ttrl")
    result = run_ttrl_for_model(
        model_path=model_path_for_config,
        ttt_model_path=ttt_weights_path,
        training_dataset_path=csv_path,
        work_dir=work_dir
    )
    if result:
        print(f" ✅ TTRL completed: {result}")
        return result
    print(" ⚠️ TTRL failed or skipped.")
    return None
# ======================================================================================
# Inference + post-processing helpers
# ======================================================================================
def build_inference_settings(model_settings: dict, model_path: str, airv_enabled: bool) -> dict:
    s = {}
    for k in ['eval_batch_size', 'num_beams', 'num_return_sequences', 'top_k', 'top_p', 'temperature', 'max_generation_length', 'use_mixed_precision_inference', 'use_diverse_beam_search', 'diverse_num_groups', 'diverse_penalty']:
        v = _get_setting(model_settings, model_path, k, 'inference')
        if v is not None:
            s[k] = v
    max_input_len = _get_setting(model_settings, model_path, 'max_input_length', 'general')
    if max_input_len is not None:
        s['max_input_length'] = max_input_len
    s.update({
        'use_torch_compile': _get_setting(model_settings, model_path, 'use_torch_compile', 'training', False),
        'expand_factor': EXPAND_FACTOR if airv_enabled else 0.0,
        'prune_factor': PRUNE_FACTOR if airv_enabled else 0.0,
        'filter_tokens_early': _get_setting(model_settings, model_path, 'filter_tokens_early', 'general', True),
    })
    for key in [
        'preview_interval_batches',
        'preview_max_samples',
        'preview_include_prompt_snippet',
        'preview_show_terminal_grid',
        'preview_snippet_chars',
        'preview_prompt_chars',
        'preview_all_ranks',
    ]:
        val = _get_setting(model_settings, model_path, key, 'inference')
        if val is not None:
            s[key] = val
    # Refine inference controls: merge training.refine with inference.refine.during overrides
    try:
        tr_refine = (model_settings.get('training', {}) or {}).get('refine', {}) or {}
        inf_block = (model_settings.get('inference', {}) or {}).get('refine', {}) or {}
        if isinstance(inf_block, dict) and 'during' in inf_block:
            during_cfg = inf_block.get('during') or {}
        else:
            during_cfg = inf_block if isinstance(inf_block, dict) else {}
        ref_cfg = {}
        if isinstance(tr_refine, dict):
            ref_cfg.update(tr_refine)
        if isinstance(during_cfg, dict):
            ref_cfg.update(during_cfg)
        if ref_cfg:
            enabled_val = ref_cfg.get('enabled')
            if enabled_val is None and 'refine_during_inference' in ref_cfg:
                enabled_val = ref_cfg.get('refine_during_inference')
            if enabled_val is not None:
                s['use_refine_predict'] = bool(enabled_val)
            if 'iterative_steps' in ref_cfg:
                s['refine_steps'] = int(ref_cfg.get('iterative_steps', 2))
            refine_key_map = {
                'num_beams': 'refine_num_beams',
                'temperature': 'refine_temperature',
                'top_k': 'refine_top_k',
                'top_p': 'refine_top_p',
                'max_generation_length': 'refine_max_generation_length',
                'max_input_length': 'refine_max_input_length',
                'use_mixed_precision': 'refine_use_mixed_precision',
                'max_length': 'refine_max_length',
                'stop_if_stable_for': 'refine_stop_if_stable_for',
                'mode_b_init_at_inference': 'refine_mode_b_init',
                'mode_b_enable': 'refine_mode_b_enable',
            }
            for src_key, dest_key in refine_key_map.items():
                if src_key in ref_cfg and ref_cfg[src_key] is not None:
                    s[dest_key] = ref_cfg[src_key]
    except Exception:
        pass
    if s.get('num_return_sequences', 1) > s.get('num_beams', 1):
        s['num_return_sequences'] = s.get('num_beams', 1)
    return s

# ------------------------------
# Refine-after-vote enhancement
# ------------------------------
def resolve_refine_model_path(rfv_settings: dict, default_model_path: str) -> str:
    """Select which model path to use for refine-after-vote.
    Preference order:
      1) rfv_settings['model_path'] if provided and not 'reload'
      2) RELOAD_PATH if it appears to contain a saved model
      3) default_model_path
    """
    # 1) explicit
    mp = (rfv_settings or {}).get('model_path')
    if isinstance(mp, str) and mp.strip() and mp.strip().lower() != 'reload':
        return mp
    # 2) try reload
    try:
        if _directory_has_model_weights(RELOAD_PATH):
            return RELOAD_PATH
    except Exception:
        pass
    # 3) fallback
    return default_model_path


def select_refine_after_vote_source(model_paths: list[str], model_settings: dict[str, dict]) -> tuple[Optional[str], dict]:
    """Pick which model config should drive refine-after-vote.

    We prefer the first declared model whose refine_after_vote block is enabled so
    notebooks can dedicate a later model purely for refinement. Falls back to the
    first model path so legacy single-model runs behave the same.
    """
    for path in model_paths or []:
        cfg = (model_settings.get(path, {}) or {})
        inf_block = (cfg.get('inference', {}) or {})
        refine_block = (inf_block.get('refine', {}) or {})
        if isinstance(refine_block, dict) and 'after_vote' in refine_block:
            rfv = refine_block.get('after_vote') or {}
        else:
            rfv = (inf_block.get('refine_after_vote', {}) or {})
        if rfv.get('enabled'):
            return path, rfv
    if model_paths:
        default_path = model_paths[0]
        cfg = (model_settings.get(default_path, {}) or {})
        inf_block = (cfg.get('inference', {}) or {})
        refine_block = (inf_block.get('refine', {}) or {})
        if isinstance(refine_block, dict) and 'after_vote' in refine_block:
            rfv = refine_block.get('after_vote') or {}
        else:
            rfv = (inf_block.get('refine_after_vote', {}) or {})
        return default_path, rfv
    return None, {}

def _grid_to_answer_text(grid) -> str:
    try:
        return f"{output_prefix(grid)}{grid_to_string(grid)}"
    except Exception:
        return ""

def refine_after_vote_enhancement(aggregated_predictions: dict, task_data: dict, model_path_for_refine: str, *, top_k: int = 1, steps: int = 2, rfv_settings: dict | None = None):
    """Optionally refine top-K voted predictions per task and append refined outputs.
    Uses the specified model_path_for_refine. Returns a summary dict with counts or None on error.
    """
    try:
        from .modules import inference_worker as iw
        model_type = config.get_model_type(model_path_for_refine)
        is_causal = (model_type == 'causal_lm')
        # Load model+tokenizer (single rank)
        refine_model_name = os.path.basename(model_path_for_refine) if model_path_for_refine else "unknown-model"
        model, tokenizer, device = iw.get_model(
            model_path_for_refine,
            rank=0,
            use_torch_compile=False,
            model_type=model_type,
            is_causal_lm=is_causal,
            tokenizer_dropout_enabled=False,
            tokenizer_dropout_rate=0.0,
            flash_attention_enabled=False,
            flash_attention_require_fp16_bf16=True,
            flash_attention_fallback_on_error=True,
            attn_implementation=None,
        )

        cfg = getattr(model, "config", None)
        if cfg is not None:
            is_causal = not bool(getattr(cfg, "is_encoder_decoder", False))
            model_type = "causal_lm" if is_causal else "seq2seq"

        # Generation knobs from model config
        ms = config.MODEL_SETTINGS.get(model_path_for_refine, {})
        inf = (ms.get('inference', {}) or {})
        use_mp = bool(inf.get('use_mixed_precision_inference', True))
        max_in = int((ms.get('general', {}) or {}).get('max_input_length', 2048) if not is_causal else (ms.get('general', {}) or {}).get('max_length', 4096))
        max_gen = int((ms.get('general', {}) or {}).get('max_generation_length', 600))
        # Allow overrides from rfv_settings
        num_beams = int((rfv_settings or {}).get('num_beams') or inf.get('num_beams', 1))
        temperature = float((rfv_settings or {}).get('temperature') or inf.get('temperature', 0.0))
        samp_top_k = (rfv_settings or {}).get('top_k_sampling')
        top_p_val = (rfv_settings or {}).get('top_p')
        if samp_top_k is None:
            samp_top_k = inf.get('top_k', None)

        # Build refine prompts for top-k voted predictions per task
        apply_masking = bool((rfv_settings or {}).get('apply_masking', False))
        # Masking schedule / Mode-B controls from overrides or fallback to training.refine
        tr_ref = (config.MODEL_SETTINGS.get(model_path_for_refine, {}).get('training', {}) or {}).get('refine', {})
        mask_start_cfg = (rfv_settings or {}).get('mask_frac_start')
        mask_end_cfg = (rfv_settings or {}).get('mask_frac_end')
        mask_start = float(mask_start_cfg if mask_start_cfg is not None else tr_ref.get('mask_frac_start', 0.5))
        mask_end = float(mask_end_cfg if mask_end_cfg is not None else tr_ref.get('mask_frac_end', 0.1))
        if mask_start < mask_end:
            mask_start, mask_end = mask_end, mask_start
        mode_b_enable = bool((rfv_settings or {}).get('mode_b_enable', tr_ref.get('mode_b_enable', False)))
        mode_b_init = str((rfv_settings or {}).get('mode_b_init') or tr_ref.get('mode_b_init_at_inference') or 'zero_shot')
        stop_if_stable_for = int((rfv_settings or {}).get('stop_if_stable_for') or tr_ref.get('stop_if_stable_for', 0))
        base_prompts, drafts, owners = [], [], []
        mode_b_states: list[Optional[str]] = []
        tasks_considered = 0
        tasks_with_candidates = 0
        total_candidates_selected = 0
        # Choose mask token string once based on loaded tokenizer
        mask_tok_str = _select_mask_token_str(tokenizer)

        for task_key, grids in aggregated_predictions.items():
            tasks_considered += 1
            if not grids:
                continue
            tasks_with_candidates += 1
            # vote counts per unique grid
            counts = {}
            for g in grids:
                if g is None:
                    continue
                counts[str(g)] = counts.get(str(g), 0) + 1
            # top-k by votes
            uniq_map = {}
            for g in grids:
                if g is not None:
                    uniq_map.setdefault(str(g), g)
            unique_grids = list(uniq_map.values())
            unique_grids.sort(key=lambda g: counts.get(str(g), 0), reverse=True)
            selected = unique_grids[: max(1, int(top_k))]
            total_candidates_selected += len(selected)
            # make base prompt from original task
            base_task = task_data.get(task_key)
            if not base_task:
                continue
            bprompt = makeprompt(base_task).rstrip() + ' '
            for g in selected:
                d = _grid_to_answer_text(g)
                if not d:
                    continue
                if apply_masking and not mode_b_enable:
                    import random as _rnd
                    frac = _rnd.uniform(float(mask_end), float(mask_start)) if mask_start > 0 else float(mask_end)
                    d = _mask_answer_text(
                        d,
                        frac,
                        add_confidence_masks=False,
                        tokenizer=tokenizer,
                        mask_token_str=mask_tok_str,
                    )
                base_prompts.append(bprompt)
                drafts.append(d)
                owners.append(task_key)
                if mode_b_enable:
                    mode_b_states.append(grid_to_string(g))
                else:
                    mode_b_states.append(None)

        if not drafts:
            print("[Refine-After-Vote] No eligible drafts located; skipping refinement stage.")
            return {
                'refined_predictions': 0,
                'affected_tasks': 0,
                'invalid_refinements': 0,
                'total_candidates': 0,
                'tasks_considered': tasks_considered,
                'tasks_with_candidates': tasks_with_candidates,
            }

        print(
            f"[Refine-After-Vote] Prepared {len(drafts)} drafts from {tasks_with_candidates} tasks "
            f"(top-{max(1, int(top_k))}, total candidates={total_candidates_selected})."
        )
        if tasks_considered and tasks_considered != tasks_with_candidates:
            skipped = tasks_considered - tasks_with_candidates
            print(f"[Refine-After-Vote] Skipped {skipped} tasks with no aggregated predictions available.")
        if apply_masking:
            print(
                f"[Refine-After-Vote] Applying masking to drafts with fraction range {mask_start:.2f}->{mask_end:.2f} "
                f"using token '{mask_tok_str}'."
            )
        if mode_b_enable:
            print(
                f"[Refine-After-Vote] Mode-B grid repair enabled (init={mode_b_init}, stable_for={stop_if_stable_for})."
            )

        # steps override from rfv_settings if provided
        steps_local = int((rfv_settings or {}).get('iterative_steps') or steps)

        print(
            f"[Refine-After-Vote] Running refinement model '{refine_model_name}' "
            f"(steps={steps_local}, beams={num_beams}, temperature={temperature}, "
            f"mixed_precision={'on' if use_mp else 'off'})."
        )
        refine_start = time.time()
        refined = iw.refine_predict_iterative_batch(
            model,
            tokenizer,
            device,
            base_prompts,
            drafts,
            steps=steps_local,
            num_beams=num_beams,
            temperature=temperature,
            top_k=samp_top_k,
            top_p=top_p_val,
            max_generation_length=max_gen,
            max_input_length=max_in,
            use_mixed_precision=use_mp,
            model_type=model_type,
            is_causal_lm=is_causal,
            max_length=(ms.get('general', {}) or {}).get('max_length', 4096),
            stop_if_stable_for=stop_if_stable_for,
            mode_b_enabled=mode_b_enable,
            mode_b_init=mode_b_init,
            mode_b_initial_states=mode_b_states if mode_b_enable else None,
        )
        print(f"[Refine-After-Vote] Refinement model completed in {time.time() - refine_start:.1f}s.")

        # Decode refined back to grids and append to aggregated predictions
        refined_count = 0
        affected_tasks: set[str] = set()
        invalid_refinements = 0
        invalid_samples: list[tuple[str, str]] = []
        for i, text in enumerate(refined):
            g = output_to_grid(text or '')
            if g is None:
                invalid_refinements += 1
                if len(invalid_samples) < 3:
                    snippet = (text or '').replace('\n', ' ')[:160].strip()
                    invalid_samples.append((owners[i], snippet))
                continue
            aggregated_predictions.setdefault(owners[i], []).append(g)
            refined_count += 1
            affected_tasks.add(owners[i])
        total_attempts = len(refined)
        if total_attempts:
            if refined_count:
                print(
                    f"[Refine-After-Vote] Accepted {refined_count}/{total_attempts} refined outputs "
                    f"across {len(affected_tasks)} tasks."
                )
            else:
                print(
                    f"[Refine-After-Vote] No refined outputs were valid (0/{total_attempts}). "
                    "Keeping original votes."
                )
        if invalid_refinements:
            print(
                f"[Refine-After-Vote] Discarded {invalid_refinements} outputs due to invalid grid format."
            )
            for task_key, snippet in invalid_samples:
                print(f"[Refine-After-Vote]   Sample invalid output for {task_key}: {snippet}")
        return {
            'refined_predictions': refined_count,
            'affected_tasks': len(affected_tasks),
            'invalid_refinements': invalid_refinements,
            'total_candidates': total_attempts,
            'tasks_considered': tasks_considered,
            'tasks_with_candidates': tasks_with_candidates,
        }
    except Exception as _e:
        print(f"[Refine-After-Vote] Skipped due to error: {_e}")
        return None
def log_empty_output_sample(task_key, aug_idx, text_idx, model_name, mp_inference, raw_text, prompt, context=""):
    print(f"\n=== EMPTY OUTPUT SAMPLE {context} === Task: {task_key} (aug {aug_idx}, text {text_idx}) | Model: {model_name} | Mixed precision: {mp_inference}\nRaw output: '{raw_text}'\nPrompt: {prompt[:500]}...\n{'=' * 60}")
def update_augmentation_stats(global_stats: dict, dataset_stats: dict):
    global_stats['total_augmentations_generated'] += dataset_stats.get('total_augmentations_generated', 0)
    global_stats['successful_augmentations'] += dataset_stats.get('successful_augmentations', 0)
    global_stats['failed_augmentations'] += dataset_stats.get('failed_augmentations', 0)
    for aug_type, tstats in dataset_stats.get('augmentation_type_breakdown', {}).items():
        ent = global_stats['augmentation_type_breakdown'].setdefault(aug_type, {'count': 0, 'success_rate': 0})
        prev_c, prev_r = ent['count'], ent['success_rate']
        new_c, new_r = tstats.get('count', 0), tstats.get('success_rate', 0)
        tot = prev_c + new_c
        if tot > 0:
            ent['success_rate'] = (prev_r * prev_c + new_r * new_c) / tot
        ent['count'] = tot

def _rebuild_aggregated_predictions(per_model_store: dict, model_ensemble_flags: list, upto_model_idx: int, all_task_keys: list) -> dict:
    """Compose aggregated predictions from per-model stores up to a given model index,
    including only models whose enable_model_ensemble flag is True.
    Special case: if there's only one model, include it even if enable_model_ensemble=False.
    """
    agg = {k: [] for k in all_task_keys}
    for mi in range(0, upto_model_idx + 1):
        if mi not in per_model_store:
            continue
        include = model_ensemble_flags[mi] if mi < len(model_ensemble_flags) else True
        # Special case: include single model even if model ensemble is disabled
        if not include and upto_model_idx > 0:  # Only skip if there are multiple models
            continue
        for tk, grids in per_model_store[mi].items():
            if tk in agg and grids:
                agg[tk].extend(grids)
    return agg
def postprocess_predictions(
    raw_pred_complex: dict,
    model_basename: str,
    model_settings: dict,
    per_run_store: dict,
    per_model_store: dict,
    aggregated_store: dict,
    model_idx: int,
    run_idx: int,
    counters: dict,
    enable_self_ensemble: bool,
    enable_model_ensemble: bool,
    averaged_mode: bool = False
):
    run_delta = {'raw_outputs': 0, 'parsed_outputs': 0, 'valid_outputs': 0}
    empty_delta = {'total_empty_outputs': 0, 'zero_length_outputs': 0, 'parsing_failed_outputs': 0,
                   'mixed_precision_correlation': {'with_mp': 0, 'without_mp': 0, 'empty_with_mp': 0, 'empty_without_mp': 0},
                   'by_task': {}}
    tgt_run = 0 if averaged_mode else run_idx
    if tgt_run not in per_run_store[model_idx]:
        per_run_store[model_idx][tgt_run] = {k: [] for k in aggregated_store.keys()}
    use_mp = _get_setting(model_settings, "", 'use_mixed_precision_inference', 'inference', True)
    # Track exactly what this call contributes (per task) so callers can rebuild/compose aggregates
    run_contrib = {k: [] for k in aggregated_store.keys()}
    for task_key, aug_list in raw_pred_complex.items():
        if task_key not in aggregated_store:
            aggregated_store[task_key] = []
        final_grids_this_task = []
        for aug_idx, aug_res in enumerate(aug_list):
            texts = aug_res.get('texts', [])
            decoder = aug_res.get('decoder', {})
            prompt = aug_res.get('prompt', "PROMPT_NOT_AVAILABLE")
            for text_idx, txt in enumerate(texts):
                counters['total_raw'] += 1
                run_delta['raw_outputs'] += 1
                if use_mp:
                    empty_delta['mixed_precision_correlation']['with_mp'] += 1
                else:
                    empty_delta['mixed_precision_correlation']['without_mp'] += 1
                zero_len = len(txt.strip()) == 0
                if zero_len:
                    empty_delta['zero_length_outputs'] += 1
                parsed = output_to_grid(txt)
                if parsed is None:
                    empty_delta['total_empty_outputs'] += 1
                    if not zero_len:
                        empty_delta['parsing_failed_outputs'] += 1
                    empty_delta['by_task'][task_key] = empty_delta['by_task'].get(task_key, 0) + 1
                    if use_mp:
                        empty_delta['mixed_precision_correlation']['empty_with_mp'] += 1
                    else:
                        empty_delta['mixed_precision_correlation']['empty_without_mp'] += 1
                    if counters['empty_samples'] < counters['max_empty_samples']:
                        tag = "(AVERAGED)" if averaged_mode else ""
                        log_empty_output_sample(task_key, aug_idx, text_idx, model_basename, use_mp, txt, prompt, context=tag)
                        counters['empty_samples'] += 1
                    if DEBUG_MODE or VERBOSE_LOGGING:
                        debug_print(f"output_to_grid None for task {task_key} (aug {aug_idx}, text {text_idx}). Prompt: {prompt[:150]}... Raw: {txt[:150]}...")
                    continue
                counters['total_parsed'] += 1
                run_delta['parsed_outputs'] += 1
                # Special handling for multi-task mixup_combine: split and route to each underlying task key
                # Also handle chain decoders where the first element is mixup_combine
                def _extract_mixup_chain(dec):
                    if isinstance(dec, dict) and dec.get('type') == 'mixup_combine':
                        return dec, None
                    if isinstance(dec, dict) and dec.get('type') == 'chain':
                        seq = dec.get('sequence') or []
                        if seq and isinstance(seq[0], dict) and seq[0].get('type') == 'mixup_combine':
                            return seq[0], (seq[1] if len(seq) > 1 else None)
                    return None, None

                mixc_dec, post_split_decoder = _extract_mixup_chain(decoder)
                if mixc_dec is not None:
                    try:
                        from src.modules.augmentation_framework import AugmentationManager
                        mgr = AugmentationManager()
                        aug = mgr.augmentations.get('mixup_combine')
                        if aug:
                            decoded_list, _ = aug.apply_decoder_multi_task(parsed, mixc_dec)
                        else:
                            decoded_list = []
                    except Exception as e:
                        debug_print(f"mixup_combine multi-task decode failed: {e}")
                        decoded_list = []
                    if not decoded_list:
                        continue
                    # If there is a post-split decoder (e.g., inverse of pre-aug), apply to each split
                    if post_split_decoder:
                        try:
                            decoded_list = [apply_decoder_description(g, post_split_decoder) for g in decoded_list]
                        except Exception:
                            pass
                    # Route splits to their respective task keys
                    split_keys = list((mixc_dec.get('task_keys') or []))
                    # Fill unknown base slot with current key if needed
                    while len(split_keys) < len(decoded_list):
                        split_keys.append(None)
                    for i, grid_i in enumerate(decoded_list):
                        if not is_valid_prediction(grid_i):
                            continue
                        dest_key = split_keys[i] or task_key
                        counters['total_valid'] += 1
                        run_delta['valid_outputs'] += 1
                        # Append to per-run, per-model, and aggregated stores under dest_key
                        per_run_store[model_idx][tgt_run][dest_key].append(grid_i)
                        if enable_self_ensemble:
                            per_model_store[model_idx][dest_key].append(grid_i)
                        else:
                            per_model_store[model_idx][dest_key] = per_model_store[model_idx].get(dest_key, []) + [grid_i]
                        if enable_model_ensemble:
                            aggregated_store[dest_key].append(grid_i)
                        run_contrib[dest_key].append(grid_i)
                    # Do not also add to base task
                    continue
                # Default path (single-task decoders, including 'combine')
                final_grid = apply_decoder_description(parsed, decoder)
                if not is_valid_prediction(final_grid):
                    if DEBUG_MODE or VERBOSE_LOGGING:
                        debug_print(f"Invalid decoded for {task_key} (aug {aug_idx}, text {text_idx}).")
                    continue
                counters['total_valid'] += 1
                run_delta['valid_outputs'] += 1
                final_grids_this_task.append(final_grid)
        per_run_store[model_idx][tgt_run][task_key].extend(final_grids_this_task)
        # If self-ensemble is disabled, keep only the latest run's predictions for this model (independent runs)
        if enable_self_ensemble:
            per_model_store[model_idx][task_key].extend(final_grids_this_task)
        else:
            per_model_store[model_idx][task_key] = list(final_grids_this_task)
        if enable_model_ensemble:
            aggregated_store[task_key].extend(final_grids_this_task)
        # record contribution for callers to optionally rebuild global aggregate deterministically
        run_contrib[task_key].extend(final_grids_this_task)
    return run_delta, empty_delta, run_contrib
# ======================================================================================
# Main
# ======================================================================================
def main():
    print("=" * 70 + "\nARC Prize 2025 Solution - MindsAI Team\nAuthors: Jack Cole, Dries Smit\n" + "=" * 70)
    t0 = time.time()
    session_logger = initialize_session_logger()
    session_logger.log_custom_event("session_start", "Starting ARC Prize 2025 solution execution")
    ok, is_kaggle = setup_kaggle_environment()
    if is_kaggle:
        display_working_directory_contents()
        session_logger.log_custom_event("environment", "Kaggle")
        os.makedirs("/kaggle/working", exist_ok=True)
    else:
        session_logger.log_custom_event("environment", "Local")
    global current_run_logger
    current_run_logger = RunLogger()
    print(f"🎯 Starting: {RUN_TITLE} | 🆔 Run ID: {current_run_logger.run_id}")
    session_logger.log_custom_event("run_id", f"Run ID: {current_run_logger.run_id}")
    _apply_persistent_overrides(is_kaggle)
    _maybe_enable_test_mode_via_env_or_taskid()
    setup_multiprocessing()
    if TEST_MODE:
        print("TEST_MODE: Loading all challenges for submission, subset for processing...")
        all_complete = load_data(DATA_PATH, limit=None)
        all_proc = load_data(DATA_PATH, task_ids=TEST_MODE_TASK_IDS) if TEST_MODE_TASK_IDS else load_data(DATA_PATH, limit=TEST_MODE_NUM_TASKS, random_seed=42)
        all_task_keys_for_submission = list(all_complete.keys())
        all_task_keys_loaded = list(all_proc.keys())
        all_task_data = all_proc
    else:
        all_task_data = load_data(DATA_PATH, limit=None)
        all_task_keys_for_submission = all_task_keys_loaded = list(all_task_data.keys())
    if not all_task_data:
        print("Critical Error: No data loaded.", file=sys.stderr)
        make_submission({}, [], SUBMISSION_PATH)
        return
    active_task_keys = list(all_task_keys_loaded)
    aggregated_predictions = {k: [] for k in all_task_keys_for_submission}
    print("Creating initial submission file...")
    make_submission(aggregated_predictions, all_task_keys_for_submission, SUBMISSION_PATH)
    counters = {'total_raw': 0, 'total_parsed': 0, 'total_valid': 0, 'empty_samples': 0, 'max_empty_samples': 5}
    global_aug_stats = {'total_augmentations_generated': 0, 'successful_augmentations': 0, 'failed_augmentations': 0, 'augmentation_type_breakdown': {}}
    global_filter_stats = {'total_filtering_calls': 0, 'total_tasks_filtered': 0, 'total_correct_filtered': 0, 'total_remaining_tasks': 0, 'total_correct_remaining': 0, 'filtering_history': []}
    per_run_predictions = {}
    per_model_predictions = {}
    model_paths_for_tracking = []
    # Track per-model ensemble participation for correct global aggregation
    model_ensemble_flags = []
    last_score = 0.0
    last_solved = 0
    progress_log = []
    error_tracker = {'training_errors': [], 'inference_errors': [], 'total_training_attempts': 0, 'total_inference_attempts': 0, 'current_run_errors': []}
    repo_state = _collect_repo_state()
    device_summary = _collect_device_summary()
    scaling_collector = None
    print(f"🔍 Debug: SCALING_ENABLED={SCALING_ENABLED} (type: {type(SCALING_ENABLED)})")
    print(f"🔍 Debug: SCALING_ENABLED env var='{os.environ.get('SCALING_ENABLED', 'NOT_SET')}'")
    if SCALING_ENABLED:
        try:
            scaling_collector = ScalingMetricsCollector()
            print(f"✅ Scaling metrics collector initialized successfully")
        except Exception as exc:
            print(f"⚠️ Scaling metrics collector initialization failed: {exc}")
            scaling_collector = None
    else:
        print(f"⚠️ Scaling disabled: SCALING_ENABLED={SCALING_ENABLED}")
    world_size_env = os.environ.get('WORLD_SIZE')
    try:
        world_size = int(world_size_env) if world_size_env else (torch.cuda.device_count() if torch and torch.cuda.is_available() else 1)
    except Exception:
        world_size = 1
    print(f"Starting main loop with {len(MODEL_PATHS)} model(s). Total tasks loaded: {len(all_task_keys_loaded)}. Test mode: {TEST_MODE}.")
    for model_idx, model_path_current in enumerate(MODEL_PATHS):
        if (time.time() - t0 + BUFFER_TIME) >= TOTAL_TIME:
            print("Time limit approaching. Stopping.", file=sys.stderr)
            break
        model_basename = os.path.basename(model_path_current)
        current_model_settings = MODEL_SETTINGS.get(model_path_current, {})
        logged_model_idx = current_run_logger.log_model_start(model_path_current, current_model_settings)
        session_logger.log_model_usage(model_basename, current_model_settings)
        def _S(name, section=None, default=None):
            return _get_setting(current_model_settings, model_path_current, name, section, default)
        model_type = _S('model_type', 'general', 'seq2seq')
        is_causal = model_type == 'causal_lm'
        ttt_enabled = _S('ttt_enabled', 'general', True) and GLOBAL_TTT_ENABLED
        airv_enabled = _S('airv_enabled', 'general', True)
        num_runs = _S('self_ensemble_count', 'training', 1)
        task_group_size = _S('task_group_size', 'training', None)
        model_avg = _S('model_averaging', 'training', False)
        ens = get_ensemble_settings(model_path_current)
        scaling_settings = get_scaling_settings(model_path_current)
        model_scaling_enabled = bool(SCALING_ENABLED or (scaling_settings.get('enabled_default') if isinstance(scaling_settings, dict) else False))
        print(f"🔍 Debug: model_scaling_enabled={model_scaling_enabled}, SCALING_ENABLED={SCALING_ENABLED}, scaling_settings={scaling_settings}")
        print(f"🔍 Debug: scaling_collector is {'None' if scaling_collector is None else 'initialized'}")
        zero_shot_logged = False
        airv_only_logged = False
        ttft_only_logged = False
        ood_panel_info = None
        if model_scaling_enabled:
            ood_panel_cfg = scaling_settings.get('ood_panel') if isinstance(scaling_settings, dict) else {}
            if isinstance(ood_panel_cfg, dict) and ood_panel_cfg.get('enabled'):
                ood_panel_info = _load_ood_panel(ood_panel_cfg)
        ttft_phase_context = None
        ttft_train_metrics: Optional[Dict[str, Any]] = None
        if model_scaling_enabled and scaling_collector is not None:
            try:
                ttft_phase_context = PhaseContext(
                    current_run_logger.run_id,
                    'ttft_airv',
                    {
                        'model_name': model_basename,
                        'scaling_enabled': True,
                    },
                    time_start=time.time(),
                )
                scaling_collector.start_phase(ttft_phase_context)
            except Exception as exc:
                print(f"⚠️ Scaling phase start failed: {exc}")
                ttft_phase_context = None
        enable_self_ens = ens['enable_self_ensemble']
        enable_model_ens = ens['enable_model_ensemble']
        enable_run_tracking = ens['enable_run_tracking']
        iterative_ens = ens.get('iterative_ensemble_mode', False)
        model_ensemble_flags.append(bool(enable_model_ens))
        print("\n" + "="*70 + f"\n🚀 {RUN_TITLE}\n📍 Model {model_idx+1}/{len(MODEL_PATHS)}: {model_basename}\n Type: {model_type.upper()} ({'decoder-only' if is_causal else 'encoder-decoder'})\n TTT: {ttt_enabled}, AIRV: {airv_enabled}, Self-Ensemble Runs: {num_runs}")
        if task_group_size is not None:
            print(f" Task Group Size: {task_group_size}")
        print(f" Model Averaging: {model_avg}\n Ensemble: Self={enable_self_ens}, Model={enable_model_ens}, RunTrack={enable_run_tracking}")
        if iterative_ens:
            print(f" Iterative Ensemble Mode: ENABLED (fine-tuned reuse at {RELOAD_PATH})")
        if is_causal:
            print(f" Max Length: {_S('max_length', 'general', 4096)}")
        else:
            print(f" Max Input/Target: {_S('max_input_length', 'general', 2048)}, {_S('max_target_length', 'general', 512)}")
        print("="*70)
        model_paths_for_tracking.append(model_path_current)
        per_run_predictions[model_idx] = {}
        per_model_predictions[model_idx] = {k: [] for k in all_task_keys_for_submission}
        model_task_groups = None
        grouping_total = None
        alt_state = {'next_use_original': True}

        # ------------------------------------------------------------------
        # Optional: simple pretraining phase (per-model) before everything.
        # If a pretraining file is specified in the model settings, we run a
        # single training pass on that data and switch the base model path to
        # the newly saved weights. The file should have 'prompt' and
        # 'correct_answer' columns already formatted for the model.
        # GPU-only (skipped on TPU/Flax).
        # ------------------------------------------------------------------
        try:
            # Support either a single file, or a directory of pretraining files
            pretrain_file = _S('pretrain_file', 'training') or _S('pretraining_file', 'training') or _S('pretrain_file', None) or _S('pretraining_file', None)
            pretrain_dir = _S('pretrain_dir', 'training') or os.environ.get('PRETRAINING_DATA_DIR') or os.environ.get('PRETRAIN_DIR') or os.environ.get('PRETRAIN_DATA_DIR')
            pretraining_steps = _S('pretraining_steps', 'training') or os.environ.get('PRETRAINING_STEPS')
            if isinstance(pretraining_steps, str):
                try:
                    pretraining_steps = int(pretraining_steps)
                except Exception:
                    pretraining_steps = None
            def _truthy_env(val) -> bool:
                if isinstance(val, bool):
                    return val
                if isinstance(val, str):
                    return val.strip().lower() in ('1', 'true', 'yes', 'on')
                return bool(val)

            def _coerce_int(val):
                if val is None:
                    return None
                try:
                    return int(val)
                except (TypeError, ValueError):
                    return None

            did_rearc_pretrain = False
            rearc_cfg = _S('rearc_pretraining', 'training') or {}
            env_toggle = os.environ.get('RE_ARC_PRETRAIN') or os.environ.get('REARC_PRETRAIN')
            if env_toggle is not None:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['enabled'] = _truthy_env(env_toggle)
            env_include = os.environ.get('RE_ARC_INCLUDE_DATASETS') or os.environ.get('REARC_INCLUDE_DATASETS')
            env_exclude = os.environ.get('RE_ARC_EXCLUDE_DATASETS') or os.environ.get('REARC_EXCLUDE_DATASETS')
            env_limit = os.environ.get('RE_ARC_PUZZLE_LIMIT') or os.environ.get('REARC_PUZZLE_LIMIT')
            env_record_limit = os.environ.get('RE_ARC_RECORD_LIMIT') or os.environ.get('REARC_RECORD_LIMIT')
            env_seed = os.environ.get('RE_ARC_SEED') or os.environ.get('REARC_SEED')
            env_shuffle = os.environ.get('RE_ARC_SHUFFLE') or os.environ.get('REARC_SHUFFLE')
            env_use_generators = os.environ.get('RE_ARC_USE_GENERATORS') or os.environ.get('REARC_USE_GENERATORS')
            env_augment = os.environ.get('RE_ARC_AUGMENT') or os.environ.get('REARC_AUGMENT')
            env_train_only = os.environ.get('RE_ARC_TRAIN_ONLY') or os.environ.get('REARC_TRAIN_ONLY')
            env_max_examples = os.environ.get('RE_ARC_MAX_EXAMPLES') or os.environ.get('REARC_MAX_EXAMPLES')
            env_min_examples = os.environ.get('RE_ARC_MIN_EXAMPLES') or os.environ.get('REARC_MIN_EXAMPLES')
            env_epochs = os.environ.get('RE_ARC_EPOCHS') or os.environ.get('REARC_EPOCHS')
            if env_include:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['include'] = env_include
            if env_exclude:
                rearc_cfg = dict(rearc_cfg)
                if env_include:
                    print("⚠️ Ignoring RE_ARC_EXCLUDE_DATASETS because include list is provided.")
                else:
                    rearc_cfg['exclude'] = env_exclude
            if env_limit is not None:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['limit'] = _coerce_int(env_limit)
            if env_record_limit is not None:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['record_limit'] = _coerce_int(env_record_limit)
            if env_seed is not None:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['seed'] = _coerce_int(env_seed)
            if env_shuffle is not None:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['shuffle'] = _truthy_env(env_shuffle)
            if env_use_generators is not None:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['use_generators'] = _truthy_env(env_use_generators)
            if env_augment is not None:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['augment'] = _truthy_env(env_augment)
            if env_train_only is not None:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['train_only'] = _truthy_env(env_train_only)
            if env_max_examples is not None:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['max_examples_per_puzzle'] = _coerce_int(env_max_examples)
            if env_min_examples is not None:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['min_examples_per_puzzle'] = _coerce_int(env_min_examples)
            if env_epochs is not None:
                rearc_cfg = dict(rearc_cfg)
                rearc_cfg['epochs'] = _coerce_int(env_epochs)

            if rearc_cfg.get('enabled') and not USE_FLAX:
                try:
                    from datasets import Dataset as _HFDataset  # type: ignore
                    from .modules.rearc_pretraining import build_rearc_pretrain_records
                    max_examples = _coerce_int(rearc_cfg.get('max_examples_per_puzzle'))
                    if not max_examples or max_examples <= 0:
                        max_examples = 4
                    min_examples = _coerce_int(rearc_cfg.get('min_examples_per_puzzle'))
                    if not min_examples or min_examples <= 0:
                        min_examples = 2
                    shuffle_val = rearc_cfg.get('shuffle')
                    use_generators_val = rearc_cfg.get('use_generators')
                    augment_val = rearc_cfg.get('augment')
                    train_only_val = rearc_cfg.get('train_only')
                    epochs_val = _coerce_int(rearc_cfg.get('epochs'))
                    shuffle_flag = True if shuffle_val is None else _truthy_env(shuffle_val)
                    use_generators_flag = False if use_generators_val is None else _truthy_env(use_generators_val)
                    augment_flag = False if augment_val is None else _truthy_env(augment_val)
                    train_only_flag = False if train_only_val is None else _truthy_env(train_only_val)
                    if epochs_val is not None and epochs_val <= 0:
                        epochs_val = None
                    records = build_rearc_pretrain_records(
                        include=rearc_cfg.get('include'),
                        exclude=rearc_cfg.get('exclude'),
                        repo_path=rearc_cfg.get('repo_path'),
                        shuffle=shuffle_flag,
                        use_generators=use_generators_flag,
                        augment=augment_flag,
                        seed=_coerce_int(rearc_cfg.get('seed')),
                        limit=_coerce_int(rearc_cfg.get('limit')),
                        max_examples_per_puzzle=max_examples,
                        min_examples_per_puzzle=min_examples,
                        train_only=train_only_flag,
                        epochs=epochs_val,
                    )
                except Exception as rearc_err:
                    print(f"⚠️ RE-ARC pretraining skipped: {rearc_err}")
                    records = []
                if records:
                    record_limit = _coerce_int(rearc_cfg.get('record_limit'))
                    if record_limit and record_limit > 0:
                        records = records[:record_limit]
                    df_pt = pd.DataFrame.from_records(records)
                    missing = {"prompt", "correct_answer"} - set(df_pt.columns)
                    if missing:
                        print(f"⚠️ RE-ARC dataset missing columns: {missing}. Skipping.")
                    else:
                        before = len(df_pt)
                        df_pt = df_pt[["prompt", "correct_answer"]].dropna().drop_duplicates()
                        if record_limit and record_limit > 0:
                            df_pt = df_pt.head(record_limit)
                        after = len(df_pt)
                        if after < before:
                            print(f" RE-ARC dataset cleanup: {before} -> {after} rows")
                        if after == 0:
                            print("⚠️ RE-ARC pretraining dataset is empty after cleanup. Skipping.")
                        else:
                            did_rearc_pretrain = True
                            pre_dir_base = os.environ.get('ARC_PRETRAINED_DIR')
                            if pre_dir_base and not ("{{" in pre_dir_base and "}}" in pre_dir_base):
                                pre_dir_root = os.path.join(pre_dir_base)
                            else:
                                # Fallback: try to find the real task directory
                                task_dir = _find_real_task_dir_for_pretrained()
                                if task_dir:
                                    pre_dir_root = f"/mnt/checkpoints/jack-arc-scaling/{task_dir.name}"
                                else:
                                    pre_dir_root = os.path.join(os.path.dirname(RELOAD_PATH) or '.', 'model_pretrained')
                            os.makedirs(pre_dir_root, exist_ok=True)
                            pre_out = os.path.join(pre_dir_root, f"{model_basename}")
                            if os.path.exists(pre_out) and not PRESERVE_FINETUNED_MODEL:
                                cleanup_directories([pre_out])
                            os.makedirs(pre_out, exist_ok=True)
                            print(f"\n🧪 Pretraining from RE-ARC for {model_basename}: {len(df_pt)} examples")
                            print(f" Starting RE-ARC pretraining on {len(df_pt)} examples -> {pre_out}")
                            try:
                                ds_pt = _HFDataset.from_pandas(df_pt, preserve_index=False)
                                args = {k: _S(k, 'training') for k in ['learning_rate', 'weight_decay', 'num_train_epochs', 'gradient_accumulation_steps', 'logging_steps', 'dataloader_num_workers', 'trainable_layer_patterns', 'label_smoothing', 'loss_variant', 'focal_gamma', 'focal_alpha', 'eos_weight', 'position_weight_scheme', 'position_weight_max'] if _S(k, 'training') is not None}
                                args.update({k: _S(k, 'general') for k in ['max_input_length', 'max_target_length'] if _S(k, 'general') is not None})
                                use_bf16 = _S('use_bf16', 'training', False)
                                use_fp16 = _S('use_fp16', 'training', False)
                                args.update({
                                    'use_mixed_precision': (use_bf16 or use_fp16), 'use_bf16': use_bf16, 'use_fp16': use_fp16,
                                    'use_gradient_checkpointing': _S('gradient_checkpointing', 'training', False),
                                    'per_device_train_batch_size': _S('train_batch_size', 'training', 1),
                                    'use_torch_compile': _S('use_torch_compile', 'training', False),
                                    'seed': int(time.time() * 1000) % 100000 + 13,
                                    'warmup_ratio': _S('warmup_ratio', 'training', 0.1),
                                    'save_steps': 10000,
                                    'eval_steps': 10000,
                                    'tokenizer_dropout_enabled': _S('tokenizer_dropout', 'general', {}).get('train', {}).get('enabled', False),
                                    'tokenizer_dropout_rate': _S('tokenizer_dropout', 'general', {}).get('train', {}).get('rate', 0.1),
                                    'enable_token_filtering': _S('enable_token_filtering', 'general', True),
                                    'filter_tokens_early': _S('filter_tokens_early', 'general', True),
                                })
                                explicit_steps = pretraining_steps if isinstance(pretraining_steps, int) and pretraining_steps > 0 else None
                                auto_steps = _apply_pretraining_step_budget(args, len(ds_pt), explicit_steps)
                                if explicit_steps:
                                    print(f" Using explicit pretraining max_steps={explicit_steps}")
                                else:
                                    gbatch = _estimate_global_batch(args.get('per_device_train_batch_size', 1), args.get('gradient_accumulation_steps', 1))
                                    print(f" Auto pretraining max_steps={auto_steps} (dataset={len(ds_pt)}, global_batch={gbatch})")
                                if hasattr(current_run_logger, 'run_id'):
                                    args['run_id'] = current_run_logger.run_id
                                error_tracker['total_training_attempts'] += 1
                                log_dir = os.environ.get('ARC_TRAINING_LOG_DIR') or (os.environ.get('ARC_LOG_DIR') and os.path.join(os.environ.get('ARC_LOG_DIR'), 'training_logs'))
                                if log_dir:
                                    args['log_dir'] = log_dir
                                pretrain_phase_context = None
                                pretrain_train_metrics = None
                                if model_scaling_enabled and scaling_collector is not None:
                                    try:
                                        pretrain_phase_context = PhaseContext(
                                            current_run_logger.run_id,
                                            'pretrain',
                                            {
                                                'model_name': model_basename,
                                                'scaling_enabled': True,
                                                'scaling_phases': 'pretrain',
                                            },
                                            time_start=time.time(),
                                        )
                                        scaling_collector.start_phase(pretrain_phase_context)
                                    except Exception as exc:
                                        print(f"⚠️ Pretrain scaling phase start failed: {exc}")
                                        pretrain_phase_context = None
                                pretrain_train_metrics = train_distributed(model_path_current, ds_pt, pre_out, args)
                                saved = _directory_has_model_weights(pre_out)
                                if saved:
                                    print(f" ✅ Pretraining completed. Switching base model to: {pre_out}")
                                    model_path_current = pre_out
                                else:
                                    print(f" ❌ Pretraining failed (no model file). Using original base: {model_path_current}")
                                _finalize_pretrain_scaling(
                                    scaling_collector,
                                    pretrain_phase_context,
                                    repo_state=repo_state,
                                    device_summary=device_summary,
                                    world_size=world_size,
                                    train_metrics=pretrain_train_metrics,
                                    model_name=model_basename,
                                    success=bool(saved),
                                )
                            except Exception as _e_pt:
                                did_rearc_pretrain = False
                                print(f" ❌ Pretraining error for {model_basename}: {_e_pt}", file=sys.stderr)
                                traceback.print_exc(file=sys.stderr)
                                _finalize_pretrain_scaling(
                                    scaling_collector,
                                    pretrain_phase_context,
                                    repo_state=repo_state,
                                    device_summary=device_summary,
                                    world_size=world_size,
                                    train_metrics=None,
                                    model_name=model_basename,
                                    success=False,
                                    error_message=str(_e_pt),
                                )
                            finally:
                                _safe_gpu_clear()

            # If a directory is specified, it overrides single-file pretrain unless no valid files found
            if not did_rearc_pretrain and pretrain_dir and not USE_FLAX:
                import pandas as _pd
                from datasets import Dataset as _HFDataset
                if os.path.isdir(pretrain_dir):
                    # Collect candidate data files
                    cand_files = []
                    for ext in ('.csv', '.jsonl', '.json', '.ndjson'):
                        for root, _, files in os.walk(pretrain_dir):
                            for fn in files:
                                if fn.lower().endswith(ext):
                                    cand_files.append(os.path.join(root, fn))
                    if not cand_files:
                        print(f"⚠️ No dataset files found in pretrain_dir: {pretrain_dir}")
                    else:
                        import random as _random
                        _random.shuffle(cand_files)
                        print(f"\n🧪 Pretraining from directory for {model_basename}: {pretrain_dir} ({len(cand_files)} files)")
                        # Build a combined dataset by reading all files once in random order
                        dfs = []
                        for fp in cand_files:
                            try:
                                if fp.lower().endswith('.csv'):
                                    df = _pd.read_csv(fp)
                                else:
                                    df = _pd.read_json(fp, lines=fp.lower().endswith(('jsonl', 'ndjson')))
                            except Exception as _e_any:
                                print(f"⚠️ Skipping unreadable file {fp}: {_e_any}")
                                continue
                            if not {'prompt','correct_answer'}.issubset(df.columns):
                                print(f"⚠️ Skipping file missing required columns: {fp}")
                                continue
                            dfs.append(df[['prompt','correct_answer']])
                        if not dfs:
                            print("⚠️ No usable pretraining files after scanning. Skipping directory pretraining.")
                        else:
                            df_pt = _pd.concat(dfs, axis=0, ignore_index=True)
                            before = len(df_pt)
                            df_pt = df_pt.dropna().drop_duplicates()
                            after = len(df_pt)
                            if after < before:
                                print(f" Pretraining directory dataset cleanup: {before} -> {after} rows")
                            if after == 0:
                                raise ValueError("Pretraining directory dataset is empty after cleanup")
                            ds_pt = _HFDataset.from_pandas(df_pt, preserve_index=False)
                            # Build training args using existing per-model settings
                            args = {k: _S(k, 'training') for k in ['learning_rate', 'weight_decay', 'num_train_epochs', 'gradient_accumulation_steps', 'logging_steps', 'dataloader_num_workers', 'trainable_layer_patterns', 'label_smoothing', 'loss_variant', 'focal_gamma', 'focal_alpha', 'eos_weight', 'position_weight_scheme', 'position_weight_max'] if _S(k, 'training') is not None}
                            args.update({k: _S(k, 'general') for k in ['max_input_length', 'max_target_length'] if _S(k, 'general') is not None})
                            use_bf16 = _S('use_bf16', 'training', False)
                            use_fp16 = _S('use_fp16', 'training', False)
                            args.update({
                                'use_mixed_precision': (use_bf16 or use_fp16), 'use_bf16': use_bf16, 'use_fp16': use_fp16,
                                'use_gradient_checkpointing': _S('gradient_checkpointing', 'training', False),
                                'per_device_train_batch_size': _S('train_batch_size', 'training', 1),
                                'use_torch_compile': _S('use_torch_compile', 'training', False),
                                'seed': int(time.time() * 1000) % 100000 + 17, 'warmup_ratio': _S('warmup_ratio', 'training', 0.1), 'save_steps': 10000, 'eval_steps': 10000,
                                'tokenizer_dropout_enabled': _S('tokenizer_dropout', 'general', {}).get('train', {}).get('enabled', False),
                                'tokenizer_dropout_rate': _S('tokenizer_dropout', 'general', {}).get('train', {}).get('rate', 0.1),
                                'enable_token_filtering': _S('enable_token_filtering', 'general', True),
                                'filter_tokens_early': _S('filter_tokens_early', 'general', True),
                            })
                            # Respect training log dir if provided
                            log_dir = os.environ.get('ARC_TRAINING_LOG_DIR') or (os.environ.get('ARC_LOG_DIR') and os.path.join(os.environ.get('ARC_LOG_DIR'), 'training_logs'))
                            if log_dir:
                                args['log_dir'] = log_dir
                            explicit_steps = pretraining_steps if isinstance(pretraining_steps, int) and pretraining_steps > 0 else None
                            auto_steps = _apply_pretraining_step_budget(args, len(ds_pt), explicit_steps)
                            if explicit_steps:
                                print(f" Using explicit pretraining max_steps={explicit_steps}")
                            else:
                                gbatch = _estimate_global_batch(args.get('per_device_train_batch_size', 1), args.get('gradient_accumulation_steps', 1))
                                print(f" Auto pretraining max_steps={auto_steps} (dataset={len(ds_pt)}, global_batch={gbatch})")
                            # Choose dedicated output dir for pretraining
                            pre_dir_base = os.environ.get('ARC_PRETRAINED_DIR')
                            if pre_dir_base and not ("{{" in pre_dir_base and "}}" in pre_dir_base):
                                pre_dir_root = os.path.join(pre_dir_base)
                            else:
                                # Fallback: try to find the real task directory
                                task_dir = _find_real_task_dir_for_pretrained()
                                if task_dir:
                                    pre_dir_root = f"/mnt/checkpoints/jack-arc-scaling/{task_dir.name}"
                                else:
                                    pre_dir_root = os.path.join(os.path.dirname(RELOAD_PATH) or '.', 'model_pretrained')
                            os.makedirs(pre_dir_root, exist_ok=True)
                            pre_out = os.path.join(pre_dir_root, f"{model_basename}")
                            if os.path.exists(pre_out) and not PRESERVE_FINETUNED_MODEL:
                                cleanup_directories([pre_out])
                            os.makedirs(pre_out, exist_ok=True)
                            print(f" Starting directory pretraining on {after} examples -> {pre_out}")
                            try:
                                error_tracker['total_training_attempts'] += 1
                                # Pass run_id for logging continuity
                                if hasattr(current_run_logger, 'run_id'):
                                    args['run_id'] = current_run_logger.run_id
                                pretrain_phase_context = None
                                pretrain_train_metrics = None
                                if model_scaling_enabled and scaling_collector is not None:
                                    try:
                                        pretrain_phase_context = PhaseContext(
                                            current_run_logger.run_id,
                                            'pretrain',
                                            {
                                                'model_name': model_basename,
                                                'scaling_enabled': True,
                                                'scaling_phases': 'pretrain',
                                            },
                                            time_start=time.time(),
                                        )
                                        scaling_collector.start_phase(pretrain_phase_context)
                                    except Exception as exc:
                                        print(f"⚠️ Pretrain scaling phase start failed: {exc}")
                                        pretrain_phase_context = None
                                pretrain_train_metrics = train_distributed(model_path_current, ds_pt, pre_out, args)
                                saved = _directory_has_model_weights(pre_out)
                                if saved:
                                    print(f" ✅ Pretraining completed. Switching base model to: {pre_out}")
                                    model_path_current = pre_out
                                else:
                                    print(f" ❌ Pretraining failed (no model file). Using original base: {model_path_current}")
                                _finalize_pretrain_scaling(
                                    scaling_collector,
                                    pretrain_phase_context,
                                    repo_state=repo_state,
                                    device_summary=device_summary,
                                    world_size=world_size,
                                    train_metrics=pretrain_train_metrics,
                                    model_name=model_basename,
                                    success=bool(saved),
                                )
                            except Exception as _e_pt:
                                print(f" ❌ Pretraining error for {model_basename}: {_e_pt}", file=sys.stderr)
                                traceback.print_exc(file=sys.stderr)
                                _finalize_pretrain_scaling(
                                    scaling_collector,
                                    pretrain_phase_context,
                                    repo_state=repo_state,
                                    device_summary=device_summary,
                                    world_size=world_size,
                                    train_metrics=None,
                                    model_name=model_basename,
                                    success=False,
                                    error_message=str(_e_pt),
                                )
                            finally:
                                _safe_gpu_clear()
                else:
                    print(f"⚠️ Specified pretrain_dir is not a directory: {pretrain_dir}")
            elif not did_rearc_pretrain and pretrain_file and not USE_FLAX:
                import pandas as _pd
                from datasets import Dataset as _HFDataset
                _exists = os.path.exists(pretrain_file)
                if not _exists:
                    # Try relative to repo root
                    cand = os.path.join(os.getcwd(), pretrain_file)
                    _exists = os.path.exists(cand)
                    if _exists:
                        pretrain_file = cand
                if _exists:
                    print(f"\n🧪 Pretraining detected for {model_basename}: {pretrain_file}")
                    try:
                        df_pt = _pd.read_csv(pretrain_file)
                    except Exception as _e_csv:
                        print(f"⚠️ Failed reading CSV; attempting JSON: {_e_csv}")
                        df_pt = _pd.read_json(pretrain_file)
                    missing = {"prompt", "correct_answer"} - set(df_pt.columns)
                    if missing:
                        raise ValueError(f"Pretraining file missing columns: {missing}")
                    # Minimal cleanup: drop NaNs/dupes, keep required columns
                    before = len(df_pt)
                    df_pt = df_pt[["prompt", "correct_answer"]].dropna().drop_duplicates()
                    after = len(df_pt)
                    if after < before:
                        print(f" Pretraining dataset cleanup: {before} -> {after} rows")
                    if after == 0:
                        raise ValueError("Pretraining dataset is empty after cleanup")
                    ds_pt = _HFDataset.from_pandas(df_pt, preserve_index=False)
                    # Build training args using existing per-model settings
                    args = {k: _S(k, 'training') for k in ['learning_rate', 'weight_decay', 'num_train_epochs', 'gradient_accumulation_steps', 'logging_steps', 'dataloader_num_workers', 'trainable_layer_patterns', 'label_smoothing', 'loss_variant', 'focal_gamma', 'focal_alpha', 'eos_weight', 'position_weight_scheme', 'position_weight_max'] if _S(k, 'training') is not None}
                    args.update({k: _S(k, 'general') for k in ['max_input_length', 'max_target_length'] if _S(k, 'general') is not None})
                    use_bf16 = _S('use_bf16', 'training', False)
                    use_fp16 = _S('use_fp16', 'training', False)
                    args.update({
                        'use_mixed_precision': (use_bf16 or use_fp16), 'use_bf16': use_bf16, 'use_fp16': use_fp16,
                        'use_gradient_checkpointing': _S('gradient_checkpointing', 'training', False),
                        'per_device_train_batch_size': _S('train_batch_size', 'training', 1),
                        'use_torch_compile': _S('use_torch_compile', 'training', False),
                        'seed': int(time.time() * 1000) % 100000 + 13, 'warmup_ratio': _S('warmup_ratio', 'training', 0.1), 'save_steps': 10000, 'eval_steps': 10000,
                        'tokenizer_dropout_enabled': _S('tokenizer_dropout', 'general', {}).get('train', {}).get('enabled', False),
                        'tokenizer_dropout_rate': _S('tokenizer_dropout', 'general', {}).get('train', {}).get('rate', 0.1),
                        'enable_token_filtering': _S('enable_token_filtering', 'general', True),
                        'filter_tokens_early': _S('filter_tokens_early', 'general', True),
                    })
                    # Choose a dedicated output dir for pretraining to avoid clobbering TTT runs
                    pre_dir_base = os.environ.get('ARC_PRETRAINED_DIR')
                    if pre_dir_base and not ("{{" in pre_dir_base and "}}" in pre_dir_base):
                        pre_dir_root = os.path.join(pre_dir_base)
                    else:
                        # Fallback: try to construct from SKYPILOT_TASK_ID if available
                        task_id = os.environ.get("SKYPILOT_TASK_ID")
                        if task_id:
                            pre_dir_root = f"/mnt/checkpoints/jack-arc-scaling/{task_id}"
                        else:
                            pre_dir_root = os.path.join(os.path.dirname(RELOAD_PATH) or '.', 'model_pretrained')
                    os.makedirs(pre_dir_root, exist_ok=True)
                    pre_out = os.path.join(pre_dir_root, f"{model_basename}")
                    if os.path.exists(pre_out) and not PRESERVE_FINETUNED_MODEL:
                        cleanup_directories([pre_out])
                    os.makedirs(pre_out, exist_ok=True)
                    print(f" Starting pretraining on {after} examples -> {pre_out}")
                    try:
                        error_tracker['total_training_attempts'] += 1
                        # Respect training log dir if provided and pretraining_steps if provided
                        log_dir = os.environ.get('ARC_TRAINING_LOG_DIR') or (os.environ.get('ARC_LOG_DIR') and os.path.join(os.environ.get('ARC_LOG_DIR'), 'training_logs'))
                        if log_dir:
                            args['log_dir'] = log_dir
                        explicit_steps = pretraining_steps if isinstance(pretraining_steps, int) and pretraining_steps > 0 else None
                        auto_steps = _apply_pretraining_step_budget(args, len(ds_pt), explicit_steps)
                        if explicit_steps:
                            print(f" Using explicit pretraining max_steps={explicit_steps}")
                        else:
                            gbatch = _estimate_global_batch(args.get('per_device_train_batch_size', 1), args.get('gradient_accumulation_steps', 1))
                            print(f" Auto pretraining max_steps={auto_steps} (dataset={len(ds_pt)}, global_batch={gbatch})")
                        if hasattr(current_run_logger, 'run_id'):
                            args['run_id'] = current_run_logger.run_id
                        pretrain_phase_context = None
                        pretrain_train_metrics = None
                        if model_scaling_enabled and scaling_collector is not None:
                            try:
                                pretrain_phase_context = PhaseContext(
                                    current_run_logger.run_id,
                                    'pretrain',
                                    {
                                        'model_name': model_basename,
                                        'scaling_enabled': True,
                                        'scaling_phases': 'pretrain',
                                    },
                                    time_start=time.time(),
                                )
                                scaling_collector.start_phase(pretrain_phase_context)
                            except Exception as exc:
                                print(f"⚠️ Pretrain scaling phase start failed: {exc}")
                                pretrain_phase_context = None
                        pretrain_train_metrics = train_distributed(model_path_current, ds_pt, pre_out, args)
                        saved = _directory_has_model_weights(pre_out)
                        if saved:
                            print(f" ✅ Pretraining completed. Switching base model to: {pre_out}")
                            model_path_current = pre_out
                        else:
                            print(f" ❌ Pretraining failed (no model file). Using original base: {model_path_current}")
                        _finalize_pretrain_scaling(
                            scaling_collector,
                            pretrain_phase_context,
                            repo_state=repo_state,
                            device_summary=device_summary,
                            world_size=world_size,
                            train_metrics=pretrain_train_metrics,
                            model_name=model_basename,
                            success=bool(saved),
                        )
                    except Exception as _e_pt:
                        print(f" ❌ Pretraining error for {model_basename}: {_e_pt}", file=sys.stderr)
                        traceback.print_exc(file=sys.stderr)
                        _finalize_pretrain_scaling(
                            scaling_collector,
                            pretrain_phase_context,
                            repo_state=repo_state,
                            device_summary=device_summary,
                            world_size=world_size,
                            train_metrics=None,
                            model_name=model_basename,
                            success=False,
                            error_message=str(_e_pt),
                        )
                    finally:
                        _safe_gpu_clear()
                else:
                    if pretrain_file and USE_FLAX:
                        print("ℹ️ Pretraining specified but Flax (TPU/GPU) is enabled; skipping as requested.")
        except Exception as _e_prehook:
            print(f"⚠️ Pretraining hook encountered an issue and was skipped: {_e_prehook}")

        if task_group_size and task_group_size > 0 and active_task_keys:
            ks = list(active_task_keys)
            model_task_groups = [ks[i:i+task_group_size] for i in range(0, len(ks), task_group_size)]
            grouping_total = len(ks)
            print(f" Created {len(model_task_groups)} group(s) from {grouping_total} tasks")
        if model_avg and ttt_enabled and num_runs > 1 and not model_basename.startswith('local-dummy'):
            print(f"\n🔄 Model Averaging Mode: {num_runs} TTT iterations then single inference")
            scaling_cfg = _S('augmentation_scaling', 'training', {})
            ensemble_paths = get_model_ensemble_paths(RELOAD_PATH, num_runs)
            successful_paths = []
            print(f"\n=== TTT Training Phase ({num_runs} iterations) ===")
            for run_num in range(num_runs):
                if (time.time() - t0 + BUFFER_TIME) >= TOTAL_TIME:
                    print(f"Time limit during TTT run {run_num+1}. Stopping.", file=sys.stderr)
                    break
                cur_run_keys = model_task_groups[run_num] if model_task_groups and run_num < len(model_task_groups) else active_task_keys
                print(f"\n--- TTT Run {run_num+1}/{num_runs} ({len(cur_run_keys)} tasks) -> {ensemble_paths[run_num]} ---")
                low_thr = scaling_cfg.get('low_item_threshold', 10)
                if len(active_task_keys) <= low_thr:
                    print(f"🎯 Early termination: active tasks {len(active_task_keys)} <= {low_thr}")
                    break
                data_for_keys = {k: all_task_data[k] for k in cur_run_keys if k in all_task_data}
                target_ttt = _S('target_total_ttt_items', 'training', 0)
                if model_task_groups:
                    share = len(cur_run_keys) / max(1, grouping_total)
                    target_ttt = max(1, int(round(target_ttt * share)))
                max_in, max_tg = _S('max_input_length', 'general', 2048), _S('max_target_length', 'general', 512)
                enable_tf = _S('enable_token_filtering', 'general', True)
                early_tf = _S('filter_tokens_early', 'general', True)
                cur_ttt_cap = int(scaling_cfg.get('max_ttt_augs_per_task', 100) * (scaling_cfg.get('ttt_aug_item_max_multiplier', 1.0) ** run_num))
                aug_limits = {'max_ttt_augs_per_task': cur_ttt_cap, 'max_inference_augs_per_task': 0}
                ttt_items, _, _ = make_datasets(
                    data_for_keys,
                    list(data_for_keys.keys()),
                    target_ttt,
                    0,
                    max_in,
                    max_tg,
                    model_path_current,
                    airv_enabled_for_model=airv_enabled,
                    augmentation_limits=aug_limits,
                    filter_tokens_early=early_tf,
                    enable_token_filtering=enable_tf,
                )
                # Apply refine training transformation if enabled and not TPU
                if not DISABLE_REFINEMENT:
                    ttt_items = apply_refine_training(ttt_items, model_path_current)
                success = False
                if ttt_items:
                    print(f" Generated {len(ttt_items)} TTT items.")
                    train_ds, _ = prep_ttt_dataset(ttt_items, TEST_SIZE)
                    if len(train_ds) > 0:
                        error_tracker['total_training_attempts'] += 1
                        args = {k: _S(k, 'training') for k in ['learning_rate', 'weight_decay', 'num_train_epochs', 'gradient_accumulation_steps', 'logging_steps', 'dataloader_num_workers', 'trainable_layer_patterns', 'label_smoothing', 'loss_variant', 'focal_gamma', 'focal_alpha', 'eos_weight', 'position_weight_scheme', 'position_weight_max'] if _S(k, 'training') is not None}
                        args.update({k: _S(k, 'general') for k in ['max_input_length', 'max_target_length'] if _S(k, 'general') is not None})
                        use_bf16 = _S('use_bf16', 'training', False)
                        use_fp16 = _S('use_fp16', 'training', False)
                        args.update({
                            'use_mixed_precision': (use_bf16 or use_fp16), 'use_bf16': use_bf16, 'use_fp16': use_fp16,
                            'use_gradient_checkpointing': _S('gradient_checkpointing', 'training', False),
                            'per_device_train_batch_size': _S('train_batch_size', 'training', 1),
                            'use_torch_compile': _S('use_torch_compile', 'training', False),
                            'seed': int(time.time() * 1000) % 100000 + run_num, 'warmup_ratio': _S('warmup_ratio', 'training', 0.1), 'save_steps': 10000, 'eval_steps': 10000,
                            'tokenizer_dropout_enabled': _S('tokenizer_dropout', 'general', {}).get('train', {}).get('enabled', False),
                            'tokenizer_dropout_rate': _S('tokenizer_dropout', 'general', {}).get('train', {}).get('rate', 0.1),
                            'enable_token_filtering': enable_tf, 'filter_tokens_early': early_tf,
                        })
                        # Add logging context if available
                        tr_log_dir = os.environ.get('ARC_TRAINING_LOG_DIR') or (os.environ.get('ARC_LOG_DIR') and os.path.join(os.environ.get('ARC_LOG_DIR'), 'training_logs'))
                        if tr_log_dir:
                            args['log_dir'] = tr_log_dir
                        if hasattr(current_run_logger, 'run_id'):
                            args['run_id'] = current_run_logger.run_id
                        print(f" Starting TTT training for ensemble {run_num+1}...")
                        ensemble_metrics = train_distributed(model_path_current, train_ds, ensemble_paths[run_num], args)
                        if ensemble_metrics:
                            ttft_train_metrics = ensemble_metrics
                        saved = _directory_has_model_weights(ensemble_paths[run_num])
                        if saved:
                            print(f" ✅ TTT ensemble {run_num+1} completed successfully")
                            success = True
                        else:
                            print(f" ❌ TTT ensemble {run_num+1} failed (no model file). Files: {os.listdir(ensemble_paths[run_num]) if os.path.exists(ensemble_paths[run_num]) else []}")
                final_model_path = ensemble_paths[run_num] if success else model_path_current
                if success and is_ttrl_enabled(model_path_current):
                    try:
                        work_dir = os.path.join(ensemble_paths[run_num], "ttrl_work")
                        df = train_ds.to_pandas() if hasattr(train_ds, 'to_pandas') else None
                        if df is not None and {'prompt', 'correct_answer'}.issubset(df.columns):
                            df = ensure_task_ids(df, model_path_current)
                            res = run_ttrl(model_path_current, ensemble_paths[run_num], df, work_dir)
                            if res:
                                final_model_path = res
                        else:
                            print(" ⚠️ TTRL skipped: missing required columns.")
                    except Exception as e:
                        print(f" ❌ TTRL chained failed: {e}")
                        traceback.print_exc(file=sys.stderr)
                if not success and is_ttrl_enabled(model_path_current) and not model_basename.startswith('local-dummy'):
                    try:
                        work_dir = os.path.join(os.path.dirname(RELOAD_PATH), f"ttrl_work_ensemble_{run_num+1}")
                        df = ttt_items_to_df(ttt_items)
                        if df is not None and {'prompt', 'correct_answer'}.issubset(df.columns):
                            df = ensure_task_ids(df, model_path_current)
                            res = run_ttrl(model_path_current, model_path_current, df, work_dir)
                            if res:
                                final_model_path = res
                    except Exception as e:
                        print(f" ❌ Independent TTRL ensemble {run_num+1} failed: {e}")
                        traceback.print_exc(file=sys.stderr)
                successful_paths.append(final_model_path)
                _safe_gpu_clear()
            averaged_path = None
            if len(successful_paths) >= 2:
                print(f"\n=== Averaging {len(successful_paths)} models ===")
                _safe_gpu_clear()
                averaged_path = f"{RELOAD_PATH}_averaged"
                if validate_models_for_averaging(successful_paths):
                    ok = average_model_weights(successful_paths, averaged_path, device='cpu')
                    model_for_infer = averaged_path if ok else successful_paths[0]
                    if ok:
                        print(f"✅ Averaging successful -> {averaged_path}")
                        cleanup_ensemble_models(successful_paths, keep_averaged=True)
                    else:
                        print(f"❌ Averaging failed. Using first successful model.")
                else:
                    print(f"❌ Model validation failed. Using first successful model.")
                    model_for_infer = successful_paths[0]
            elif len(successful_paths) == 1:
                print(f"⚠️ Only one successful TTT model. Using it directly: {successful_paths[0]}")
                model_for_infer = successful_paths[0]
            else:
                print(f"❌ No successful TTT models. Using original: {model_path_current}")
                model_for_infer = model_path_current
            print("\n=== Inference Phase (single run with best/averaged model) ===")
            run_stats = {"start_time": time.time(), "ttt_items": len(successful_paths), "inference_items": 0, "active_tasks_before": len(active_task_keys), "raw_outputs": 0, "parsed_outputs": 0, "valid_outputs": 0}
            data_for_keys = {k: all_task_data[k] for k in active_task_keys if k in all_task_data}
            target_inf = _S('target_total_inference_items', 'inference', 0)
            max_in, max_tg = _S('max_input_length', 'general', 2048), _S('max_target_length', 'general', 512)
            enable_tf = _S('enable_token_filtering', 'general', True)
            early_tf = _S('filter_tokens_early', 'general', True)
            aug_limits = {'max_ttt_augs_per_task': 0, 'max_inference_augs_per_task': scaling_cfg.get('max_inference_augs_per_task', 50)}
            _, inf_data, ds_stats = make_datasets(data_for_keys, list(data_for_keys.keys()), 0, target_inf, max_in, max_tg, model_path_current, airv_enabled_for_model=airv_enabled, augmentation_limits=aug_limits, filter_tokens_early=early_tf, enable_token_filtering=enable_tf)
            update_augmentation_stats(global_aug_stats, ds_stats)
            inf_payload = {k: v for k, v in inf_data.items() if k in active_task_keys and v.get('tasks')}
            if inf_payload:
                run_stats["inference_items"] = sum(len(v.get('tasks', [])) for v in inf_payload.values())
                print(f"Running inference on {len(inf_payload)} tasks with averaged/best model...")
                inf_settings = build_inference_settings(current_model_settings, model_path_current, airv_enabled)
                raw_pred = predict_distributed(model_for_infer, inf_payload, list(inf_payload.keys()), inf_settings)
                _safe_gpu_clear()
                # Build per-model aggregate only; rebuild global aggregation explicitly after
                run_delta, _, _ = postprocess_predictions(
                    raw_pred, model_basename, current_model_settings,
                    per_run_predictions, per_model_predictions, aggregated_predictions,
                    model_idx, 0, counters, enable_self_ens, False, averaged_mode=True
                )
                aggregated_predictions = _rebuild_aggregated_predictions(
                    per_model_predictions, model_ensemble_flags, model_idx, all_task_keys_for_submission
                )
                run_stats.update(run_delta)
                del raw_pred
                _safe_gpu_clear()
                print("🔍 Applying confidence-based filtering...")
                active_task_keys, filt = apply_confidence_filter(aggregated_predictions, active_task_keys, current_model_settings, DATA_PATH)
                print(f"Active tasks remaining: {len(active_task_keys)}")
                if filt:
                    global_filter_stats.update({
                        'total_filtering_calls': global_filter_stats['total_filtering_calls'] + 1,
                        'total_tasks_filtered': filt['filtered_total'], 'total_correct_filtered': filt['filtered_correct'],
                        'total_remaining_tasks': filt['remaining_total'], 'total_correct_remaining': filt['remaining_correct']
                    })
                    global_filter_stats['filtering_history'].append({
                        'model': model_basename, 'run': 1, 'stage': 'model_averaging', 'filtered_correct': filt['filtered_correct'],
                        'filtered_total': filt['filtered_total'], 'remaining_correct': filt['remaining_correct'], 'remaining_total': filt['remaining_total'],
                        'current_threshold': filt['current_threshold'], 'optimal_threshold': filt['optimal_threshold']
                    })
                make_submission(aggregated_predictions, all_task_keys_for_submission, SUBMISSION_PATH)
                print(f"✅ Submission updated. Active remaining: {len(active_task_keys)}")
                current_run_logger.log_model_run(logged_model_idx, 0, run_stats)
            else:
                print("No active tasks for inference.")
            current_run_logger.log_model_end(logged_model_idx)
        else:
            print(f"\n📝 Standard Mode: {num_runs} combined TTT+Inference run(s)")
            if model_task_groups:
                group_count = len(model_task_groups)
                schedule = list(range(group_count)) + [0] * (num_runs - group_count) if num_runs > group_count else list(range(group_count))
            else:
                schedule = list(range(num_runs))
            planned_runs = len(schedule)
            scaling_cfg = _S('augmentation_scaling', 'training', {})
            for s_idx, selector in enumerate(schedule):
                run_num = s_idx
                if (time.time() - t0 + BUFFER_TIME) >= TOTAL_TIME:
                    print(f"Time limit during run {run_num+1} for {model_basename}. Stopping.", file=sys.stderr)
                    break
                base_airv = _S('airv_enabled', 'general', True)
                airv_enabled_run = base_airv
                airv_last_only = ens.get('airv_last_cycle_only', False) if iterative_ens else False
                if airv_last_only:
                    airv_enabled_run = (run_num == planned_runs - 1) and base_airv
                low_thr = scaling_cfg.get('low_item_threshold', 10)
                if len(active_task_keys) <= low_thr and (not model_task_groups or s_idx >= len(model_task_groups) - 1):
                    print(f"🎯 Early termination: Active tasks {len(active_task_keys)} <= {low_thr}")
                    break
                run_start = time.time()
                cur_run_keys = model_task_groups[selector] if model_task_groups else active_task_keys
                per_run_predictions[model_idx][run_num] = {k: [] for k in all_task_keys_for_submission}
                if not cur_run_keys:
                    print("No active tasks. Skipping.", file=sys.stderr)
                    break
                data_for_keys = {k: all_task_data[k] for k in cur_run_keys if k in all_task_data}
                need_ttt = ttt_enabled or is_ttrl_enabled(model_path_current)
                target_ttt = _S('target_total_ttt_items', 'training', 0) if need_ttt else 0
                target_inf = _S('target_total_inference_items', 'inference', 0)
                if model_task_groups:
                    share = len(cur_run_keys) / max(1, grouping_total)
                    target_ttt = max(1, int(round(target_ttt * share))) if target_ttt else 0
                    target_inf = max(1, int(round(target_inf * share))) if target_inf else 0
                ttt_mult = scaling_cfg.get('ttt_aug_item_max_multiplier', 1.0)
                inf_mult = scaling_cfg.get('inference_aug_item_max_multiplier', 1.0)
                cur_ttt_cap = int(scaling_cfg.get('max_ttt_augs_per_task', 100) * (ttt_mult ** run_num))
                cur_inf_cap = int(scaling_cfg.get('max_inference_augs_per_task', 50) * (inf_mult ** run_num))
                print(f"Run {run_num+1} caps: TTT={cur_ttt_cap}, Inference={cur_inf_cap}")
                if run_num > 0 and scaling_cfg.get('scale_targets_with_tasks', True):
                    ratio = len(active_task_keys) / len(all_task_keys_loaded)
                    sf = scaling_cfg.get('target_scaling_factor', 0.7)
                    min_tt = scaling_cfg.get('min_total_targets', 1000)
                    target_ttt = max(min_tt, int(target_ttt * ratio * sf)) if target_ttt else 0
                    target_inf = max(min_tt, int(target_inf * ratio * sf)) if target_inf else 0
                    print(f"Scaled targets for run {run_num+1}: TTT={target_ttt}, Inference={target_inf}")
                max_in, max_tg = _S('max_input_length', 'general', 2048), _S('max_target_length', 'general', 512)
                enable_tf = _S('enable_token_filtering', 'general', True)
                early_tf = _S('filter_tokens_early', 'general', True)
                aug_limits = {'max_ttt_augs_per_task': cur_ttt_cap, 'max_inference_augs_per_task': cur_inf_cap}
                ttt_items, inf_data, ds_stats = make_datasets(
                    data_for_keys,
                    list(data_for_keys.keys()),
                    target_ttt,
                    target_inf,
                    max_in,
                    max_tg,
                    model_path_current,
                    airv_enabled_for_model=airv_enabled_run,
                    augmentation_limits=aug_limits,
                    filter_tokens_early=early_tf,
                    enable_token_filtering=enable_tf,
                )
                # Apply refine training transformation if enabled and not TPU
                if not DISABLE_REFINEMENT:
                    ttt_items = apply_refine_training(ttt_items, model_path_current)
                update_augmentation_stats(global_aug_stats, ds_stats)
                run_stats = {"start_time": run_start, "ttt_items": len(ttt_items or []), "inference_items": sum(len(v.get('tasks', [])) for v in inf_data.values()), "active_tasks_before": len(cur_run_keys), "raw_outputs": 0, "parsed_outputs": 0, "valid_outputs": 0}
                if iterative_ens:
                    if task_group_size and task_group_size > 0:
                        if alt_state['next_use_original'] or not os.path.exists(RELOAD_PATH):
                            start_model = model_path_current
                            alt_state['next_use_original'] = False
                            if os.path.exists(RELOAD_PATH) and not PRESERVE_FINETUNED_MODEL:
                                print(f"🔧 Cleaning stale fine-tuned directory: {RELOAD_PATH}")
                                cleanup_directories([RELOAD_PATH])
                            os.makedirs(RELOAD_PATH, exist_ok=True)
                            with open(os.path.join(RELOAD_PATH, 'BASE_MODEL_SOURCE.txt'), 'w') as fh:
                                fh.write(f"run={run_num+1}\nbase_model_path={start_model}\ntimestamp={datetime.utcnow().isoformat()}Z\n")
                        else:
                            start_model = RELOAD_PATH
                            alt_state['next_use_original'] = True
                            print(f"🔁 Using FINE-TUNED base for run {run_num+1}: {start_model}")
                    else:
                        start_model = model_path_current if run_num == 0 else (RELOAD_PATH if os.path.exists(RELOAD_PATH) else model_path_current)
                else:
                    start_model = model_path_current
                model_for_run = start_model
                if model_scaling_enabled and scaling_collector is not None:
                    if not zero_shot_logged:
                        try:
                            _run_scaling_inference_phase(
                                'zero_shot',
                                model_path_current,
                                current_model_settings,
                                all_task_data,
                                all_task_keys_for_submission,
                                active_task_keys,
                                scaling_collector,
                                current_run_logger,
                                repo_state,
                                device_summary,
                                world_size,
                                airv_enabled=False,
                                ood_panel_info=ood_panel_info,
                            )
                            zero_shot_logged = True
                        except Exception as exc:
                            print(f"⚠️ Zero-shot scaling phase failed: {exc}")
                    if not airv_only_logged and airv_enabled:
                        try:
                            _run_scaling_inference_phase(
                                'airv_only',
                                model_path_current,
                                current_model_settings,
                                all_task_data,
                                all_task_keys_for_submission,
                                active_task_keys,
                                scaling_collector,
                                current_run_logger,
                                repo_state,
                                device_summary,
                                world_size,
                                airv_enabled=True,
                                ood_panel_info=ood_panel_info,
                            )
                            airv_only_logged = True
                        except Exception as exc:
                            print(f"⚠️ AIRV-only scaling phase failed: {exc}")
                if ttt_enabled and ttt_items and not model_basename.startswith('local-dummy'):
                    print("Preparing TTT dataset...")
                    train_ds, _ = prep_ttt_dataset(ttt_items, TEST_SIZE)
                    if len(train_ds) > 0:
                        print(f"Starting TTT with {len(train_ds)} examples...")
                        error_tracker['total_training_attempts'] += 1
                        train_metrics = None
                        args = {k: _S(k, 'training') for k in ['learning_rate', 'weight_decay', 'num_train_epochs', 'gradient_accumulation_steps', 'logging_steps', 'dataloader_num_workers', 'trainable_layer_patterns', 'label_smoothing', 'loss_variant', 'focal_gamma', 'focal_alpha', 'eos_weight', 'position_weight_scheme', 'position_weight_max'] if _S(k, 'training') is not None}
                        args.update({k: _S(k, 'general') for k in ['max_input_length', 'max_target_length'] if _S(k, 'general') is not None})
                        use_bf16 = _S('use_bf16', 'training', False)
                        use_fp16 = _S('use_fp16', 'training', False)
                        args.update({
                            'use_mixed_precision': (use_bf16 or use_fp16), 'use_bf16': use_bf16, 'use_fp16': use_fp16,
                            'use_gradient_checkpointing': _S('gradient_checkpointing', 'training', False),
                            'per_device_train_batch_size': _S('train_batch_size', 'training', 1),
                            'use_torch_compile': _S('use_torch_compile', 'training', False),
                            'seed': int(time.time() * 1000) % 100000, 'warmup_ratio': _S('warmup_ratio', 'training', 0.1), 'save_steps': 10000, 'eval_steps': 10000,
                            'tokenizer_dropout_enabled': _S('tokenizer_dropout', 'general', {}).get('train', {}).get('enabled', False),
                            'tokenizer_dropout_rate': _S('tokenizer_dropout', 'general', {}).get('train', {}).get('rate', 0.1),
                            'enable_token_filtering': enable_tf, 'filter_tokens_early': early_tf,
                        })
                        try:
                            # Add logging context if available
                            tr_log_dir = os.environ.get('ARC_TRAINING_LOG_DIR') or (os.environ.get('ARC_LOG_DIR') and os.path.join(os.environ.get('ARC_LOG_DIR'), 'training_logs'))
                            if tr_log_dir:
                                args['log_dir'] = tr_log_dir
                            if hasattr(current_run_logger, 'run_id'):
                                args['run_id'] = current_run_logger.run_id
                            train_metrics = train_distributed(start_model, train_ds, RELOAD_PATH, args)
                            if train_metrics:
                                ttft_train_metrics = train_metrics
                            model_for_run = RELOAD_PATH
                            print("TTT successful. Using:", RELOAD_PATH)
                            if is_ttrl_enabled(model_path_current):
                                print("🎯 Starting TTRL phase ...")
                                work_dir = os.path.abspath(os.path.join(os.path.dirname(RELOAD_PATH), "ttrl_work"))
                                df = train_ds.to_pandas() if hasattr(train_ds, 'to_pandas') else None
                                if df is not None and {'prompt', 'correct_answer'}.issubset(df.columns):
                                    df = ensure_task_ids(df, model_path_current, len(cur_run_keys))
                                    res = run_ttrl(start_model, RELOAD_PATH, df, work_dir)
                                    if res:
                                        model_for_run = res
                                else:
                                    print("⚠️ TTRL skipped: missing columns.")
                            if model_scaling_enabled and scaling_collector is not None and not ttft_only_logged:
                                try:
                                    _run_scaling_inference_phase(
                                        'ttft_only',
                                        model_for_run,
                                        current_model_settings,
                                        all_task_data,
                                        all_task_keys_for_submission,
                                        active_task_keys,
                                        scaling_collector,
                                        current_run_logger,
                                        repo_state,
                                        device_summary,
                                        world_size,
                                        airv_enabled=False,
                                        extra_metrics=ttft_train_metrics,
                                        ttft_task_rows=_build_ttft_task_rows(ttt_items, ttft_train_metrics),
                                        ood_panel_info=ood_panel_info,
                                    )
                                    ttft_only_logged = True
                                except Exception as exc:
                                    print(f"⚠️ TTFT-only scaling phase failed: {exc}")
                        except Exception as e:
                            msg = f"TTT failed for {model_basename}: {e}"
                            print(msg, file=sys.stderr)
                            traceback.print_exc(file=sys.stderr)
                            error_tracker['training_errors'].append({'model': model_basename, 'run': run_num+1, 'error': msg, 'timestamp': time.time()})
                            error_tracker['current_run_errors'].append(f"Training: {msg}")
                            ttft_train_metrics = None
                            model_for_run = model_path_current
                        _safe_gpu_clear()
                    else:
                        print("TTT dataset empty. Skipping fine-tuning.", file=sys.stderr)
                if ((not ttt_enabled) or (model_for_run == start_model)) and is_ttrl_enabled(model_path_current) and not model_basename.startswith('local-dummy'):
                    print("🎯 Starting independent TTRL ...")
                    try:
                        work_dir = os.path.abspath(os.path.join(os.path.dirname(RELOAD_PATH), "ttrl_work"))
                        df = ttt_items_to_df(ttt_items)
                        if df is not None and {'prompt', 'correct_answer'}.issubset(df.columns):
                            df = ensure_task_ids(df, model_path_current, len(cur_run_keys))
                            res = run_ttrl(model_path_current, model_path_current, df, work_dir)
                            if res:
                                model_for_run = res
                        else:
                            print("⚠️ Independent TTRL skipped: no proper dataset.")
                    except Exception as e:
                        print(f"❌ Independent TTRL failed: {e}")
                        traceback.print_exc(file=sys.stderr)
                    _safe_gpu_clear()
                inf_payload = {k: v for k, v in inf_data.items() if k in active_task_keys and v.get('tasks')}
                if inf_payload:
                    if model_basename.startswith('local-dummy'):
                        print("Dummy model: generating mock predictions...")
                        raw_pred = {k: [{'texts': ["5 2 2 01 01 10", "5 2 2 01 10 01"], 'decoder': {'geom_name': 'identity', 'colmap_inv': {0: 0, 1: 1}}}, {'texts': ["5 2 2 01 01 10", "5 2 2 01 10 01"], 'decoder': {'geom_name': 'rot180', 'colmap_inv': {0: 0, 1: 1}}}] for k in inf_payload.keys()}
                    else:
                        print(f"Running inference on {len(inf_payload)} active tasks...")
                        inf_settings = build_inference_settings(current_model_settings, model_path_current, airv_enabled_run)
                        try:
                            error_tracker['total_inference_attempts'] += 1
                            raw_pred = predict_distributed(model_for_run, inf_payload, list(inf_payload.keys()), inf_settings)
                        except Exception as e:
                            msg = f"Inference failed for {model_basename}: {e}"
                            print(f"🔴 {msg}", file=sys.stderr)
                            traceback.print_exc(file=sys.stderr)
                            error_tracker['inference_errors'].append({'model': model_basename, 'run': run_num+1, 'error': msg, 'timestamp': time.time()})
                            error_tracker['current_run_errors'].append(f"Inference: {msg}")
                            raw_pred = {}
                        _safe_gpu_clear()
                    print(f"Post-processing {sum(len(v) for v in raw_pred.values())} augmented predictions ...")
                    # Build per-model aggregate only; rebuild global aggregation explicitly after
                    run_delta, _, _ = postprocess_predictions(
                        raw_pred, model_basename, current_model_settings,
                        per_run_predictions, per_model_predictions, aggregated_predictions,
                        model_idx, run_num, counters, enable_self_ens, False
                    )
                    aggregated_predictions = _rebuild_aggregated_predictions(
                        per_model_predictions, model_ensemble_flags, model_idx, all_task_keys_for_submission
                    )
                    run_stats.update(run_delta)
                    del raw_pred
                    _safe_gpu_clear()
                else:
                    print("No inference data; skipping inference.")
                grouped_alt = iterative_ens and task_group_size and task_group_size > 0
                if not grouped_alt and model_for_run == RELOAD_PATH and os.path.exists(RELOAD_PATH):
                    if not PRESERVE_FINETUNED_MODEL:
                        print(f"Cleaning fine-tuned model directory: {RELOAD_PATH}")
                        cleanup_directories([RELOAD_PATH])
                    else:
                        print(f"🔒 PRESERVE_FINETUNED_MODEL=True; keeping {RELOAD_PATH}")
                print("Updating submission...")
                make_submission(aggregated_predictions, all_task_keys_for_submission, SUBMISSION_PATH)
                print(f"\n📊 Scoring progress after Run {run_num+1} ...")
                run_aug_meta = {"total_model_outputs": counters['total_raw'], "unparseable_outputs": counters['total_raw'] - counters['total_parsed'], "run_info": f"Model {model_basename}, Run {run_num+1}/{num_runs}"}
                run_log_data = current_run_logger.run_data
                inter = score_if_solutions_available(
                    SUBMISSION_PATH,
                    DATA_PATH,
                    all_task_keys_loaded,
                    run_aug_meta,
                    run_log_data,
                    aggregated_predictions,
                    skip_visuals=model_scaling_enabled,
                )
                if inter:
                    overall = inter.get('overall_stats', {})
                    overall_score = overall.get('overall_top2_score', 0.0)
                    task_results = inter.get('task_results', [])
                    solved = sum(1 for t in task_results if t.get('task_score', 0) > 0)
                    total_tasks = overall.get('total_tasks', len(all_task_keys_loaded))
                    score_delta = overall_score - last_score
                    solved_delta = solved - last_solved
                    print(f"🎯 Current Score: {overall_score:.3f} ({score_delta:+.3f}) | Solved: {solved}/{total_tasks} ({solved_delta:+d}) ({solved/total_tasks*100:.1f}%)")
                    run_errors = error_tracker['current_run_errors'].copy()
                    error_tracker['current_run_errors'].clear()
                    progress_log.append({'checkpoint': f"Model {model_basename} Run {run_num+1}", 'score': overall_score, 'score_delta': score_delta, 'solved': solved, 'solved_delta': solved_delta, 'total': total_tasks, 'active_remaining': len(active_task_keys), 'time_elapsed': time.time() - t0, 'errors': run_errors, 'has_errors': len(run_errors) > 0})
                    last_score, last_solved = overall_score, solved
                else:
                    print("📝 No scoring available")
                if active_task_keys:
                    active_task_keys, filt = apply_confidence_filter(aggregated_predictions, active_task_keys, current_model_settings, DATA_PATH)
                    if filt:
                        global_filter_stats['total_filtering_calls'] += 1
                        global_filter_stats['total_tasks_filtered'] = filt['filtered_total']
                        global_filter_stats['total_correct_filtered'] = filt['filtered_correct']
                        global_filter_stats['total_remaining_tasks'] = filt['remaining_total']
                        global_filter_stats['total_correct_remaining'] = filt['remaining_correct']
                        entry = {'model': model_basename, 'run': run_num+1, 'stage': 'post_scoring', 'filtered_correct': filt['filtered_correct'], 'filtered_total': filt['filtered_total'], 'remaining_correct': filt['remaining_correct'], 'remaining_total': filt['remaining_total'], 'current_threshold': filt['current_threshold'], 'optimal_threshold': filt['optimal_threshold']}
                        if 'vote_counts' in filt:
                            entry['vote_counts'] = filt['vote_counts']
                        global_filter_stats['filtering_history'].append(entry)
                run_dur = time.time() - run_start
                run_stats["duration"] = run_dur
                run_stats["active_tasks_after"] = len(active_task_keys)
                if inter:
                    run_stats["score"] = overall.get('overall_top2_score', 0)
                    run_stats["solved_tasks"] = sum(1 for t in task_results if t.get('task_score', 0) > 0)
                    run_stats["total_tasks"] = overall.get('total_tasks', 0)
                current_run_logger.log_model_run(logged_model_idx, run_num + 1, run_stats)
                session_logger.log_run_completion(run_stats.get("score", 0), {'model': model_basename, 'run_number': run_num + 1, 'duration': run_dur, 'solved_tasks': run_stats.get("solved_tasks", 0), 'total_tasks': run_stats.get("total_tasks", 0), 'active_tasks_remaining': len(active_task_keys)})
                print(f"Run {run_num+1} complete in {run_dur:.1f}s | elapsed {time.time() - t0:.1f}s | active remaining {len(active_task_keys)}")
            current_run_logger.log_model_end(logged_model_idx)
        print(f"\n🎯 SCORING SUMMARY AFTER MODEL {model_idx+1}/{len(MODEL_PATHS)}: {model_basename}\n{'=' * 60}")
        model_aug_meta = {"total_model_outputs": counters['total_raw'], "unparseable_outputs": counters['total_raw'] - counters['total_parsed'], "model_info": f"After all runs for {model_basename}"}
        run_log_data = current_run_logger.run_data
        mres = score_if_solutions_available(
            SUBMISSION_PATH,
            DATA_PATH,
            all_task_keys_loaded,
            model_aug_meta,
            run_log_data,
            aggregated_predictions,
            skip_visuals=model_scaling_enabled,
        )
        if mres:
            overall = mres.get('overall_stats', {})
            score = overall.get('overall_top2_score', 0.0)
            top1_score = overall.get('overall_top1_score')
            task_res = mres.get('task_results', [])
            solved = sum(1 for t in task_res if t.get('task_score', 0) > 0)
            total_tasks = overall.get('total_tasks', len(all_task_keys_loaded))
            print(f"🏆 Final Score: {score:.3f}\n✅ Tasks Solved: {solved}/{total_tasks} ({solved/total_tasks*100:.1f}%)\n🔄 Active Remaining: {len(active_task_keys)}\n{'=' * 60}")
        else:
            top1_score = None
            score = None
            solved = None
            total_tasks = None
            print("📝 No scoring available for this model\n{'=' * 60}")
        if model_scaling_enabled and scaling_collector is not None and ttft_phase_context is not None:
            try:
                scaling_collector.start_phase(ttft_phase_context)
            except Exception as exc:
                print(f"⚠️ Scaling TTFT phase start failed: {exc}")
            else:
                phase_end = time.time()
                devices_per_host = device_summary.get('devices_per_host')
                host_count = None
                try:
                    if devices_per_host and devices_per_host > 0:
                        host_count = max(1, world_size // devices_per_host)
                except Exception:
                    host_count = None
                metrics_row = {
                    'time_start': ttft_phase_context.time_start,
                    'time_end': phase_end,
                    'commit_sha': repo_state.get('commit_sha'),
                    'git_branch': repo_state.get('git_branch'),
                    'git_dirty': repo_state.get('git_dirty'),
                    'host_count': host_count,
                    'devices_per_host': devices_per_host,
                    'world_size': world_size,
                    'device_type': device_summary.get('device_type'),
                    'vram_gb': device_summary.get('vram_gb'),
                    'driver_version': device_summary.get('driver_version'),
                    'cuda_rocm_xla_version': device_summary.get('cuda_rocm_xla_version'),
                    'scaling_enabled': True,
                    'scaling_phases': 'ttft_airv',
                    'model_name': model_basename,
                    'ttt_enabled': ttt_enabled,
                    'airv_enabled': airv_enabled,
                    'items_solved': solved,
                    'items_scored': total_tasks,
                    'items_failed': (total_tasks - solved) if (total_tasks is not None and solved is not None) else None,
                    'top1_pass': top1_score,
                    'top2_pass': score,
                    'beam_size': _S('num_beams', 'inference', 1),
                    'temperature': _S('temperature', 'inference', None),
                    'top_p': _S('top_p', 'inference', None),
                    'dataset_mixture_json': json.dumps({}),
                    'delta_vs_prev_phase_json': json.dumps({}),
                    'determinism_flags_json': json.dumps({'beam_size': _S('num_beams', 'inference', 1)}),
                    'shape_metadata_json': json.dumps({'model_type': _S('model_type', 'general', 'seq2seq')}),
                    'precision_metadata_json': json.dumps({
                        'use_bf16': _S('use_bf16', 'training', False),
                        'use_fp16': _S('use_fp16', 'training', False),
                    }),
                }
                if ttft_train_metrics:
                    for key, value in ttft_train_metrics.items():
                        if key in SCALING_CSV_COLUMNS and value is not None:
                            metrics_row[key] = value
                ood_metrics_final = {}
                if ood_panel_info:
                    ood_metrics_final = _evaluate_ood_panel(
                        'ttft_airv',
                        model_path_current,
                        current_model_settings,
                        ood_panel_info,
                        airv_enabled=airv_enabled,
                        baseline_score=score,
                    )
                    if ood_metrics_final.get('ood_panel_loss') is not None:
                        metrics_row['ood_panel_loss'] = ood_metrics_final['ood_panel_loss']
                    if ood_metrics_final.get('ood_offset_vs_indist') is not None:
                        metrics_row['ood_offset_vs_indist'] = ood_metrics_final['ood_offset_vs_indist']
                summary_payload = {
                    'run_id': current_run_logger.run_id,
                    'phase': 'ttft_airv',
                    'model': model_basename,
                    'items_solved': solved,
                    'items_scored': total_tasks,
                    'score_top2': score,
                    'duration_s': phase_end - ttft_phase_context.time_start,
                    'ood_panel_loss': ood_metrics_final.get('ood_panel_loss') if ood_metrics_final else None,
                }
                final_ttft_rows = _build_ttft_task_rows(ttt_items, ttft_train_metrics) if ttft_train_metrics else None
                try:
                    scaling_collector.finalize_phase(metrics_row, summary=summary_payload, ttft_tasks=final_ttft_rows)
                except Exception as exc:
                    print(f"⚠️ Scaling metrics finalize failed: {exc}")
    print("\n" + "="*70 + "\nALL MODEL PROCESSING COMPLETE\n" + "="*70)

    # Print scaling CSV data to logs for harvesting
    if SCALING_ENABLED and scaling_collector is not None:
        try:
            scaling_collector.print_csv_to_logs()
        except Exception as exc:
            print(f"⚠️ Failed to print CSV data to logs: {exc}")

    total_time = time.time() - t0
    print(f"Total execution time: {total_time:.1f}s\nActive tasks remaining: {len(active_task_keys)}\nFinal submission: {SUBMISSION_PATH}")
    # Optional refine-after-vote enhancement before final submission
    refine_stage_info = None
    try:
        # Use per-config settings to control refine-after-vote
        if MODEL_PATHS and not DISABLE_REFINEMENT:
            refine_source, rfv = select_refine_after_vote_source(MODEL_PATHS, MODEL_SETTINGS)
            default_model = refine_source or MODEL_PATHS[0]
            if rfv.get('enabled', False):
                refine_model_path = resolve_refine_model_path(rfv, default_model)
                # Determine steps: prefer refine_after_vote.iterative_steps, else training.refine.iterative_steps
                steps = int(rfv.get('iterative_steps') or (MODEL_SETTINGS.get(refine_model_path, {}) or {}).get('training', {}).get('refine', {}).get('iterative_steps', 2))
                top_k = int(rfv.get('top_k', 1))
                print(f"\n🔧 Refine-After-Vote enabled: refining top-{top_k} per task using {os.path.basename(refine_model_path)} (steps={steps})")
                refine_stage_info = {
                    'model_path': refine_model_path,
                    'top_k': top_k,
                    'steps': steps,
                    'start_time': time.time(),
                    'run_logger_idx': None,
                    'result': None,
                    'duration': 0.0,
                }
                if current_run_logger is not None:
                    refine_stage_info['run_logger_idx'] = current_run_logger.log_model_start(
                        'refine_after_vote',
                        {
                            'stage': 'refine_after_vote',
                            'refine_model': refine_model_path,
                            'top_k': top_k,
                            'steps': steps,
                        }
                    )
                session_logger.log_custom_event(
                    'refine_after_vote_start',
                    f"Refining with {os.path.basename(refine_model_path)}",
                    {
                        'model_path': refine_model_path,
                        'top_k': top_k,
                        'steps': steps,
                    }
                )
                refine_result = refine_after_vote_enhancement(
                    aggregated_predictions,
                    all_task_data,
                    refine_model_path,
                    top_k=top_k,
                    steps=steps,
                    rfv_settings=rfv,
                )
                refine_stage_info['duration'] = time.time() - refine_stage_info['start_time']
                refine_stage_info['result'] = refine_result or {}
    except Exception as e:
        print(f"[Refine-After-Vote] Error: {e}")
    make_submission(aggregated_predictions, all_task_keys_for_submission, SUBMISSION_PATH)
    print("Submission generation finished.\n--- Final Post-processing Stats (All Runs) ---")
    print(f"Total raw model outputs: {counters['total_raw']}")
    if counters['total_raw'] > 0:
        parse_perc = counters['total_parsed'] / counters['total_raw'] * 100
        dec_total_perc = counters['total_valid'] / counters['total_raw'] * 100
        print(f"Parsed by output_to_grid: {counters['total_parsed']} ({parse_perc:.2f}%)\nDecoded & validated (of total raw): {counters['total_valid']} ({dec_total_perc:.2f}%)")
    else:
        print(f"Parsed by output_to_grid: {counters['total_parsed']}\nDecoded & validated: {counters['total_valid']}")
    overall_stats = {"total_raw_outputs": counters['total_raw'], "total_parsed_outputs": counters['total_parsed'], "total_valid_outputs": counters['total_valid']}
    current_run_logger.log_overall_stats(overall_stats)
    task_stats = {"total_tasks_loaded": len(all_task_keys_loaded), "active_tasks_remaining": len(active_task_keys), "tasks_processed": len(all_task_keys_loaded) - len(active_task_keys)}
    current_run_logger.log_task_stats(task_stats)
    granular_data = {'per_run_predictions': per_run_predictions, 'per_model_predictions': per_model_predictions, 'model_paths_for_tracking': model_paths_for_tracking, 'ensemble_settings_per_model': [get_ensemble_settings(mp) for mp in model_paths_for_tracking]}
    aug_meta = {
        "total_model_outputs": counters['total_raw'],
        "unparseable_outputs": counters['total_raw'] - counters['total_parsed'],
        "total_augmentations_generated": global_aug_stats['total_augmentations_generated'],
        "successful_augmentations": global_aug_stats['successful_augmentations'],
        "failed_augmentations": global_aug_stats['failed_augmentations'],
        "augmentation_type_breakdown": global_aug_stats['augmentation_type_breakdown'],
        "parsing_error_breakdown": {
            "empty_output": counters['total_raw'] - counters['total_parsed'],
            "invalid_format": 0,
            "grid_validation_failed": counters['total_parsed'] - counters['total_valid'],
        },
        "filtering_stats": global_filter_stats,
    }
    if refine_stage_info:
        rs = refine_stage_info
        result_stats = rs.get('result') or {}
        aug_meta['refine_after_vote'] = {
            'model_path': rs.get('model_path'),
            'model_name': os.path.basename(rs.get('model_path', '')) if rs.get('model_path') else None,
            'top_k': rs.get('top_k'),
            'steps': rs.get('steps'),
            'duration_seconds': rs.get('duration', 0.0),
            'refined_predictions': result_stats.get('refined_predictions', 0),
            'affected_tasks': result_stats.get('affected_tasks', 0),
        }
    run_log_data = current_run_logger.run_data
    sres = score_if_solutions_available(
        SUBMISSION_PATH,
        DATA_PATH,
        all_task_keys_loaded,
        aug_meta,
        run_log_data,
        aggregated_predictions,
        granular_scoring_data=granular_data,
        skip_visuals=bool(scaling_collector),
    )
    if sres:
        if refine_stage_info:
            overall = sres.get('overall_stats', {})
            task_results = sres.get('task_results', [])
            score = overall.get('overall_top2_score', 0.0)
            solved = sum(1 for t in task_results if t.get('task_score', 0) > 0)
            total_tasks = overall.get('total_tasks', len(all_task_keys_loaded))
            score_delta = score - last_score
            solved_delta = solved - last_solved
            checkpoint_name = f"Refine {os.path.basename(refine_stage_info['model_path'])}" if refine_stage_info.get('model_path') else "Refine-After-Vote"
            progress_log.append({
                'checkpoint': checkpoint_name,
                'score': score,
                'score_delta': score_delta,
                'solved': solved,
                'solved_delta': solved_delta,
                'total': total_tasks,
                'active_remaining': len(active_task_keys),
                'time_elapsed': time.time() - t0,
                'errors': [],
                'has_errors': False,
            })
            last_score, last_solved = score, solved
            if refine_stage_info.get('run_logger_idx') is not None:
                refine_run_stats = {
                    'start_time': refine_stage_info.get('start_time'),
                    'duration': refine_stage_info.get('duration', 0.0),
                    'active_tasks_after': len(active_task_keys),
                    'score': score,
                    'solved_tasks': solved,
                    'total_tasks': total_tasks,
                    'final_score': score,
                    'final_solved': solved,
                }
                current_run_logger.log_model_run(refine_stage_info['run_logger_idx'], 'refine', refine_run_stats)
                current_run_logger.log_model_end(refine_stage_info['run_logger_idx'])
            session_logger.log_custom_event(
                'refine_after_vote_complete',
                'Refine stage completed',
                {
                    'score': score,
                    'solved': solved,
                    'total_tasks': total_tasks,
                    'duration_seconds': refine_stage_info.get('duration', 0.0),
                }
            )
        current_run_logger.log_scoring_results(sres)
    elif refine_stage_info:
        if refine_stage_info.get('run_logger_idx') is not None:
            refine_run_stats = {
                'start_time': refine_stage_info.get('start_time'),
                'duration': refine_stage_info.get('duration', 0.0),
                'active_tasks_after': len(active_task_keys),
            }
            current_run_logger.log_model_run(refine_stage_info['run_logger_idx'], 'refine', refine_run_stats)
            current_run_logger.log_model_end(refine_stage_info['run_logger_idx'])
        session_logger.log_custom_event(
            'refine_after_vote_complete',
            'Refine stage completed without scoring',
            {
                'duration_seconds': refine_stage_info.get('duration', 0.0),
                'reason': 'scoring_unavailable',
            }
        )
    if progress_log:
        print("\n" + "="*90 + "\n📊 PROGRESS SUMMARY TABLE\n" + "="*90)
        print(f"{'Checkpoint':<25} {'Score':<8} {'Delta':<8} {'Solved':<8} {'Delta':<6} {'Active':<7} {'Time(s)':<8} {'Status':<9}")
        print("-"*90)
        total_errors = 0
        for e in progress_log:
            checkpoint = e['checkpoint'][:24]
            score = f"{e['score']:.3f}"
            sdelta = f"{e['score_delta']:+.3f}" if e['score_delta'] != 0 else "+0.000"
            solved = f"{e['solved']}/{e['total']}"
            sdd = f"{e['solved_delta']:+d}" if e['solved_delta'] != 0 else "+0"
            active = str(e['active_remaining'])
            t = f"{e['time_elapsed']:.1f}"
            status = "❌ ERROR" if e.get('has_errors', False) else "✅ OK"
            if e.get('has_errors', False):
                total_errors += 1
            print(f"{checkpoint:<25} {score:<8} {sdelta:<8} {solved:<8} {sdd:<6} {active:<7} {t:<8} {status}")
        print("="*90)
        if len(progress_log) > 1:
            total_score_gain = progress_log[-1]['score'] - progress_log[0]['score']
            total_solved_gain = progress_log[-1]['solved'] - progress_log[0]['solved']
            success_rate = ((len(progress_log) - total_errors) / len(progress_log)) * 100
            print(f"🚀 Total Progress: Score +{total_score_gain:.3f} | Tasks +{total_solved_gain} | Time {progress_log[-1]['time_elapsed']:.1f}s")
            print(f"📈 Success Rate: {success_rate:.1f}% ({len(progress_log) - total_errors}/{len(progress_log)}) | Errors: {total_errors}")
            if total_errors > 0:
                print("\n⚠️ ERROR SUMMARY:")
                print(f" Training Errors: {len(error_tracker['training_errors'])}\n Inference Errors: {len(error_tracker['inference_errors'])}")
                recent = [f"{e['checkpoint']}: {x}" for e in progress_log if e.get('has_errors') for x in e.get('errors', [])][-3:]
                if recent:
                    print(" Recent Errors:")
                    for line in recent:
                        print(f" • {line}")
        try:
            csv_dir = Path(getattr(current_run_logger, 'logs_dir', 'run_logs'))
            csv_dir.mkdir(parents=True, exist_ok=True)
            csv_path = csv_dir / f"{getattr(current_run_logger, 'run_id', 'run')}_progress.csv"
            with csv_path.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['checkpoint', 'score', 'score_delta', 'solved', 'solved_delta', 'active', 'time_seconds', 'status'])
                for e in progress_log:
                    writer.writerow([
                        e['checkpoint'],
                        f"{e['score']:.3f}",
                        f"{e['score_delta']:+.3f}",
                        f"{e['solved']}/{e['total']}",
                        f"{e['solved_delta']:+d}",
                        e['active_remaining'],
                        f"{e['time_elapsed']:.1f}",
                        'ERROR' if e.get('has_errors') else 'OK',
                    ])
            print(f"🗂️ Progress summary CSV saved to {csv_path}")
        except Exception as csv_err:
            print(f"⚠️ Failed to write progress summary CSV: {csv_err}")
        print("="*90)
    current_run_logger.finalize_run("completed")
    try:
        _export_scaling_artifacts(current_run_logger.run_id)
    except Exception as export_err:
        print(f"⚠️ Failed to stage scaling artifacts locally: {export_err}")
    print("\n" + "="*70 + f"\n✅ COMPLETED: {RUN_TITLE}\n🆔 Run ID: {current_run_logger.run_id}\n📁 Run logs: {current_run_logger.run_log_file}")
    scoring_vis_dir = "/kaggle/working/scoring_visualizations" if is_kaggle else "scoring_visualizations"
    if os.path.exists(os.path.join(scoring_vis_dir, "scoring_report.html")):
        port = 8000
        print(f"\n🌐 START WEB SERVER FOR SCORING VISUALIZATIONS:\n cd {scoring_vis_dir}\n python -m http.server {port}\n Then open: http://localhost:{port}/scoring_report.html\n Or use: make serve PORT={port}")
    session_logger.log_custom_event("session_end", "Finalizing session and creating archive")
    zip_path = finalize_session_logger()
    print(f"\n📦 Session archive created: {zip_path}" if zip_path else "\n⚠️ Failed to create session archive")
    print("="*70)
if __name__ == "__main__":
    main()
