"""Utilities for collecting and persisting scaling-run telemetry.

This module provides a lightweight collector that the main pipeline can use to
record per-phase metrics, TTFT per-task statistics, and human-readable
summaries. It intentionally focuses on structure and I/O; callers are expected
to compute the actual metrics before handing them to the collector.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCALING_CSV_COLUMNS: List[str] = [
    "run_id",
    "phase",
    "time_start",
    "time_end",
    "duration_s",
    "commit_sha",
    "git_branch",
    "git_dirty",
    "seed_global",
    "seed_data",
    "seed_ttft",
    "host_count",
    "devices_per_host",
    "world_size",
    "device_type",
    "vram_gb",
    "driver_version",
    "cuda_rocm_xla_version",
    "scaling_enabled",
    "scaling_phases",
    "model_name",
    "param_count_total",
    "param_count_non_embedding",
    "param_count_embeddings",
    "param_count_trainable",
    "num_layers_enc",
    "num_layers_dec",
    "d_model",
    "num_heads",
    "ffn_proj",
    "gated_ffn",
    "checkpoint_source_phase",
    "checkpoint_step",
    "optimizer",
    "lr",
    "betas_or_momentum",
    "weight_decay",
    "grad_clip",
    "grad_ckpt",
    "precision_mode",
    "activation_recompute",
    "tokens_total",
    "tokens_per_step",
    "seq_len_effective_mean",
    "context_length",
    "steps_total",
    "microbatches",
    "global_batch_size_effective",
    "Bcrit_estimate",
    "B_over_Bcrit",
    "throughput_tokens_per_s",
    "examples_per_s",
    "compute_c_raw",
    "compute_cmin",
    "compute_columns_used",
    "Smin_estimate",
    "Emin_estimate",
    "convergence_factor",
    "device_hours",
    "energy_kwh",
    "flops_total_est",
    "tflops_per_device_est",
    "gpu_mem_max_gb",
    "gpu_util_avg_pct",
    "cpu_util_avg_pct",
    "dataset_mixture_json",
    "unique_tokens_seen",
    "epochs_over_unique",
    "dedup_ratio",
    "regime_tag",
    "overfit_ratio_deltaL",
    "alphaN_hat",
    "alphaD_hat",
    "alphaS_hat",
    "alphaB_hat",
    "alpha_fit_ci_json",
    "loss_train_final",
    "loss_train_min",
    "train_loss_first",
    "loss_eval_min",
    "loss_eval_at_min_step",
    "eval_steps",
    "early_stop_reason",
    "grad_norm_mean",
    "grad_norm_std",
    "grad_clip_hit_rate",
    "grad_noise_scale",
    "beam_size",
    "temperature",
    "top_p",
    "determinism_flags_json",
    "airv_enabled",
    "n_augs",
    "dihedral_mode",
    "airv_vote_entropy",
    "airv_consensus_ratio",
    "airv_reverse_map_errors",
    "airv_latency_per_aug_ms",
    "airv_delta_vs_baseline",
    "ttt_enabled",
    "ttft_steps",
    "ttft_tokens",
    "ttft_batch_size",
    "ttft_lr",
    "ttft_time_s",
    "ttft_train_loss_delta",
    "ttft_dataset_examples",
    "ttft_checkpoint_mode",
    "items_scored",
    "items_solved",
    "items_failed",
    "top1_pass",
    "top2_pass",
    "delta_vs_prev_phase_json",
    "ood_panel_loss",
    "ood_offset_vs_indist",
    "seed_variance_est",
    "shape_metadata_json",
    "precision_metadata_json",
]

TTFT_CSV_COLUMNS: List[str] = [
    "run_id",
    "phase",
    "task_id",
    "ttft_steps",
    "ttft_tokens",
    "ttft_time_s",
    "train_loss_first",
    "train_loss_last",
    "early_stop",
    "items_solved_after_ttft",
    "airv_vote_entropy_after_ttft",
    "ttft_dataset_examples",
    "ttft_dataset_unique_tokens",
]

SUMMARY_FILENAME = "summaries.jsonl"
SCALING_CSV_FILENAME = "scaling_metrics.csv"
TTFT_CSV_FILENAME = "ttft_task_metrics.csv"

_TRUTHY_VALUES = {"1", "true", "yes", "on"}


def _is_truthy(value: Optional[str]) -> bool:
    if value is None:
        return False
    return value.strip().lower() in _TRUTHY_VALUES


def _copy_tree(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for root, _, files in os.walk(source):
        root_path = Path(root)
        relative = root_path.relative_to(source)
        target_dir = destination / relative
        target_dir.mkdir(parents=True, exist_ok=True)
        for file_name in files:
            src_file = root_path / file_name
            dst_file = target_dir / file_name
            try:
                shutil.copy2(src_file, dst_file)
            except Exception as err:
                print(f"⚠️ Failed to copy {src_file} -> {dst_file}: {err}")


def stage_scaling_logs(source: Path | str, run_id: str, *, force: bool = False) -> None:
    source_path = Path(source)
    if not source_path.exists() or not source_path.is_dir():
        return
    if _is_truthy(os.environ.get("ARC_SKIP_SKYLOG_STAGE")):
        return

    def _sanitize_component(raw: Optional[str]) -> Optional[str]:
        if not raw:
            return None
        cleaned = raw.strip().strip("/")
        cleaned = cleaned.replace("/", "_")
        return cleaned or None

    task_id = _sanitize_component(os.environ.get("SKYPILOT_TASK_ID"))
    job_id = _sanitize_component(os.environ.get("SKYPILOT_JOB_ID"))
    job_name = _sanitize_component(os.environ.get("SKYPILOT_JOB_NAME") or os.environ.get("SKYPILOT_JOB_LABEL"))
    should_stage = force or task_id is not None or _is_truthy(os.environ.get("ARC_FORCE_SKYLOG_STAGE"))
    should_stage = should_stage or job_id is not None or job_name is not None
    if not should_stage:
        return

    sky_root = Path.home() / "sky_logs"
    try:
        sky_root.mkdir(parents=True, exist_ok=True)
    except Exception as err:
        print(f"⚠️ Unable to prepare sky_logs directory at {sky_root}: {err}")
        return

    destinations: List[Path] = []
    if task_id:
        destinations.append(sky_root / task_id / "scaling")
    if job_id and job_name:
        destinations.append(sky_root / f"{job_id}-{job_name}" / "scaling")
    elif job_id:
        destinations.append(sky_root / job_id / "scaling")
    elif job_name:
        destinations.append(sky_root / job_name / "scaling")

    managed_root = sky_root / "managed_jobs"
    managed_destinations: List[Path] = []
    if job_id or job_name:
        managed_bases: List[str] = []
        if job_id and job_name:
            managed_bases.append(f"{job_id}-{job_name}")
        if job_id:
            managed_bases.append(job_id)
        if job_name:
            managed_bases.append(job_name)
        for base in managed_bases:
            managed_destinations.append(managed_root / base / "scaling")
            if task_id:
                managed_destinations.append(managed_root / base / task_id / "scaling")
    if task_id:
        managed_destinations.append(managed_root / task_id / "scaling")
    destinations.extend(managed_destinations)

    if run_id:
        destinations.append(sky_root / f"{run_id}_scaling")
        destinations.append(managed_root / f"{run_id}_scaling")
    elif force:
        destinations.append(sky_root / "run_scaling")

    unique_destinations: List[Path] = []
    for dest in destinations:
        if dest not in unique_destinations:
            unique_destinations.append(dest)

    for dest in unique_destinations:
        try:
            _copy_tree(source_path, dest)
        except Exception as err:
            print(f"⚠️ Failed to stage scaling logs to {dest}: {err}")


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


def _default_scaling_dir() -> Path:
    base = _expand_path(os.environ.get("ARC_SCALING_LOG_DIR"))
    if base:
        return base

    log_dir = _expand_path(os.environ.get("ARC_LOG_DIR"))
    if log_dir:
        return log_dir / "scaling"

    # Fallback: try to find the actual task directory in /mnt/logs
    task_dir = _find_real_task_dir()
    if task_dir:
        return task_dir / "scaling"

    # Final fallback
    return Path("run_logs") / "scaling"


def _find_real_task_dir() -> Optional[Path]:
    """Find the real task directory when environment variables fail to resolve."""
    logs_base = Path("/mnt/logs")
    if not logs_base.exists():
        return None

    managed_root = logs_base / "managed_jobs"
    candidate_entries: List[tuple[float, Path]] = []
    seen: set[Path] = set()

    def _append_candidate(path: Path) -> None:
        try:
            resolved = path
        except Exception:
            return
        if resolved in seen:
            return
        try:
            if resolved.exists() and resolved.is_dir():
                try:
                    mtime = resolved.stat().st_mtime
                except Exception:
                    mtime = time.time()
                candidate_entries.append((mtime, resolved))
                seen.add(resolved)
        except Exception:
            return

    task_id_raw = os.environ.get("SKYPILOT_TASK_ID")
    if task_id_raw and not _contains_unresolved_template(task_id_raw):
        task_id = task_id_raw.strip().strip("/")
        if task_id:
            _append_candidate(logs_base / task_id)
            _append_candidate(managed_root / task_id)

    job_id = os.environ.get("SKYPILOT_JOB_ID")
    job_name = os.environ.get("SKYPILOT_JOB_NAME") or os.environ.get("SKYPILOT_JOB_LABEL")
    managed_keys: List[str] = []
    if job_id and job_name:
        managed_keys.append(f"{job_id}-{job_name}")
    if job_id:
        managed_keys.append(job_id)
    if job_name:
        managed_keys.append(job_name)
    for key in managed_keys:
        key_clean = key.strip().strip("/")
        if key_clean:
            _append_candidate(logs_base / key_clean)
            _append_candidate(managed_root / key_clean)

    # Look for sky-managed directories (most recent first)
    try:
        for item in logs_base.iterdir():
            if item.is_dir() and item.name.startswith("sky-managed-"):
                _append_candidate(item)
    except Exception:
        pass

    if managed_root.exists():
        try:
            for item in managed_root.iterdir():
                if item.is_dir():
                    _append_candidate(item)
        except Exception:
            pass

    if not candidate_entries:
        return None

    candidate_entries.sort(key=lambda item: item[0], reverse=True)
    return candidate_entries[0][1]


def resolve_task_log_dir() -> Optional[Path]:
    """Public wrapper used by other modules to locate the active task directory."""
    return _find_real_task_dir()


def _contains_unresolved_template(value: str) -> bool:
    """Detect unresolved template placeholders in environment-provided paths."""
    if not value:
        return False
    return ("{{" in value and "}}" in value) or ("${" in value and "}" in value)


@dataclass
class PhaseContext:
    run_id: str
    phase: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    time_start: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, Any]:
        data = {"run_id": self.run_id, "phase": self.phase, **self.metadata}
        data.setdefault("time_start", self.time_start)
        return data


class ScalingMetricsCollector:
    """Collects metrics for scaling-law runs and writes them to disk."""

    def __init__(self, output_dir: Optional[Path | str] = None) -> None:
        self.output_dir = Path(output_dir) if output_dir else _default_scaling_dir()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._scaling_csv = self.output_dir / SCALING_CSV_FILENAME
        self._ttft_csv = self.output_dir / TTFT_CSV_FILENAME
        self._summary_path = self.output_dir / SUMMARY_FILENAME
        self._ensure_header(self._scaling_csv, SCALING_CSV_COLUMNS)
        self._ensure_header(self._ttft_csv, TTFT_CSV_COLUMNS)
        self._current_context: Optional[PhaseContext] = None

    @staticmethod
    def _ensure_header(path: Path, columns: Iterable[str]) -> None:
        if path.exists() and path.stat().st_size > 0:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns))
            writer.writeheader()

    def start_phase(self, context: PhaseContext) -> None:
        self._current_context = context

    def finalize_phase(
        self,
        metrics: Dict[str, Any],
        *,
        summary: Optional[Dict[str, Any]] = None,
        ttft_tasks: Optional[Iterable[Dict[str, Any]]] = None,
    ) -> None:
        if self._current_context is None:
            raise RuntimeError("ScalingMetricsCollector.finalize_phase called before start_phase")
        ctx = self._current_context
        row = self._prepare_row(ctx, metrics)
        self._append_row(self._scaling_csv, SCALING_CSV_COLUMNS, row)
        if summary:
            self._append_summary(summary)
        if ttft_tasks:
            for entry in ttft_tasks:
                enriched = {
                    "run_id": ctx.run_id,
                    "phase": ctx.phase,
                    **entry,
                }
                self._append_row(self._ttft_csv, TTFT_CSV_COLUMNS, enriched)
        self._stage_to_sky_logs(ctx.run_id)
        self._current_context = None

    def _prepare_row(self, context: PhaseContext, metrics: Dict[str, Any]) -> Dict[str, Any]:
        merged = {key: metrics.get(key) for key in SCALING_CSV_COLUMNS}
        base = context.as_dict()
        merged.update({k: base.get(k) for k in SCALING_CSV_COLUMNS if k in base})
        merged.setdefault("time_end", metrics.get("time_end", time.time()))
        if merged["time_end"] in (None, ""):
            merged["time_end"] = time.time()
        if "time_start" not in merged or not merged["time_start"]:
            merged["time_start"] = context.time_start
        if not merged.get("duration_s"):
            merged["duration_s"] = float(merged["time_end"]) - float(merged.get("time_start", context.time_start))
        return merged

    @staticmethod
    def _append_row(path: Path, columns: Iterable[str], row: Dict[str, Any]) -> None:
        ordered = {col: row.get(col) for col in columns}
        with path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns))
            writer.writerow(ordered)

    def _append_summary(self, payload: Dict[str, Any]) -> None:
        payload = dict(payload)
        payload.setdefault("timestamp", time.time())
        with self._summary_path.open("a") as handle:
            handle.write(json.dumps(payload, sort_keys=True))
            handle.write("\n")

    def _stage_to_sky_logs(self, run_id: str) -> None:
        try:
            stage_scaling_logs(self.output_dir, run_id)
        except Exception as err:
            print(f"⚠️ Failed to stage scaling metrics for {run_id}: {err}")

    def last_phase_row(self) -> Optional[Dict[str, Any]]:
        if not self._scaling_csv.exists():
            return None
        with self._scaling_csv.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        return rows[-1] if rows else None

    def print_csv_to_logs(self) -> None:
        """Print CSV data to stdout so it appears in job logs for harvesting."""
        print("\n" + "="*80)
        print("📊 SCALING METRICS CSV DATA (for log harvesting)")
        print("="*80)

        # Print scaling metrics CSV
        if self._scaling_csv.exists() and self._scaling_csv.stat().st_size > 0:
            print(f"\n🔢 SCALING_CSV_START:{SCALING_CSV_FILENAME}")
            with self._scaling_csv.open("r") as f:
                content = f.read().strip()
                if content:
                    print(content)
            print(f"🔢 SCALING_CSV_END:{SCALING_CSV_FILENAME}")

        # Print TTFT task metrics CSV
        if self._ttft_csv.exists() and self._ttft_csv.stat().st_size > 0:
            print(f"\n⏱️ TTFT_CSV_START:{TTFT_CSV_FILENAME}")
            with self._ttft_csv.open("r") as f:
                content = f.read().strip()
                if content:
                    print(content)
            print(f"⏱️ TTFT_CSV_END:{TTFT_CSV_FILENAME}")

        # Print summary JSONL
        if self._summary_path.exists() and self._summary_path.stat().st_size > 0:
            print(f"\n📋 SUMMARY_START:{SUMMARY_FILENAME}")
            with self._summary_path.open("r") as f:
                content = f.read().strip()
                if content:
                    print(content)
            print(f"📋 SUMMARY_END:{SUMMARY_FILENAME}")

        print("="*80)
        print("📊 END SCALING METRICS CSV DATA")
        print("="*80 + "\n")


__all__ = [
    "PhaseContext",
    "ScalingMetricsCollector",
    "SCALING_CSV_COLUMNS",
    "TTFT_CSV_COLUMNS",
    "stage_scaling_logs",
    "resolve_task_log_dir",
]
