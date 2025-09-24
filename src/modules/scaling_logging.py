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


def _default_scaling_dir() -> Path:
    base = os.environ.get("ARC_SCALING_LOG_DIR")
    if base:
        return Path(base)
    log_dir = os.environ.get("ARC_LOG_DIR") or "run_logs"
    return Path(log_dir) / "scaling"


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
        self._current_context = None

    def _prepare_row(self, context: PhaseContext, metrics: Dict[str, Any]) -> Dict[str, Any]:
        merged = {key: metrics.get(key) for key in SCALING_CSV_COLUMNS}
        base = context.as_dict()
        merged.update({k: base.get(k) for k in SCALING_CSV_COLUMNS if k in base})
        merged.setdefault("time_end", metrics.get("time_end", time.time()))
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

    def last_phase_row(self) -> Optional[Dict[str, Any]]:
        if not self._scaling_csv.exists():
            return None
        with self._scaling_csv.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        return rows[-1] if rows else None


__all__ = [
    "PhaseContext",
    "ScalingMetricsCollector",
    "SCALING_CSV_COLUMNS",
    "TTFT_CSV_COLUMNS",
]
