"""Helpers for summarising scaling run artefacts."""

from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import tarfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

_SCALING_CSV_NAME = "scaling_metrics.csv"
_TTFT_CSV_NAME = "ttft_task_metrics.csv"


def _extract_tarball(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as archive:
        archive.extractall(dest_dir)


def _find_file(base_dir: Path, filename: str) -> Optional[Path]:
    for candidate in base_dir.rglob(filename):
        if candidate.is_file():
            return candidate
    return None


def load_scaling_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return [row for row in reader]


def load_ttft_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows: List[Dict[str, str]] = []
        for row in reader:
            if any(cell.strip() for cell in row.values() if isinstance(cell, str)):
                rows.append(row)
        return rows


def auto_locate_scaling_csv(run_dir: Path) -> Optional[Path]:
    tar_path = run_dir / "scaling_logs.tgz"
    extract_dir = run_dir / "scaling_logs"
    if tar_path.exists() and not extract_dir.exists():
        _extract_tarball(tar_path, extract_dir)
    if extract_dir.exists():
        located = _find_file(extract_dir, _SCALING_CSV_NAME)
        if located:
            return located
    return _find_file(run_dir, _SCALING_CSV_NAME)


def auto_locate_ttft_csv(run_dir: Path) -> Optional[Path]:
    tar_path = run_dir / "scaling_logs.tgz"
    extract_dir = run_dir / "scaling_logs"
    if tar_path.exists() and not extract_dir.exists():
        _extract_tarball(tar_path, extract_dir)
    if extract_dir.exists():
        located = _find_file(extract_dir, _TTFT_CSV_NAME)
        if located:
            return located
    return _find_file(run_dir, _TTFT_CSV_NAME)


def _safe_float(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return None
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        result = float(text)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def _safe_int(value: object) -> Optional[int]:
    num = _safe_float(value)
    if num is None:
        return None
    return int(num)


def _safe_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if not text:
        return False
    if text in {"1", "true", "yes", "on", "y"}:
        return True
    if text in {"0", "false", "no", "off", "n"}:
        return False
    return False


def _parse_dataset_names(raw: object) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        names: List[str] = []
        for item in raw:
            names.extend(_parse_dataset_names(item))
        return names
    text = str(raw).strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return []
    names: List[str] = []
    if isinstance(data, dict):
        dataset = data.get("dataset")
        if isinstance(dataset, str) and dataset:
            names.append(dataset)
        for key, value in data.items():
            if key == "dataset":
                continue
            if isinstance(key, str) and key.startswith("dataset") and isinstance(value, str):
                names.append(value)
            elif isinstance(value, dict):
                nested = value.get("dataset")
                if isinstance(nested, str) and nested:
                    names.append(nested)
            elif isinstance(value, str) and key and key not in {"share", "weight"}:
                names.append(value)
    elif isinstance(data, list):
        for element in data:
            names.extend(_parse_dataset_names(element))
    elif isinstance(data, str):
        names.append(data)
    return [name for name in {name for name in names} if name]


def _parse_datetime(value: object) -> Optional[_dt.datetime]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return None
        return _dt.datetime.fromtimestamp(float(value), tz=_dt.UTC)
    text = str(value).strip()
    if not text:
        return None
    try:
        numeric = float(text)
    except (TypeError, ValueError):
        numeric = None
    if numeric is not None and not math.isnan(numeric) and not math.isinf(numeric):
        return _dt.datetime.fromtimestamp(numeric, tz=_dt.UTC)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = _dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=_dt.UTC)
    return dt.astimezone(_dt.UTC)


def _format_timestamp(dt: Optional[_dt.datetime]) -> Optional[str]:
    if dt is None:
        return None
    return dt.astimezone(_dt.UTC).strftime("%Y-%m-%d %H:%M:%SZ")


def _collect_phase_details(rows: Iterable[Dict[str, str]]) -> Dict[str, Dict[str, object]]:
    details: Dict[str, Dict[str, object]] = {}
    for row in rows:
        phase = (row.get("phase") or "unknown").strip() or "unknown"
        info = details.setdefault(
            phase,
            {
                "count": 0,
                "tokens_total": 0.0,
                "duration_s": 0.0,
                "items_scored": 0,
                "items_solved": 0,
                "items_failed": 0,
                "datasets": set(),
                "airv_enabled": False,
                "ttt_enabled": False,
                "beam_sizes": set(),
                "temperatures": set(),
                "top_p": set(),
                "n_augs": set(),
                "ttft_steps": 0,
                "ttft_tokens": 0.0,
                "ttft_time_s": 0.0,
                "ttft_dataset_examples": 0,
                "ttft_batch_sizes": set(),
                "ttft_learning_rates": set(),
                "checkpoint_modes": set(),
                "steps_total": 0,
                "examples_est": 0,
                "global_batch_sizes": set(),
                "microbatches": set(),
                "optimizers": set(),
                "learning_rates": set(),
            },
        )
        info["count"] += 1
        tokens = _safe_float(row.get("tokens_total"))
        if tokens is not None:
            info["tokens_total"] += tokens
        duration = _safe_float(row.get("duration_s"))
        if duration is not None:
            info["duration_s"] += duration
        items_scored = _safe_int(row.get("items_scored"))
        items_solved = _safe_int(row.get("items_solved"))
        items_failed = _safe_int(row.get("items_failed"))
        if items_scored is not None:
            info["items_scored"] += items_scored
        if items_solved is not None:
            info["items_solved"] += items_solved
        if items_failed is not None:
            info["items_failed"] += items_failed
        elif items_scored is not None and items_solved is not None:
            info["items_failed"] += max(0, items_scored - items_solved)
        datasets = _parse_dataset_names(row.get("dataset_mixture_json"))
        if datasets:
            info["datasets"].update(datasets)
        info["airv_enabled"] = info["airv_enabled"] or _safe_bool(row.get("airv_enabled"))
        ttt_flag = _safe_bool(row.get("ttt_enabled")) or "ttft" in phase
        info["ttt_enabled"] = info["ttt_enabled"] or ttt_flag
        beam = _safe_int(row.get("beam_size"))
        if beam is not None:
            info["beam_sizes"].add(beam)
        temperature = _safe_float(row.get("temperature"))
        if temperature is not None:
            info["temperatures"].add(temperature)
        top_p = _safe_float(row.get("top_p"))
        if top_p is not None:
            info["top_p"].add(top_p)
        n_augs = _safe_int(row.get("n_augs"))
        if n_augs is not None:
            info["n_augs"].add(n_augs)
        ttft_steps = _safe_int(row.get("ttft_steps"))
        if ttft_steps is not None:
            info["ttft_steps"] += ttft_steps
        ttft_tokens = _safe_float(row.get("ttft_tokens"))
        if ttft_tokens is not None:
            info["ttft_tokens"] += ttft_tokens
        ttft_time = _safe_float(row.get("ttft_time_s"))
        if ttft_time is not None:
            info["ttft_time_s"] += ttft_time
        ttft_examples = _safe_int(row.get("ttft_dataset_examples"))
        if ttft_examples is not None:
            info["ttft_dataset_examples"] += ttft_examples
        ttft_batch = _safe_int(row.get("ttft_batch_size"))
        if ttft_batch is not None:
            info["ttft_batch_sizes"].add(ttft_batch)
        ttft_lr = _safe_float(row.get("ttft_lr"))
        if ttft_lr is not None:
            info["ttft_learning_rates"].add(ttft_lr)
        checkpoint_mode = row.get("ttft_checkpoint_mode")
        if checkpoint_mode:
            info["checkpoint_modes"].add(checkpoint_mode)
        steps_total = _safe_int(row.get("steps_total"))
        if steps_total is not None:
            info["steps_total"] += steps_total
        global_batch = _safe_int(row.get("global_batch_size_effective"))
        if global_batch is not None:
            info["global_batch_sizes"].add(global_batch)
            if steps_total is not None:
                info["examples_est"] += steps_total * global_batch
        micro = _safe_int(row.get("microbatches"))
        if micro is not None:
            info["microbatches"].add(micro)
        optimizer = row.get("optimizer")
        if optimizer:
            info["optimizers"].add(optimizer)
        lr = _safe_float(row.get("lr"))
        if lr is not None:
            info["learning_rates"].add(lr)
    return details


def build_summary(
    rows: List[Dict[str, str]],
    ttft_rows: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, object]:
    if not rows:
        raise ValueError("No rows provided for summary")

    phase_details = _collect_phase_details(rows)
    phase_counts: Dict[str, int] = {}
    tokens_total = 0.0
    duration_sum = 0.0
    phases_ordered: List[str] = []
    start_candidates: List[_dt.datetime] = []
    end_candidates: List[_dt.datetime] = []

    run_id = None
    model_name = None
    commit_sha = None
    git_branch = None
    git_dirty: Optional[bool] = None
    device_type = None
    world_size = None
    host_count = None
    devices_per_host = None
    scaling_sequence = None

    for row in rows:
        phase = (row.get("phase") or "unknown").strip() or "unknown"
        if phase not in phase_counts:
            phase_counts[phase] = 0
            phases_ordered.append(phase)
        phase_counts[phase] += 1
        tokens = _safe_float(row.get("tokens_total"))
        if tokens is not None:
            tokens_total += tokens
        duration = _safe_float(row.get("duration_s"))
        if duration is not None:
            duration_sum += duration
        start_dt = _parse_datetime(row.get("time_start"))
        end_dt = _parse_datetime(row.get("time_end"))
        if start_dt is not None:
            start_candidates.append(start_dt)
        if end_dt is not None:
            end_candidates.append(end_dt)
        run_id = run_id or row.get("run_id")
        model_name = model_name or row.get("model_name")
        commit_sha = commit_sha or row.get("commit_sha")
        git_branch = git_branch or row.get("git_branch")
        if git_dirty is None and row.get("git_dirty") is not None:
            git_dirty = _safe_bool(row.get("git_dirty"))
        device_type = device_type or row.get("device_type")
        world_size = world_size or _safe_int(row.get("world_size"))
        host_count = host_count or _safe_int(row.get("host_count"))
        devices_per_host = devices_per_host or _safe_int(row.get("devices_per_host"))
        scaling_sequence = scaling_sequence or row.get("scaling_phases")

    start_dt = min(start_candidates) if start_candidates else None
    end_dt = max(end_candidates) if end_candidates else None
    duration_wall = (end_dt - start_dt).total_seconds() if start_dt and end_dt else None

    pretrain_info = {
        "phases": [],
        "tokens_total": 0.0,
        "steps_total": 0,
        "examples_est": 0,
        "global_batch_sizes": set(),
        "microbatches": set(),
        "optimizers": set(),
        "learning_rates": set(),
        "datasets": set(),
    }

    inference_info = {
        "phases": [],
        "items_scored": 0,
        "items_solved": 0,
        "items_failed": 0,
        "datasets": set(),
        "beam_sizes": set(),
        "temperatures": set(),
        "top_p": set(),
        "airv": {
            "phases": [],
            "items_scored": 0,
            "items_solved": 0,
            "items_failed": 0,
            "datasets": set(),
            "n_augs": set(),
        },
    }

    ttft_info = {
        "phases": [],
        "steps": 0,
        "tokens": 0.0,
        "time_s": 0.0,
        "examples": 0,
        "batch_sizes": set(),
        "learning_rates": set(),
        "checkpoint_modes": set(),
        "datasets": set(),
    }

    for phase, info in phase_details.items():
        if phase.startswith("pretrain"):
            pretrain_info["phases"].append((phase, info["count"]))
            pretrain_info["tokens_total"] += info["tokens_total"]
            pretrain_info["steps_total"] += info["steps_total"]
            pretrain_info["examples_est"] += info["examples_est"]
            pretrain_info["global_batch_sizes"].update(info["global_batch_sizes"])
            pretrain_info["microbatches"].update(info["microbatches"])
            pretrain_info["optimizers"].update(info["optimizers"])
            pretrain_info["learning_rates"].update(info["learning_rates"])
            pretrain_info["datasets"].update(info["datasets"])
        inference_candidate = (
            info["items_scored"]
            or info["items_solved"]
            or info["airv_enabled"]
            or phase in {"zero_shot", "airv_only", "ttft_only", "ttft_airv"}
        )
        if inference_candidate:
            inference_info["phases"].append((phase, info["count"]))
            inference_info["items_scored"] += info["items_scored"]
            inference_info["items_solved"] += info["items_solved"]
            inference_info["items_failed"] += info["items_failed"]
            inference_info["datasets"].update(info["datasets"])
            inference_info["beam_sizes"].update(info["beam_sizes"])
            inference_info["temperatures"].update(info["temperatures"])
            inference_info["top_p"].update(info["top_p"])
        if info["airv_enabled"]:
            inference_info["airv"]["phases"].append((phase, info["count"]))
            inference_info["airv"]["items_scored"] += info["items_scored"]
            inference_info["airv"]["items_solved"] += info["items_solved"]
            inference_info["airv"]["items_failed"] += info["items_failed"]
            inference_info["airv"]["datasets"].update(info["datasets"])
            inference_info["airv"]["n_augs"].update(info["n_augs"])
        if info["ttt_enabled"]:
            ttft_info["phases"].append((phase, info["count"]))
            ttft_info["steps"] += info["ttft_steps"]
            ttft_info["tokens"] += info["ttft_tokens"]
            ttft_info["time_s"] += info["ttft_time_s"]
            ttft_info["examples"] += info["ttft_dataset_examples"]
            ttft_info["batch_sizes"].update(info["ttft_batch_sizes"])
            ttft_info["learning_rates"].update(info["ttft_learning_rates"])
            ttft_info["checkpoint_modes"].update(info["checkpoint_modes"])
            ttft_info["datasets"].update(info["datasets"])

    # Derive TTFT task details from per-task CSV if available
    ttft_task_ids: List[str] = []
    ttft_examples_from_tasks = 0
    if ttft_rows:
        seen: set[str] = set()
        for row in ttft_rows:
            task_id = (row.get("task_id") or "").strip()
            if task_id and task_id not in seen:
                seen.add(task_id)
                ttft_task_ids.append(task_id)
            examples = _safe_int(row.get("ttft_dataset_examples"))
            if examples is not None:
                ttft_examples_from_tasks += examples

    def _serialise_sets(payload: Dict[str, object], fields: Iterable[str]) -> Dict[str, object]:
        result: Dict[str, object] = {}
        for key, value in payload.items():
            if key in fields and isinstance(value, set):
                try:
                    result[key] = sorted(value)
                except TypeError:
                    result[key] = list(value)
            else:
                result[key] = value
        return result

    pretrain_serialised = _serialise_sets(
        pretrain_info,
        fields={"global_batch_sizes", "microbatches", "optimizers", "learning_rates", "datasets"},
    )
    inference_serialised = _serialise_sets(
        inference_info, fields={"datasets", "beam_sizes", "temperatures", "top_p"}
    )
    inference_airv_serialised = _serialise_sets(
        inference_info["airv"],
        fields={"datasets", "n_augs"},
    )
    inference_serialised.pop('airv', None)
    ttft_serialised = _serialise_sets(
        ttft_info,
        fields={"batch_sizes", "learning_rates", "checkpoint_modes", "datasets"},
    )

    summary = {
        "run_id": run_id,
        "phase_count": len(rows),
        "phases": phases_ordered,
        "phase_counts": [(phase, phase_counts[phase]) for phase in phases_ordered],
        "tokens_total": tokens_total,
        "timestamp": _format_timestamp(start_dt) or _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%d %H:%M:%SZ"),
        "window": {
            "start": _format_timestamp(start_dt),
            "end": _format_timestamp(end_dt),
            "duration_s": duration_wall,
            "logged_duration_s": duration_sum,
        },
        "model_name": model_name,
        "commit_sha": commit_sha,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "device": {
            "device_type": device_type,
            "world_size": world_size,
            "host_count": host_count,
            "devices_per_host": devices_per_host,
        },
        "scaling_phases": scaling_sequence,
        "pretrain": pretrain_serialised,
        "inference": inference_serialised,
        "inference_airv": inference_airv_serialised,
        "ttft": ttft_serialised,
        "ttft_tasks": {
            "count": len(ttft_task_ids),
            "ids": ttft_task_ids,
            "examples_logged": ttft_examples_from_tasks,
        },
        "phase_details": {
            phase: _serialise_sets(
                info,
                fields={
                    "datasets",
                    "beam_sizes",
                    "temperatures",
                    "top_p",
                    "n_augs",
                    "ttft_batch_sizes",
                    "ttft_learning_rates",
                    "checkpoint_modes",
                    "global_batch_sizes",
                    "microbatches",
                    "optimizers",
                    "learning_rates",
                },
            )
            for phase, info in phase_details.items()
        },
    }
    return summary


def _format_number(value: Optional[float], *, integer: bool = False, default: str = "n/a") -> str:
    if value is None:
        return default
    try:
        if integer:
            return f"{int(round(float(value))):,}"
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return default


def _format_list(items: Iterable[object], *, default: str = "not logged") -> str:
    values = [str(item) for item in items if item not in (None, "", [])]
    if not values:
        return default
    return ", ".join(values)


def _format_phase_counts(entries: Iterable[tuple[str, int]]) -> str:
    parts: List[str] = []
    for name, count in entries:
        if count <= 1:
            parts.append(name)
        else:
            parts.append(f"{name}×{count}")
    return ", ".join(parts) if parts else "none"


def _format_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "n/a"
    try:
        total = int(round(float(seconds)))
    except (TypeError, ValueError):
        return "n/a"
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def write_report(run_label: str, summary: Dict[str, object], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{run_label}.md"

    window = summary.get("window", {}) if isinstance(summary.get("window"), dict) else {}
    start_str = window.get("start") if isinstance(window, dict) else None
    end_str = window.get("end") if isinstance(window, dict) else None
    duration_str = _format_duration(window.get("duration_s")) if isinstance(window, dict) else "n/a"

    device = summary.get("device", {}) if isinstance(summary.get("device"), dict) else {}
    device_bits = []
    if device.get("device_type"):
        device_bits.append(str(device["device_type"]))
    topo_parts = []
    if device.get("world_size"):
        topo_parts.append(f"world={device['world_size']}")
    if device.get("host_count"):
        topo_parts.append(f"hosts={device['host_count']}")
    if device.get("devices_per_host"):
        topo_parts.append(f"per_host={device['devices_per_host']}")
    if topo_parts:
        device_bits.append("(" + ", ".join(str(p) for p in topo_parts) + ")")
    device_line = " ".join(device_bits) if device_bits else "n/a"

    tokens_total = summary.get("tokens_total")
    tokens_line = _format_number(tokens_total, integer=True)

    phase_counts = summary.get("phase_counts")
    phase_counts_text = _format_phase_counts(phase_counts) if isinstance(phase_counts, list) else "none"

    lines = [
        f"# Scaling Run {run_label}",
        "",
        "**Run Summary**",
        f"- Run ID: {summary.get('run_id') or 'n/a'}",
        f"- Model: {summary.get('model_name') or 'n/a'}",
        f"- Window: {start_str or 'unknown'} → {end_str or 'unknown'} ({duration_str})",
        f"- Git: {summary.get('commit_sha') or 'n/a'} ({summary.get('git_branch') or 'n/a'})" + (" [dirty]" if summary.get('git_dirty') else ""),
        f"- Device topology: {device_line}",
        f"- Phase runs: {phase_counts_text}",
        f"- Tokens processed: {tokens_line}",
        "",
    ]

    pretrain = summary.get("pretrain") if isinstance(summary.get("pretrain"), dict) else {}
    if pretrain and pretrain.get("phases"):
        lines.extend(
            [
                "**Pretraining**",
                f"- Phases: {_format_phase_counts(pretrain.get('phases', []))}",
                f"- Steps: {_format_number(pretrain.get('steps_total'), integer=True)}",
                f"- Global batches: {_format_list(pretrain.get('global_batch_sizes', []))}",
                f"- Microbatches: {_format_list(pretrain.get('microbatches', []))}",
                f"- Approx examples: {_format_number(pretrain.get('examples_est'), integer=True)}",
                f"- Tokens: {_format_number(pretrain.get('tokens_total'))}",
                f"- Optimizers: {_format_list(pretrain.get('optimizers', []))}",
                f"- Learning rates: {_format_list(pretrain.get('learning_rates', []))}",
                f"- Datasets: {_format_list(pretrain.get('datasets', []))}",
                "",
            ]
        )

    inference = summary.get("inference") if isinstance(summary.get("inference"), dict) else {}
    inference_airv = summary.get("inference_airv") if isinstance(summary.get("inference_airv"), dict) else {}
    if inference and inference.get("phases"):
        lines.extend(
            [
                "**Inference & AIR-V**",
                f"- Phases: {_format_phase_counts(inference.get('phases', []))}",
                f"- Items scored: {_format_number(inference.get('items_scored'), integer=True)}",
                f"- Items solved: {_format_number(inference.get('items_solved'), integer=True)}",
                f"- Items failed: {_format_number(inference.get('items_failed'), integer=True)}",
                f"- Beam sizes: {_format_list(inference.get('beam_sizes', []))}",
                f"- Temperatures: {_format_list(inference.get('temperatures', []))}",
                f"- Top-p: {_format_list(inference.get('top_p', []))}",
                f"- Datasets: {_format_list(inference.get('datasets', []))}",
            ]
        )
        if inference_airv and inference_airv.get("phases"):
            lines.extend(
                [
                    f"- AIR-V phases: {_format_phase_counts(inference_airv.get('phases', []))}",
                    f"- AIR-V items: {_format_number(inference_airv.get('items_scored'), integer=True)}",
                    f"- AIR-V solved: {_format_number(inference_airv.get('items_solved'), integer=True)}",
                    f"- AIR-V failed: {_format_number(inference_airv.get('items_failed'), integer=True)}",
                    f"- AIR-V augmentations: {_format_list(inference_airv.get('n_augs', []))}",
                    f"- AIR-V datasets: {_format_list(inference_airv.get('datasets', []))}",
                ]
            )
        lines.append("")

    ttft = summary.get("ttft") if isinstance(summary.get("ttft"), dict) else {}
    ttft_tasks = summary.get("ttft_tasks") if isinstance(summary.get("ttft_tasks"), dict) else {}
    if ttft and ttft.get("phases"):
        lines.extend(
            [
                "**TTFT / Adaptation**",
                f"- Phases: {_format_phase_counts(ttft.get('phases', []))}",
                f"- TTFT steps: {_format_number(ttft.get('steps'), integer=True)}",
                f"- TTFT tokens: {_format_number(ttft.get('tokens'))}",
                f"- TTFT time: {_format_duration(ttft.get('time_s'))}",
                f"- TTFT items: {_format_number(ttft.get('examples'), integer=True)}",
                f"- TTFT batch sizes: {_format_list(ttft.get('batch_sizes', []))}",
                f"- TTFT learning rates: {_format_list(ttft.get('learning_rates', []))}",
                f"- TTFT checkpoint modes: {_format_list(ttft.get('checkpoint_modes', []))}",
                f"- TTFT datasets: {_format_list(ttft.get('datasets', []))}",
            ]
        )
        if ttft_tasks:
            task_count = ttft_tasks.get("count")
            task_ids = ttft_tasks.get("ids", [])
            examples_logged = ttft_tasks.get("examples_logged")
            sample_ids = ", ".join(task_ids[:12]) if task_ids else "not logged"
            if task_ids and len(task_ids) > 12:
                sample_ids += f", … (+{len(task_ids) - 12} more)"
            lines.extend(
                [
                    f"- TTFT tasks: {task_count or 0} (examples={_format_number(examples_logged, integer=True)})",
                    f"- TTFT task IDs: {sample_ids}",
                ]
            )
        lines.append("")

    scaling_sequence = summary.get("scaling_phases")
    if scaling_sequence:
        lines.extend(
            [
                "**Scaling Metadata**",
                f"- Configured phases: {scaling_sequence}",
                "",
            ]
        )

    report_path.write_text("\n".join(lines))
    return report_path
