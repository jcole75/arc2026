#!/usr/bin/env python3
"""Build one local HTML experiment report and score/time chart.

The generator is deliberately a reader. It never starts an experiment, sends
mail, reads query labels, or mutates a solver bundle. A mail sender can attach
the generated HTML and PNG after a new experiment reaches its terminal state.

The primary input is a run-local ``LIVE_STATUS.json``. If present, an explicit
``HOST_FINAL_SCORE.json`` or ``HOST_SCORE_CURVE.json`` is used for terminal or
frozen score information. Teacher-analysis coder checkpoints are charged with
the teacher's startup-inclusive time exactly once so their curve is comparable
to the full pipeline runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


REPORT_SCHEMA = "opencode-experiment-report-v1"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _first_number(mapping: Mapping[str, Any] | None,
                  keys: Iterable[str]) -> float | None:
    if not isinstance(mapping, Mapping):
        return None
    for key in keys:
        value = _finite(mapping.get(key))
        if value is not None:
            return value
    return None


def _count_value(value: Any) -> int | None:
    """Normalize a scalar or per-stage count without double-counting stages."""
    scalar = _finite(value)
    if scalar is not None and scalar >= 0 and scalar.is_integer():
        return int(scalar)
    if isinstance(value, Mapping):
        values = [_count_value(item) for item in value.values()]
        values = [item for item in values if item is not None]
        # Parallel/staged views can repeat the same task set. The maximum is
        # the safe completed-panel count; summing would invent completions.
        return max(values) if values else None
    return None


def _sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _status_name(value: Any) -> str:
    return str(value or "unknown").strip().lower()


def _source_candidates(run_dir: Path, live: Mapping[str, Any]) -> list[tuple[str, Path]]:
    """Return only explicit, known report inputs; never scan a run tree."""
    candidates: list[tuple[str, Path]] = []

    def add(kind: str, path: Path) -> None:
        path = Path(path)
        if path.exists() and path.is_file() and all(existing != path for _, existing in candidates):
            candidates.append((kind, path))

    add("live_status", run_dir / "LIVE_STATUS.json")
    for name in ("HOST_FINAL_SCORE.json", "HOST_SCORE_CURVE.json",
                 "FINAL_SCORE_INDEPENDENT.json", "FINAL_SCORE.json"):
        add(name.removesuffix(".json").lower(), run_dir / name)

    source = live.get("source") if isinstance(live, Mapping) else {}
    archive_root = source.get("archive_root") if isinstance(source, Mapping) else None
    # The observer explicitly names this archive. Reading only these known JSON
    # files keeps the report useful after a local-control restart.
    if archive_root:
        archive = Path(str(archive_root))
        for name in ("HOST_FINAL_SCORE.json", "HOST_SCORE_CURVE.json",
                     "LIVE_STATUS.json"):
            add(f"archive_{name.removesuffix('.json').lower()}", archive / name)
    return candidates


def _score_value(row: Mapping[str, Any], names: Iterable[str], denominator: int) -> float | None:
    for name in names:
        value = _finite(row.get(name))
        if value is None:
            continue
        if name in {"official_equivalent_top1", "official_equivalent_top2",
                    "official_equivalent_top1_rate", "official_equivalent_top2_rate",
                    "full_denominator_top1_rate", "full_denominator_top2_rate"}:
            if 0 <= value <= 1:
                value *= denominator
            else:
                continue
        if 0 <= value <= denominator:
            return value
    return None


def _curve_row(row: Mapping[str, Any], denominator: int, *, teacher_seconds: float = 0.0,
               add_teacher: bool = False, sequence: int | None = None) -> dict[str, Any] | None:
    # arm_charged_elapsed_seconds is already a combined charge. Otherwise
    # teacher-analysis coder checkpoints publish coder-root elapsed seconds and
    # require the frozen teacher startup charge exactly once.
    seconds = _first_number(row, (
        "arm_charged_elapsed_seconds", "teacher_plus_coder_seconds",
        "checkpoint_startup_inclusive_seconds", "startup_inclusive_seconds",
        "startup_inclusive_elapsed_seconds", "observed_startup_inclusive_seconds",
        "elapsed_seconds", "seconds",
    ))
    if seconds is None or seconds < 0:
        return None
    if add_teacher and not any(_finite(row.get(key)) is not None for key in (
            "arm_charged_elapsed_seconds", "teacher_plus_coder_seconds",
            "checkpoint_startup_inclusive_seconds")):
        seconds += max(0.0, teacher_seconds)
    top1 = _score_value(row, (
        "top1_points", "official_top1_points", "full_denominator_top1_points",
        "official_equivalent_top1_points", "official_equivalent_top1",
        "full_denominator_top1_rate",
    ), denominator)
    top2 = _score_value(row, (
        "top2_points", "official_top2_points", "full_denominator_top2_points",
        "official_equivalent_top2_points", "official_equivalent_top2",
        "full_denominator_top2_rate",
    ), denominator)
    if top1 is None or top2 is None:
        return None
    return {
        "seconds": seconds,
        "top1_points": top1,
        "top2_points": top2,
        "completed_tasks": row.get("completed_tasks", row.get("complete_tasks")),
        "completed_queries": row.get("completed_queries"),
        "checkpoint_sequence": row.get("checkpoint_sequence", sequence),
        "observed_unix": row.get("observed_unix", row.get("checkpoint_unix")),
    }


def _dedupe_curve(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    def sort_key(item: Mapping[str, Any]) -> tuple[float, float]:
        seq = _finite(item.get("checkpoint_sequence"))
        return float(item["seconds"]), seq if seq is not None else float("inf")
    for row in sorted(rows, key=sort_key):
        if result and float(row["seconds"]) == float(result[-1]["seconds"]):
            result[-1] = dict(row)
        else:
            result.append(dict(row))
    return result


def _live_curve(live: Mapping[str, Any], denominator: int) -> tuple[list[dict[str, Any]], str]:
    teacher_context = live.get("teacher_context") if isinstance(live.get("teacher_context"), Mapping) else {}
    teacher_charge = live.get("teacher_charge") if isinstance(live.get("teacher_charge"), Mapping) else {}
    teacher_seconds = _first_number(teacher_context, ("startup_inclusive_seconds",))
    has_teacher = teacher_seconds is not None
    if teacher_seconds is None:
        teacher_seconds = _first_number(teacher_charge, ("startup_inclusive_seconds",))
        has_teacher = teacher_seconds is not None
    if teacher_seconds is None:
        teacher_seconds = 0.0

    arms = live.get("arms") if isinstance(live.get("arms"), list) else []
    rows: list[dict[str, Any]] = []
    for arm in arms:
        if not isinstance(arm, Mapping):
            continue
        name = str(arm.get("name") or "")
        # A teacher has no ARC solve score. We accept coder arms only.
        if "coder" not in name.lower() and not arm.get("checkpoint"):
            continue
        checkpoint = arm.get("checkpoint") if isinstance(arm.get("checkpoint"), Mapping) else {}
        curve_doc = checkpoint.get("curve") if isinstance(checkpoint.get("curve"), Mapping) else {}
        raw = curve_doc.get("curve") if isinstance(curve_doc.get("curve"), list) else []
        for index, row in enumerate(raw):
            if not isinstance(row, Mapping):
                continue
            normalized = _curve_row(row, denominator, teacher_seconds=teacher_seconds,
                                    add_teacher=has_teacher, sequence=index)
            if normalized is not None:
                rows.append(normalized)
    if has_teacher:
        basis = "LIVE_STATUS.json coder checkpoint curve; teacher startup charged once"
    else:
        basis = "LIVE_STATUS.json direct solver checkpoint curve; no teacher charge"
    return _dedupe_curve(rows), basis


def _generic_curve(doc: Mapping[str, Any], denominator: int) -> list[dict[str, Any]]:
    raw = doc.get("points") if isinstance(doc.get("points"), list) else doc.get("curve")
    if not isinstance(raw, list):
        return []
    rows = []
    for index, row in enumerate(raw):
        if isinstance(row, Mapping):
            normalized = _curve_row(row, denominator, sequence=index)
            if normalized is not None:
                rows.append(normalized)
    return _dedupe_curve(rows)


def _terminal_score(final_doc: Mapping[str, Any] | None, live: Mapping[str, Any],
                    denominator: int, curve: list[dict[str, Any]]) -> tuple[float | None, float | None, str]:
    if isinstance(final_doc, Mapping):
        top1 = _score_value(final_doc, ("official_top1_points", "top1_points"), denominator)
        top2 = _score_value(final_doc, ("official_top2_points", "top2_points"), denominator)
        if top1 is not None and top2 is not None:
            return top1, top2, "final host score"
    top1 = _score_value(live, ("official_top1_points", "official_equivalent_top1_points"), denominator)
    top2 = _score_value(live, ("official_top2_points", "official_equivalent_top2_points"), denominator)
    if top1 is not None and top2 is not None and live.get("final_score_allowed") is True:
        return top1, top2, "terminal LIVE_STATUS"
    if curve:
        last = curve[-1]
        return last["top1_points"], last["top2_points"], "latest host checkpoint (interim)"
    return None, None, "unavailable"


def _terminal_curve_point(final_doc: Mapping[str, Any] | None,
                          denominator: int) -> dict[str, Any] | None:
    """Return a final whole-pipeline point when its clock is authoritative."""
    if not isinstance(final_doc, Mapping):
        return None
    timing = final_doc.get("timing") if isinstance(final_doc.get("timing"), Mapping) else {}
    seconds = _first_number(final_doc, ("pipeline_startup_inclusive_seconds",))
    if seconds is None:
        seconds = _first_number(timing, (
            "pipeline_startup_inclusive_seconds", "startup_inclusive_elapsed_seconds",
        ))
    top1 = _score_value(final_doc, ("official_top1_points", "top1_points"), denominator)
    top2 = _score_value(final_doc, ("official_top2_points", "top2_points"), denominator)
    if seconds is None or seconds < 0 or top1 is None or top2 is None:
        return None
    return {
        "seconds": seconds,
        "top1_points": top1,
        "top2_points": top2,
        "completed_tasks": final_doc.get("completed_tasks"),
        "checkpoint_sequence": 10**9,
        "terminal_clock": True,
        "terminal_clock_basis": "authoritative final HOST_FINAL_SCORE pipeline clock",
    }


def _hardware(live: Mapping[str, Any], override: str | None) -> str:
    if override:
        return override
    for key in ("hardware", "accelerator", "device"):
        value = live.get(key)
        if value:
            return str(value)
    text = " ".join(str(live.get(key) or "") for key in ("title", "run", "run_id"))
    if "l4" in text.lower():
        return "Four L4s"
    if "gh200" in text.lower() or "gh-200" in text.lower():
        return "GH200"
    return "unknown"


def _token_summary(live: Mapping[str, Any]) -> dict[str, Any]:
    teacher = live.get("teacher_context") if isinstance(live.get("teacher_context"), Mapping) else {}
    teacher_tokens = teacher.get("tokens") if isinstance(teacher.get("tokens"), Mapping) else {}
    coder_total = 0.0
    coder_prompt = 0.0
    coder_completion = 0.0
    coder_available = False
    stages = []
    arms = live.get("arms") if isinstance(live.get("arms"), list) else []
    # Prefer arms, which are the authoritative per-stage view. Some direct-RLM
    # receipts call the solver arm ``text`` rather than ``coder27``. If arms
    # are absent, use the equivalent stages view.
    token_items = arms
    if not token_items:
        token_items = live.get("stages") if isinstance(live.get("stages"), list) else []
    for arm in token_items:
        if not isinstance(arm, Mapping):
            continue
        name = str(arm.get("name") or "")
        if "teacher" in name.lower() and _finite(teacher_tokens.get("total")) is not None:
            # teacher_context already owns this charge; do not count it twice.
            continue
        tokens = arm.get("tokens") if isinstance(arm.get("tokens"), Mapping) else {}
        total = _finite(tokens.get("total"))
        prompt = _finite(tokens.get("prompt"))
        completion = _finite(tokens.get("completion"))
        if total is not None:
            coder_total += total
            coder_available = True
        if prompt is not None:
            coder_prompt += prompt
        if completion is not None:
            coder_completion += completion
        stages.append({"stage": name, "total": total, "prompt": prompt, "completion": completion})
    teacher_total = _finite(teacher_tokens.get("total"))
    teacher_prompt = _finite(teacher_tokens.get("prompt"))
    teacher_completion = _finite(teacher_tokens.get("completion"))
    total = (teacher_total or 0.0) + coder_total if teacher_total is not None or coder_available else None
    return {
        "teacher": {"total": teacher_total, "prompt": teacher_prompt, "completion": teacher_completion},
        "coder": {"total": coder_total if coder_available else None,
                   "prompt": coder_prompt if coder_available else None,
                   "completion": coder_completion if coder_available else None},
        "total": total,
        "stages": stages,
    }


def _fmt_number(value: Any, digits: int = 2) -> str:
    number = _finite(value)
    if number is None:
        return "Unavailable"
    return f"{number:.{digits}f}"


def _fmt_duration(seconds: Any) -> str:
    value = _finite(seconds)
    if value is None or value < 0:
        return "Unavailable"
    minutes = value / 60.0
    if minutes < 120:
        return f"{minutes:.1f} min"
    return f"{minutes / 60.0:.2f} h"


def _plot_curve(curve: list[dict[str, Any]], output: Path, *, title: str,
                denominator: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    x = [float(row["seconds"]) / 60.0 for row in curve]
    top2 = [100.0 * float(row["top2_points"]) / denominator for row in curve]
    top1 = [100.0 * float(row["top1_points"]) / denominator for row in curve]
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=150)
    if x:
        # Checkpoints are observations, not interpolated accuracy estimates.
        # A post-step shows the last recorded score until the next observation.
        ax.step(x, top2, where="post", color="#c62828", linewidth=3.0,
                marker="o", markersize=5, label="Official-equivalent top 2", zorder=3)
        ax.step(x, top1, where="post", color="#1565c0", linewidth=1.8,
                linestyle="--", marker=".", label="Official-equivalent top 1", zorder=2)
        terminal = bool(curve[-1].get("terminal_clock"))
        latest_label = "Latest top 2 checkpoint" + (" · terminal clock" if terminal else "")
        ax.scatter([x[-1]], [top2[-1]], s=130, facecolor="#ffd54f", edgecolor="#8d4b00",
                   linewidth=1.8, zorder=5, label=latest_label)
        annotation = f"{top2[-1]:.1f}%" + (" · terminal" if terminal else "")
        ax.annotate(annotation, (x[-1], top2[-1]), xytext=(8, 8),
                    textcoords="offset points", fontsize=9, weight="bold")
        ax.set_xlim(left=0, right=max(x) * 1.08 if max(x) > 0 else 1)
    else:
        ax.text(0.5, 0.5, "No host score checkpoints available", ha="center", va="center",
                transform=ax.transAxes, color="#666")
        ax.set_xlim(0, 1)
    ax.axhline(40.0, color="#777", linewidth=1.1, linestyle=":", label="40% goal")
    ax.set_ylim(0, max(45.0, (max(top2 + top1) * 1.18 if top2 or top1 else 45.0)))
    ax.set_xlabel("Startup-inclusive elapsed time (minutes)")
    ax.set_ylabel(f"Score on full {denominator}-task panel (%)")
    import textwrap
    ax.set_title(textwrap.fill(title, width=105))
    ax.grid(True, alpha=0.22)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(output, format="png")
    plt.close(fig)


def _rows_html(rows: list[tuple[str, str]]) -> str:
    return "".join(f"<tr><th>{html.escape(label)}</th><td>{value}</td></tr>" for label, value in rows)


def build_report(run_dir: str | Path, *, hardware: str | None = None,
                 next_experiment: str | None = None,
                 next_question: str | None = None,
                 write_html: bool = True, write_metadata: bool = True,
                 write_chart: bool = True) -> dict[str, Any]:
    """Build report files under ``run_dir`` and return the metadata document."""
    run_dir = Path(run_dir).expanduser().resolve()
    live_path = run_dir / "LIVE_STATUS.json"
    live = _read_json(live_path)
    if not isinstance(live, dict):
        raise FileNotFoundError(f"missing or invalid {live_path}")

    source = live.get("source") if isinstance(live.get("source"), Mapping) else {}
    final_doc: dict[str, Any] | None = None
    for _, path in _source_candidates(run_dir, live):
        if path.name in {"HOST_FINAL_SCORE.json", "FINAL_SCORE_INDEPENDENT.json", "FINAL_SCORE.json"}:
            candidate = _read_json(path)
            if isinstance(candidate, dict):
                final_doc = candidate
                break

    denominator_value = (_first_number(source, ("task_count",))
                         or _first_number(final_doc, ("task_count",))
                         or _first_number(live, ("expected_tasks",)))
    if denominator_value is None or denominator_value <= 0 or not denominator_value.is_integer():
        raise ValueError(
            "task-count denominator is unavailable; refusing to assume a 15-task panel"
        )
    denominator = int(denominator_value)
    query_count = int(_first_number(source, ("query_count",)) or
                      _first_number(final_doc, ("query_count",)) or
                      _first_number(live, ("expected_queries",)) or 0)

    # Prefer an explicit frozen curve, then the observer's immutable live curve.
    curve: list[dict[str, Any]] = []
    curve_basis = "unavailable"
    for kind, path in _source_candidates(run_dir, live):
        if path.name != "HOST_SCORE_CURVE.json":
            continue
        curve_doc = _read_json(path)
        if isinstance(curve_doc, dict):
            curve = _generic_curve(curve_doc, denominator)
            if curve:
                curve_basis = f"{kind}: explicit host score curve"
                break
    if not curve:
        curve, curve_basis = _live_curve(live, denominator)

    # An immutable checkpoint curve can stop before the observer's final drain.
    # Add the authoritative whole-pipeline terminal clock as a plateau only
    # when it is later than the last checkpoint; never relabel an early point.
    terminal_point = _terminal_curve_point(final_doc, denominator)
    terminal_clock_included = False
    if terminal_point is not None:
        # A host poll may arrive after the run has stopped. Only a hash-verified
        # cutoff snapshot proves the final predictions were already available.
        # Keep raw observation files unchanged; plot that authoritative terminal
        # state instead of charging later observer synchronization to the model.
        if (isinstance(final_doc, Mapping)
                and final_doc.get("cutoff_predictions_unchanged") is True
                and final_doc.get("budget_result_sha256")):
            late = [row for row in curve if float(row["seconds"]) > float(terminal_point["seconds"])]
            if late:
                curve = [row for row in curve if float(row["seconds"]) <= float(terminal_point["seconds"])]
                curve_basis += "; later host polls omitted from plot; hash-verified cutoff predictions retained"
        if not curve or float(terminal_point["seconds"]) > float(curve[-1]["seconds"]):
            curve = _dedupe_curve([*curve, terminal_point])
            terminal_clock_included = True
        elif curve and float(terminal_point["seconds"]) == float(curve[-1]["seconds"]):
            curve[-1].update({"terminal_clock": True,
                              "terminal_clock_basis": terminal_point["terminal_clock_basis"]})
            terminal_clock_included = True
    if terminal_clock_included:
        curve_basis += "; authoritative terminal clock appended"

    top1, top2, score_basis = _terminal_score(final_doc, live, denominator, curve)
    status = _status_name(live.get("status") or live.get("state"))
    score_status = "final" if score_basis in {"final host score", "terminal LIVE_STATUS"} else (
        "interim" if top2 is not None else "unavailable")
    timing = final_doc.get("timing") if isinstance(final_doc, Mapping) and isinstance(final_doc.get("timing"), Mapping) else {}
    if not timing:
        timing = live.get("timing") if isinstance(live.get("timing"), Mapping) else {}
    # Teacher-analysis final receipts expose the full pipeline clock at the
    # top level.  Prefer it over the coder-only timing nested in ``timing``.
    elapsed = _first_number(final_doc, ("pipeline_startup_inclusive_seconds",))
    if elapsed is None:
        elapsed = _first_number(timing, (
            "pipeline_startup_inclusive_seconds", "startup_inclusive_elapsed_seconds",
            "pipeline_elapsed_seconds", "elapsed_seconds",
        ))
    if elapsed is None and curve:
        elapsed = float(curve[-1]["seconds"])

    tokens = _token_summary(live)
    # Final host receipts may have an authoritative pipeline total that is
    # broader than the currently mirrored per-arm usage fields.  Prefer it,
    # including the explicit ``actual_`` spelling when present.
    recorded_pipeline_tokens = _first_number(
        final_doc, ("actual_pipeline_recorded_tokens", "pipeline_recorded_tokens")
    )
    if recorded_pipeline_tokens is None:
        recorded_pipeline_tokens = _first_number(
            live, ("actual_pipeline_recorded_tokens", "pipeline_recorded_tokens")
        )
    if recorded_pipeline_tokens is not None:
        tokens["recorded_pipeline_total"] = recorded_pipeline_tokens
        tokens["total"] = recorded_pipeline_tokens
        total_tokens = recorded_pipeline_tokens
        tokens["total_source"] = "authoritative pipeline recorded tokens"
    else:
        total_tokens = tokens.get("total")
        tokens["total_source"] = "mirrored teacher + coder stage token totals"
    completed_tasks = (_count_value(final_doc.get("completed_tasks"))
                       if isinstance(final_doc, Mapping) else None)
    if completed_tasks is None:
        completed_tasks = _count_value(live.get("completed_tasks"))
    if completed_tasks is None:
        completed_tasks = 0
    hours = elapsed / 3600.0 if elapsed is not None and elapsed > 0 else None
    top1_per_hour = top1 / hours if top1 is not None and hours else None
    top2_per_hour = top2 / hours if top2 is not None and hours else None
    hardware_name = _hardware(live, hardware)
    l4_direct = "l4" in hardware_name.lower()
    title = str(live.get("title") or live.get("run_id") or run_dir.name)
    run_id = str(live.get("run_id") or live.get("run") or run_dir.name)

    if next_experiment is None:
        next_experiment = "Run the queued teacher-free direct-coder pilot with the 17.484-minute half-budget on the fixed public panel."
    if next_question is None:
        next_question = "Does removing the teacher charge preserve top-2 quality while increasing official points per hour enough to matter on L4x4?"
    if l4_direct:
        l4_implication = (
            f"This is direct four-L4 evidence: {_fmt_number(top2_per_hour)} official-equivalent "
            "top-2 points/hour on the full panel denominator. Compare against the matched "
            "baseline at the same concurrency and runtime accounting."
        )
    else:
        l4_implication = (
            "This run used " + hardware_name + "; it is not direct L4x4 evidence. Its "
            "score/time curve informs quality and scheduling, but solves/hour on four L4s "
            "remains unavailable until this protocol runs on four L4 GPUs."
        )

    chart_path = run_dir / "EXPERIMENT_SCORE_VS_TIME_TOP2.png"
    if write_chart:
        _plot_curve(curve, chart_path, title=title, denominator=denominator)

    source_files = []
    for kind, path in _source_candidates(run_dir, live):
        digest = _sha256(path)
        if digest is None:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        source_files.append({"kind": kind, "path": str(path), "sha256": digest, "bytes": size})

    metadata: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated_utc": _utc_now(),
        "run_id": run_id,
        "run_dir": str(run_dir),
        "title": title,
        "status": status,
        "score_status": score_status,
        "score_basis": score_basis,
        "hardware": hardware_name,
        "model": live.get("model") or live.get("model_id"),
        "panel": {
            "name": source.get("panel") or "unknown",
            "task_count": denominator,
            "query_count": query_count,
            "completed_tasks": completed_tasks,
            "full_panel_denominator": f"{denominator} tasks; missing or unfinished tasks receive zero",
            "challenge_sha256": source.get("challenge_sha256"),
        },
        "score": {
            "official_top1_points": top1,
            "official_top2_points": top2,
            "official_top1_rate": top1 / denominator if top1 is not None else None,
            "official_top2_rate": top2 / denominator if top2 is not None else None,
            "official_top1_points_per_hour": top1_per_hour,
            "official_top2_points_per_hour": top2_per_hour,
            "curve_basis": curve_basis,
            "curve_points": len(curve),
            "terminal_clock_included": terminal_clock_included,
            "terminal_clock_seconds": (
                terminal_point["seconds"] if terminal_clock_included and terminal_point else None
            ),
            "terminal_clock_basis": (
                terminal_point["terminal_clock_basis"]
                if terminal_clock_included and terminal_point else None
            ),
        },
        "timing": {
            "startup_inclusive_elapsed_seconds": elapsed,
            "formatted": _fmt_duration(elapsed),
            "teacher_startup_inclusive_seconds": _first_number(
                live.get("teacher_context") if isinstance(live.get("teacher_context"), Mapping) else {},
                ("startup_inclusive_seconds",),
            ),
        },
        "tokens": {
            **tokens,
            "total_per_completed_task": (total_tokens / completed_tasks
                                          if total_tokens is not None and completed_tasks > 0 else None),
            "total_per_panel_task": (total_tokens / denominator
                                      if total_tokens is not None and denominator > 0 else None),
        },
        "l4x4_implication": l4_implication,
        "next_experiment": next_experiment,
        "next_question": next_question,
        "artifacts": {
            "html": str(run_dir / "EXPERIMENT_REPORT.html"),
            "png": str(chart_path),
            "metadata": str(run_dir / "EXPERIMENT_REPORT_METADATA.json"),
        },
        "source_files": source_files,
    }

    score_label = (f"{_fmt_number(top2)}/{denominator} "
                   f"({_fmt_number(100 * top2 / denominator if top2 is not None else None, 1)}%)"
                   if top2 is not None else "Unavailable")
    top1_label = (f"{_fmt_number(top1)}/{denominator} "
                  f"({_fmt_number(100 * top1 / denominator if top1 is not None else None, 1)}%)"
                  if top1 is not None else "Unavailable")
    chart_rel = chart_path.name
    html_doc = f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">
<title>{html.escape(title)} · experiment report</title>
<style>
body{{font-family:Arial,sans-serif;color:#1f2937;line-height:1.45;max-width:980px;margin:24px auto;padding:0 20px;background:#f8fafc}}
main{{background:white;border:1px solid #dbe3ec;border-radius:12px;padding:24px;box-shadow:0 2px 10px #102a4312}}
h1{{font-size:24px;margin:0 0 4px}} h2{{margin-top:28px;border-bottom:1px solid #e5e7eb;padding-bottom:5px}}
.meta{{color:#64748b;font-size:13px}} table{{border-collapse:collapse;width:100%;margin:12px 0 20px}}
th,td{{border-bottom:1px solid #e5e7eb;padding:8px;text-align:left;vertical-align:top}} th{{width:35%;color:#475569}}
.score{{background:#fff7ed;border:2px solid #f59e0b;border-radius:10px;padding:13px 16px;font-size:17px}}
.score strong{{color:#b42318}} .note{{background:#f1f5f9;border-radius:8px;padding:12px}}
img{{width:100%;height:auto;border:1px solid #dbe3ec;border-radius:8px;background:white}}
code{{font-size:12px;overflow-wrap:anywhere}} ul{{padding-left:24px}}
</style></head><body><main>
<h1>{html.escape(title)}</h1>
<p class=\"meta\">Run <code>{html.escape(run_id)}</code> · status <strong>{html.escape(status)}</strong> · generated {html.escape(metadata['generated_utc'])}</p>
<div class=\"score\"><strong>Official-equivalent top 2: {html.escape(score_label)}</strong><br>Top 1: {html.escape(top1_label)} · score source: {html.escape(score_basis)} · full-panel denominator retained</div>
<h2>Run result</h2>
<table>{_rows_html([
    ("Hardware", html.escape(hardware_name)),
    ("Model", html.escape(str(metadata['model'] or 'Unavailable'))),
    ("Panel", html.escape(f"{metadata['panel']['name']} · {denominator} tasks / {query_count} queries")),
    ("Completed tasks", html.escape(f"{completed_tasks}/{denominator}")),
    ("Startup-inclusive elapsed", html.escape(_fmt_duration(elapsed))),
    ("Official top-2 points/hour", html.escape(_fmt_number(top2_per_hour))),
    ("Total tokens", html.escape(_fmt_number(total_tokens, 0))),
    ("Tokens per completed task", html.escape(_fmt_number(metadata['tokens']['total_per_completed_task'], 0))),
    ("Tokens per panel task", html.escape(_fmt_number(metadata['tokens']['total_per_panel_task'], 0))),
])}</table>
<h2>Official top-2 score over time</h2>
<p class=\"meta\">Red is top 2; the highlighted point is the latest recorded checkpoint{(' and authoritative terminal clock' if terminal_clock_included else '')}. Times include the teacher startup charge when this is a teacher-analysis coder arm. The 40% line is the study target.</p>
<img src=\"{html.escape(chart_rel)}\" alt=\"Official top 2 score over startup-inclusive elapsed time\">
<p class=\"meta\">Curve basis: {html.escape(curve_basis)} · {len(curve)} checkpoint(s) · no interpolation between observations.</p>
<h2>Implication for solves/hour on L4x4</h2><p class=\"note\">{html.escape(l4_implication)}</p>
<h2>Next experiment</h2><p>{html.escape(next_experiment)}</p>
<p><strong>Question:</strong> {html.escape(next_question)}</p>
<h2>Reproducibility</h2><p class=\"meta\">The accompanying metadata JSON records the run ID and SHA-256 hashes of the explicit status/score inputs used to make this report. Query labels and generated answers are not read by this generator.</p>
</main></body></html>\n"""

    html_path = run_dir / "EXPERIMENT_REPORT.html"
    metadata_path = run_dir / "EXPERIMENT_REPORT_METADATA.json"
    if write_html:
        html_path.write_text(html_doc, encoding="utf-8")
    if write_metadata:
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--hardware")
    parser.add_argument("--next-experiment")
    parser.add_argument("--next-question")
    parser.add_argument(
        "--artifacts-only", action="store_true",
        help="refresh the PNG and metadata without replacing an existing HTML report",
    )
    args = parser.parse_args()
    metadata = build_report(
        args.run_dir, hardware=args.hardware,
        next_experiment=args.next_experiment, next_question=args.next_question,
        write_html=not args.artifacts_only,
    )
    print(json.dumps({
        "run_id": metadata["run_id"],
        "status": metadata["status"],
        "score_status": metadata["score_status"],
        "top2_points": metadata["score"]["official_top2_points"],
        "top2_points_per_hour": metadata["score"]["official_top2_points_per_hour"],
        "html": metadata["artifacts"]["html"],
        "png": metadata["artifacts"]["png"],
        "metadata": metadata["artifacts"]["metadata"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
