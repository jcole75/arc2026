"""Implicit Grid Search Reporting Module.

Generates HTML + JSON reports for the implicit (list-based) grid search
combinations produced by expand_model_configurations in config.

Minimal, dependency-light implementation: pure string templates.
"""

from __future__ import annotations

import datetime
import html as html_lib
import json
import math
import time
import os
import re
import statistics
from typing import Any


REPORT_DIR = "test_reports"

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def ensure_report_dir(path: str = REPORT_DIR) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _make_hashable(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(
            (str(key), _make_hashable(child))
            for key, child in sorted(value.items(), key=lambda item: str(item[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_make_hashable(child) for child in value)
    if isinstance(value, set):
        return tuple(sorted((_make_hashable(child) for child in value), key=repr))
    try:
        hash(value)
        return value
    except TypeError:
        return json.dumps(value, sort_keys=True, default=str)


def _extract_task_coverage_details(data: dict[str, Any]) -> dict[str, Any]:
    existing = data.get("task_coverage")
    if isinstance(existing, dict) and existing and {
        "top1_solved_tasks",
        "top2_solved_tasks",
        "top_max_solved_tasks",
        "incorrect_task_ids",
    }.issubset(existing.keys()):
        return existing

    task_stats = data.get("task_stats") or {}
    scoring = data.get("scoring_results") or {}
    task_results = scoring.get("task_results") or []
    vote_metadata = scoring.get("vote_metadata") or {}

    loaded_task_keys = task_stats.get("loaded_task_keys")
    if not isinstance(loaded_task_keys, list):
        loaded_task_keys = []
    loaded_challenge_ids = task_stats.get("loaded_challenge_ids")
    if not isinstance(loaded_challenge_ids, list):
        loaded_challenge_ids = sorted({str(key).rsplit("_", 1)[0] for key in loaded_task_keys})

    attempted_ids: list[str] = []
    unattempted_detail_map: dict[str, dict[str, Any]] = {}
    scored_task_ids: set[str] = set()
    for row in task_results:
        if not isinstance(row, dict):
            continue
        task_id = row.get("task_id")
        if task_id is None:
            continue
        task_id_str = str(task_id)
        scored_task_ids.add(task_id_str)
        if row.get("attempted"):
            attempted_ids.append(task_id_str)
            continue
        unattempted_detail_map[task_id_str] = {
            "task_id": task_id_str,
            "max_attempts_used": row.get("max_attempts_used"),
            "pixel_accuracy_top2": row.get("pixel_accuracy_top2"),
        }

    vote_task_ids = {
        str(task_key).rsplit("_", 1)[0]
        for task_key in vote_metadata.keys()
        if isinstance(task_key, str)
    }

    unattempted_task_ids: list[str] = []
    unattempted_task_details: list[dict[str, Any]] = []
    unattempted_reason_summary: dict[str, int] = {}
    task_result_map: dict[str, dict[str, Any]] = {}
    for row in task_results:
        if not isinstance(row, dict):
            continue
        task_id = row.get("task_id")
        if task_id is None:
            continue
        task_result_map[str(task_id)] = row
    for task_id in loaded_challenge_ids:
        task_id_str = str(task_id)
        if task_id_str in attempted_ids:
            continue
        detail = dict(unattempted_detail_map.get(task_id_str) or {"task_id": task_id_str})
        if task_id_str not in scored_task_ids:
            reason = "missing_task_result"
        elif task_id_str not in vote_task_ids:
            reason = "no_final_prediction"
        else:
            reason = "vote_metadata_present_but_unattempted"
        detail["reason"] = reason
        detail["vote_metadata_present"] = task_id_str in vote_task_ids
        unattempted_task_ids.append(task_id_str)
        unattempted_task_details.append(detail)
        unattempted_reason_summary[reason] = unattempted_reason_summary.get(reason, 0) + 1

    metric_outcomes: dict[str, Any] = {}
    metric_aliases = {
        "top1_score": "top1",
        "top2_score": "top2",
        "top_max_score": "top_max",
    }
    for metric_key, metric_name in metric_aliases.items():
        solved_ids: list[str] = []
        incorrect_ids: list[str] = []
        for task_id in loaded_challenge_ids:
            task_id_str = str(task_id)
            row = task_result_map.get(task_id_str)
            metric_val = None
            attempted = False
            if isinstance(row, dict):
                attempted = bool(row.get("attempted"))
                try:
                    metric_val = float(row.get(metric_key))
                except Exception:
                    metric_val = None
            is_fully_correct = attempted and metric_val is not None and metric_val >= 1.0 - 1e-9
            if is_fully_correct:
                solved_ids.append(task_id_str)
            else:
                incorrect_ids.append(task_id_str)
        metric_outcomes[f"{metric_name}_solved_tasks"] = len(solved_ids)
        metric_outcomes[f"{metric_name}_solved_task_ids"] = solved_ids
        metric_outcomes[f"{metric_name}_incorrect_tasks"] = len(incorrect_ids)
        metric_outcomes[f"{metric_name}_incorrect_task_ids"] = incorrect_ids

    derived = {
        "attempted_task_ids": sorted(set(attempted_ids)),
        "unattempted_task_ids": unattempted_task_ids,
        "unattempted_task_details": unattempted_task_details,
        "unattempted_reason_summary": unattempted_reason_summary,
        "incorrect_task_ids": metric_outcomes.get("top2_incorrect_task_ids", []),
        **metric_outcomes,
    }
    if isinstance(existing, dict) and existing:
        merged = dict(existing)
        for key, value in derived.items():
            merged[key] = value
        return merged
    return derived


# ---------------------------------------------------------------------------
# Simple index builder for test report directories
# ---------------------------------------------------------------------------


def write_reports_index(output_dir: str, title: str = "Augmentation Reports") -> str:
    """Create a minimal index.html in output_dir linking to all *.html reports.

    Returns path to the created index file.
    """
    ensure_report_dir(output_dir)
    try:
        files = [f for f in os.listdir(output_dir) if f.endswith(".html") and f != "index.html"]
        files.sort()
        items = (
            "\n".join(f'<li><a href="{name}">{name}</a></li>' for name in files) or "<li><em>No reports found</em></li>"
        )
        index_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset='utf-8'>
            <title>{title}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ margin-bottom: 8px; }}
                .meta {{ color: #666; margin-bottom: 16px; }}
                ul {{ line-height: 1.7; }}
            </style>
        </head>
        <body>
            <h1>{title}</h1>
            <div class='meta'>Directory: {output_dir}</div>
            <ul>
                {items}
            </ul>
        </body>
        </html>
        """
        index_path = os.path.join(output_dir, "index.html")
        with open(index_path, "w", encoding="utf-8") as fh:
            fh.write(index_html)
        return index_path
    except Exception:
        # Fallback: best-effort empty index
        index_path = os.path.join(output_dir, "index.html")
        with open(index_path, "w", encoding="utf-8") as fh:
            fh.write("<html><body><p>No reports found.</p></body></html>")
        return index_path


# ---------------------------------------------------------------------------
# Core reporting
# ---------------------------------------------------------------------------


def build_html_report(title: str, run_id: str, combinations: list[dict[str, Any]], output_basename: str) -> str:
    """Build HTML string for grid search results.

    Each element of combinations should contain:
        combination_id, parameters_used (dict), status, duration_sec, score (dict|None), submission_path
    """
    timestamp = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    has_repeat_runs = any(isinstance(c.get("repeat_index"), int) for c in combinations)
    has_base_ids = any(
        c.get("base_combination_id") is not None and c.get("base_combination_id") != c.get("combination_id")
        for c in combinations
    )

    # Filter successful scores
    top2_scores = [
        c.get("score", {}).get("top2_score")
        for c in combinations
        if isinstance(c.get("score"), dict)
        and c.get("score", {}).get("top2_score") is not None
        and c.get("status") == "success"
    ]
    top_max_scores = [
        c.get("score", {}).get("top_max_score")
        for c in combinations
        if isinstance(c.get("score"), dict) and c.get("score", {}).get("top_max_score") is not None
    ]
    pix2_scores = [
        c.get("score", {}).get("pixel_acc_top2")
        for c in combinations
        if isinstance(c.get("score"), dict) and c.get("score", {}).get("pixel_acc_top2") is not None
    ]

    best_top2 = f"{max(top2_scores):.4f}" if top2_scores else "N/A"
    worst_top2 = f"{min(top2_scores):.4f}" if top2_scores else "N/A"
    avg_top2 = f"{statistics.mean(top2_scores):.4f}" if top2_scores else "N/A"

    best_top_max = f"{max(top_max_scores):.4f}" if top_max_scores else "N/A"
    worst_top_max = f"{min(top_max_scores):.4f}" if top_max_scores else "N/A"
    avg_top_max = f"{statistics.mean(top_max_scores):.4f}" if top_max_scores else "N/A"

    best_pix2 = f"{max(pix2_scores):.4f}" if pix2_scores else "N/A"
    worst_pix2 = f"{min(pix2_scores):.4f}" if pix2_scores else "N/A"
    avg_pix2 = f"{statistics.mean(pix2_scores):.4f}" if pix2_scores else "N/A"

    total = len(combinations)
    successes = sum(1 for c in combinations if c.get("status") == "success")
    failures = sum(1 for c in combinations if c.get("status") == "failed")

    # Sort combos (successful by descending top2_score first, then failures)
    def sort_key(c):
        score_dict = c.get("score")
        if not isinstance(score_dict, dict) or score_dict.get("top2_score") is None:
            return (1, 0)  # failures last
        return (0, -score_dict.get("top2_score", 0))

    sorted_combos = sorted(combinations, key=sort_key)

    # ---------------- Aggregations (collapsed across levels) ----------------
    def _score_tuple(c: dict[str, Any]) -> tuple[float, float, float, float, float] | None:
        s = c.get("score", {}) if isinstance(c.get("score"), dict) else {}
        if not s:
            return None
        try:
            return (
                float(s.get("top1_score")),
                float(s.get("top2_score")),
                float(s.get("top_max_score")),
                float(s.get("pixel_acc_top1")),
                float(s.get("pixel_acc_top2")),
            )
        except Exception:
            return None

    def _label_for(k: str) -> str:
        parts = k.split(".")
        return parts[-2] + "." + parts[-1] if len(parts) >= 2 else parts[-1]

    def _get_unique_success_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return deduped successful rows (latest self-ensemble kept)."""
        latest_by_signature: dict[tuple[tuple[str, Any], ...], dict[str, Any]] = {}
        for r in rows:
            if r.get("status") != "success":
                continue
            params = r.get("parameters_used", {}) or {}
            sig = tuple(sorted((key, _make_hashable(value)) for key, value in params.items()))
            if params.get("ensembling.enable_self_ensemble") is True:
                prev = latest_by_signature.get(sig)
                if prev is None or (r.get("combination_id", -1) > prev.get("combination_id", -1)):
                    latest_by_signature[sig] = r
            else:
                unique_sig = (*sig, ("_run", r.get("combination_id", 0)))
                latest_by_signature[unique_sig] = r
        return list(latest_by_signature.values())

    def _group_and_collapse(rows: list[dict[str, Any]], group_param: str) -> dict[str, dict[str, float]]:
        groups: dict[str, list[tuple[float, float, float, float, float, float]]] = {}
        for r in _get_unique_success_rows(rows):
            st = _score_tuple(r)
            if not st:
                continue
            params = r.get("parameters_used", {}) or {}
            gval = params.get(group_param)
            if gval is None:
                continue
            dur = float(r.get("duration_sec") or 0.0)
            groups.setdefault(str(gval), []).append((*st, dur))

        # Aggregate means
        out: dict[str, dict[str, float]] = {}
        for key, vals in groups.items():
            if not vals:
                continue
            # Unzip tuples
            t1 = [v[0] for v in vals]
            t2 = [v[1] for v in vals]
            tm = [v[2] for v in vals]
            p1 = [v[3] for v in vals]
            p2 = [v[4] for v in vals]
            du = [v[5] for v in vals]
            out[key] = {
                "avg_top1": statistics.mean(t1),
                "avg_top2": statistics.mean(t2),
                "avg_topmax": statistics.mean(tm),
                "avg_pixel1": statistics.mean(p1),
                "avg_pixel2": statistics.mean(p2),
                "avg_duration": statistics.mean(du),
                "count": float(len(vals)),
            }
        return out

    def _pairwise_collapse(rows: list[dict[str, Any]], key_a: str, key_b: str) -> dict[str, Any] | None:
        """Aggregate metrics for (param_a, param_b) interaction."""
        matrix: dict[str, dict[str, list[tuple[float, float, float, float, float, float]]]] = {}
        for r in _get_unique_success_rows(rows):
            st = _score_tuple(r)
            if not st:
                continue
            params = r.get("parameters_used", {}) or {}
            if key_a not in params or key_b not in params:
                continue
            va = params.get(key_a)
            vb = params.get(key_b)
            dur = float(r.get("duration_sec") or 0.0)
            matrix.setdefault(str(va), {}).setdefault(str(vb), []).append((*st, dur))

        if not matrix:
            return None

        # Aggregate matrix values
        agg_matrix: dict[str, dict[str, dict[str, float]]] = {}
        b_values: set[str] = set()
        for a_val, b_map in matrix.items():
            for b_val, vals in b_map.items():
                if not vals:
                    continue
                b_values.add(b_val)
                t1 = [v[0] for v in vals]
                t2 = [v[1] for v in vals]
                tm = [v[2] for v in vals]
                p1 = [v[3] for v in vals]
                p2 = [v[4] for v in vals]
                du = [v[5] for v in vals]
                agg_matrix.setdefault(a_val, {})[b_val] = {
                    "avg_top1": statistics.mean(t1),
                    "avg_top2": statistics.mean(t2),
                    "avg_topmax": statistics.mean(tm),
                    "avg_pixel1": statistics.mean(p1),
                    "avg_pixel2": statistics.mean(p2),
                    "avg_duration": statistics.mean(du),
                    "count": float(len(vals)),
                }

        def _sorted_keys(keys: list[str]) -> list[str]:
            try:
                numeric_keys = [float(k) for k in keys]
                return [str(k) for k in [x for _, x in sorted(zip(numeric_keys, keys))]]
            except Exception:
                return sorted(keys)

        values_a = _sorted_keys(list(matrix.keys()))
        values_b = _sorted_keys(list(b_values))
        return {
            "key_a": key_a,
            "key_b": key_b,
            "label_a": _label_for(key_a),
            "label_b": _label_for(key_b),
            "values_a": values_a,
            "values_b": values_b,
            "matrix": agg_matrix,
        }

    rows_html = []
    for c in sorted_combos:

        params_html = (
            "".join(
                f"<div class='param-item'><strong>{_label_for(k)}</strong>=<code>{v}</code></div>"
                for k, v in c.get("parameters_used", {}).items()
            )
            or "<em>None</em>"
        )

        score_dict = c.get("score")
        if isinstance(score_dict, dict):
            top1 = score_dict.get("top1_score")
            top2 = score_dict.get("top2_score")
            top_max = score_dict.get("top_max_score")
            pixel1 = score_dict.get("pixel_acc_top1")
            pixel2 = score_dict.get("pixel_acc_top2")
            num_cases = score_dict.get("num_test_cases")
            attempted_tasks = score_dict.get("attempted_tasks", num_cases)
            total_cases = score_dict.get("total_tasks")
            loaded_tasks = score_dict.get("loaded_tasks")
            unattempted_tasks = score_dict.get("unattempted_tasks")
            top1_solved_tasks = score_dict.get("top1_solved_tasks")
            top2_solved_tasks = score_dict.get("top2_solved_tasks")
            top_max_solved_tasks = score_dict.get("top_max_solved_tasks")
            incorrect_task_ids = score_dict.get("incorrect_task_ids")
            unattempted_task_ids = score_dict.get("unattempted_task_ids")
            unattempted_task_details = score_dict.get("unattempted_task_details")
            unattempted_reason_summary = score_dict.get("unattempted_reason_summary")
            attempted_percentage = score_dict.get("attempted_percentage")
            avg_pos = score_dict.get("avg_correct_position")
            median_pos = score_dict.get("median_correct_position")

            pos_str = ""
            if avg_pos is not None:
                pos_str = f"<div>AvgPos: {avg_pos:.2f}</div>"
                if median_pos is not None:
                    pos_str += f"<div>MedPos: {median_pos:.1f}</div>"
            case_str = f"<div>Cases: {num_cases}</div>"
            if loaded_tasks is not None:
                case_str = f"<div>Loaded: {loaded_tasks}</div><div>Attempted: {attempted_tasks}</div>"
                if unattempted_tasks is not None:
                    case_str += f"<div>Unattempted: {unattempted_tasks}</div>"
                if top1_solved_tasks is not None:
                    case_str += f"<div>Top-1 Solved: {top1_solved_tasks}</div>"
                if top2_solved_tasks is not None:
                    case_str += f"<div>Top-2 Solved: {top2_solved_tasks}</div>"
                if top_max_solved_tasks is not None:
                    case_str += f"<div>Top-Max Solved: {top_max_solved_tasks}</div>"
                if total_cases is not None and attempted_percentage is not None:
                    case_str += (
                        f"<div>Coverage: {attempted_percentage:.1f}% of file</div>"
                    )
                if isinstance(unattempted_reason_summary, dict) and unattempted_reason_summary:
                    reason_bits = ", ".join(
                        f"{html_lib.escape(str(reason))}={count}"
                        for reason, count in sorted(unattempted_reason_summary.items())
                    )
                    case_str += f"<div>Unattempted Reasons: {reason_bits}</div>"
                if isinstance(unattempted_task_ids, list) and unattempted_task_ids:
                    task_id_list = ", ".join(html_lib.escape(str(task_id)) for task_id in unattempted_task_ids)
                    case_str += (
                        "<details style='margin-top:4px;'>"
                        "<summary>Unattempted IDs</summary>"
                        f"<div style='margin-top:4px;white-space:normal;word-break:break-word;'><code>{task_id_list}</code></div>"
                        "</details>"
                    )
                if isinstance(incorrect_task_ids, list) and incorrect_task_ids:
                    incorrect_list = ", ".join(html_lib.escape(str(task_id)) for task_id in incorrect_task_ids)
                    case_str += (
                        "<details style='margin-top:4px;'>"
                        "<summary>Incorrect IDs (Top-2)</summary>"
                        f"<div style='margin-top:4px;white-space:normal;word-break:break-word;'><code>{incorrect_list}</code></div>"
                        "</details>"
                    )
                if isinstance(unattempted_task_details, list) and unattempted_task_details:
                    detail_chunks: list[str] = []
                    for detail in unattempted_task_details:
                        if not isinstance(detail, dict):
                            continue
                        task_id = html_lib.escape(str(detail.get("task_id") or "?"))
                        stage = html_lib.escape(str(detail.get("stage") or detail.get("reason") or "unknown"))
                        counts = (
                            f"raw={detail.get('raw_outputs', 0)}, "
                            f"parsed={detail.get('parsed_outputs', 0)}, "
                            f"valid={detail.get('valid_outputs', 0)}, "
                            f"final={detail.get('final_prediction_count', 0)}"
                        )
                        sample_html = ""
                        samples = detail.get("samples")
                        if isinstance(samples, list) and samples:
                            sample_lines: list[str] = []
                            for sample in samples[:2]:
                                if not isinstance(sample, dict):
                                    continue
                                sample_lines.append(
                                    "\n".join(
                                        [
                                            f"stage={sample.get('stage', '')}",
                                            f"task_key={sample.get('task_key', '')}",
                                            f"raw={sample.get('raw_text_preview', '')}",
                                            f"parsed={sample.get('parsed_preview', '')}",
                                            f"decoder={sample.get('decoder_preview', '')}",
                                        ]
                                    )
                                )
                            if sample_lines:
                                sample_html = (
                                    "<details style='margin:4px 0 0 12px;'>"
                                    "<summary>Examples</summary>"
                                    + "".join(
                                        f"<pre style='white-space:pre-wrap;word-break:break-word;'>"
                                        f"{html_lib.escape(line)}</pre>"
                                        for line in sample_lines
                                    )
                                    + "</details>"
                                )
                        detail_chunks.append(f"<div><strong>{task_id}</strong>: {stage} ({counts}){sample_html}</div>")
                    if detail_chunks:
                        case_str += (
                            "<details style='margin-top:4px;'>"
                            "<summary>Unattempted Diagnostics</summary>"
                            + "".join(detail_chunks)
                            + "</details>"
                        )
            elif total_cases is not None and attempted_percentage is not None:
                case_str = (
                    f"<div>Cases: {num_cases}/{total_cases}</div>"
                    f"<div>Coverage: {attempted_percentage:.1f}%</div>"
                )
            score_str = (
                f"""
            <div class='score-details'>
                <div>Top1: {top1:.3f}</div>
                <div>Top2: {top2:.3f}</div>
                <div>TopMax: {top_max:.3f}</div>
                <div>BestPix@1: {pixel1:.3f}</div>
                <div>BestPix@2: {pixel2:.3f}</div>
                {case_str}
                {pos_str}
            </div>
            """
                if top1 is not None
                else "—"
            )
        else:
            score_str = "—"

        status = c.get("status", "unknown")
        status_class = "status-success" if status == "success" else "status-failed"
        duration = c.get("duration_sec")
        duration_str = f"{duration:.1f}s" if isinstance(duration, (int, float)) else "—"
        combo_id = c.get("combination_id")
        base_id = c.get("base_combination_id")
        repeat_idx = c.get("repeat_index")
        sub_bits: list[str] = []
        if has_base_ids and base_id is not None:
            sub_bits.append(f"base {base_id}")
        if has_repeat_runs and repeat_idx is not None:
            sub_bits.append(f"repeat {repeat_idx + 1}")
        run_identifier = c.get('run_id')
        if run_identifier:
            sub_bits.append(f"run {run_identifier}")
        sub_html = f"<div class='sub-id'>{' · '.join(sub_bits)}</div>" if sub_bits else ""
        run_title_value = c.get('run_title')
        if run_title_value:
            safe_title = html_lib.escape(str(run_title_value))
            sub_html += f"<div class='sub-id'>{safe_title}</div>"
        rows_html.append(f"""
        <tr class='{status_class}'>
            <td>{combo_id}{sub_html}</td>
            <td>{score_str}</td>
            <td>{duration_str}</td>
            <td>{status}</td>
            <td><div class='parameters-cell'>{params_html}</div></td>
            <td><code>{os.path.basename(str(c.get("submission_path") or ""))}</code></td>
        </tr>
        """)

    # Build inline script separately to avoid f-string brace escaping
    # Serialize aggregated data for client-side charts
    import json as _json

    # Auto-detect varying parameters across combinations and aggregate for each
    # Only include parameters that vary across runs (more than one unique value)
    param_values: dict[str, set] = {}
    for c in combinations:
        for k, v in (c.get("parameters_used") or {}).items():
            param_values.setdefault(k, set()).add(str(v))
    varying_params = [k for k, s in param_values.items() if len(s) > 1]

    # Build aggregations for all varying params
    agg_all: dict[str, dict[str, Any]] = {}
    for k in varying_params:
        data = _group_and_collapse(combinations, k)
        if data:
            agg_all[k] = {
                "label": ".".join(k.split(".")[-2:]) if len(k.split(".")) >= 2 else k,
                "groups": data,
            }

    # Build per-parameter run-level series (Top-2) for every varying param
    param_runs: dict[str, dict[str, Any]] = {}
    for c in combinations:
        if c.get("status") != "success":
            continue
        score_dict = c.get("score", {}) if isinstance(c.get("score"), dict) else {}
        top2_val = score_dict.get("top2_score")
        if top2_val is None:
            continue
        params = c.get("parameters_used", {}) or {}
        duration_val = float(c.get("duration_sec") or 0.0)
        for k, v in params.items():
            entry = param_runs.setdefault(
                k,
                {
                    "label": ".".join(k.split(".")[-2:]) if len(k.split(".")) >= 2 else k,
                    "points": [],
                    "groups": {},
                    "is_numeric": True,
                },
            )
            entry["points"].append({"value": str(v), "y": float(top2_val)})
            grp = entry["groups"].setdefault(str(v), {"scores": [], "durations": [], "raw_value": v})
            grp["scores"].append(float(top2_val))
            grp["durations"].append(duration_val)
            if entry["is_numeric"]:
                try:
                    float(v)
                except Exception:
                    entry["is_numeric"] = False

    # Add simple stats (mean, 95% CI) to groups
    for entry in param_runs.values():
        labels = list(entry["groups"].keys())
        if entry.get("is_numeric") and labels:
            try:
                sorted_pairs = sorted(((float(k), k) for k in labels), key=lambda t: t[0])
                entry["order"] = [orig for _, orig in sorted_pairs]
            except Exception:
                entry["order"] = sorted(labels)
                entry["is_numeric"] = False
        else:
            entry["order"] = sorted(labels)

        for g in entry["groups"].values():
            vals = g["scores"]
            n = len(vals)
            mean = statistics.mean(vals) if vals else 0.0
            std = statistics.pstdev(vals) if n > 1 else 0.0
            se = std / math.sqrt(n) if n else 0.0
            margin = 1.96 * se
            g["mean"] = mean
            g["ci_low"] = mean - margin
            g["ci_high"] = mean + margin
            g["n"] = n
            g["avg_duration"] = statistics.mean(g["durations"]) if g["durations"] else 0.0

    # Pairwise interaction aggregates for all varying parameter pairs
    pairwise_all: list[dict[str, Any]] = []
    for i, pa in enumerate(varying_params):
        for pb in varying_params[i + 1 :]:
            pair_data = _pairwise_collapse(combinations, pa, pb)
            if pair_data:
                pairwise_all.append(pair_data)

    agg_json = _json.dumps({"all": agg_all, "pairwise": pairwise_all})
    param_runs_json = _json.dumps(param_runs)
    pairwise_json = _json.dumps({"pairs": pairwise_all})

    script_block = """
<script>
// Lightweight charts with Canvas2D, parsing the table
(function(){
  function parseRows(){
    const rows = Array.from(document.querySelectorAll('tbody tr'));
    const out = [];
    for(const tr of rows){
      const tds = tr.querySelectorAll('td');
      if(tds.length < 4) continue;
      const id = (tds[0].textContent||'').trim();
      const scoreBox = tds[1];
      const durTxt = (tds[2].textContent||'').trim();
      const durSec = parseFloat(durTxt.replace(/s$/,'')) || 0;
      const m = {top1:null, top2:null, topmax:null, pix1:null, pix2:null, cases:null};
      scoreBox.querySelectorAll('.score-details div').forEach(div=>{
        const s = div.textContent.trim();
        const [k,v] = s.split(':').map(x=>x.trim());
        if(!k||!v) return;
        const val = parseFloat(v);
        const kk = k.toLowerCase();
        if(kk.startsWith('top1')) m.top1 = val;
        else if(kk.startsWith('top2')) m.top2 = val;
        else if(kk.startsWith('topmax')) m.topmax = val;
        else if(kk.startsWith('pixel1')) m.pix1 = val;
        else if(kk.startsWith('pixel2')) m.pix2 = val;
        else if(kk.startsWith('cases')) m.cases = parseInt(v,10);
      });
      out.push({id, durSec, ...m});
    }
    out.sort((a,b)=>(parseInt(a.id,10)||0)-(parseInt(b.id,10)||0));
    return out;
  }
  function drawAxes(ctx, rect, yMin, yMax){
    const {x,y,w,h} = rect; ctx.save(); ctx.strokeStyle='#ccc'; ctx.lineWidth=1; ctx.strokeRect(x,y,w,h);
    const steps=5; ctx.fillStyle='#666'; ctx.font='10px sans-serif';
    for(let i=0;i<=steps;i++){ const yy=y+h-(h*i/steps); ctx.beginPath(); ctx.moveTo(x,yy); ctx.lineTo(x+w,yy); ctx.stroke();
      const val=(yMin+(yMax-yMin)*i/steps).toFixed(2); ctx.fillText(val, x-28, yy+3); }
    ctx.restore();
  }
  function bar(canvas, labels, values, color){
    const ctx=canvas.getContext('2d'); ctx.clearRect(0,0,canvas.width,canvas.height);
    const pad={l:40,r:10,t:10,b:28}; const area={x:pad.l,y:pad.t,w:canvas.width-pad.l-pad.r,h:canvas.height-pad.t-pad.b};
    const min=0, max=Math.max(1, ...values, 1); drawAxes(ctx, area, min, max);
    const n=values.length; const barW=Math.max(8, (area.w/Math.max(1,n))*0.7);
    ctx.fillStyle=color||'#667eea'; ctx.strokeStyle='#556cd6'; ctx.lineWidth=1;
    values.forEach((v,i)=>{ const x=area.x+(i+0.5)*(area.w/n)-barW/2; const h=((v-min)/(max-min||1))*area.h; const y=area.y+area.h-h;
      ctx.fillRect(x,y,barW,h); ctx.strokeRect(x,y,barW,h); ctx.fillStyle='#333'; ctx.font='10px sans-serif'; ctx.textAlign='center';
      ctx.fillText(String(labels[i]), x+barW/2, area.y+area.h+14); ctx.fillStyle=color||'#667eea'; });
  }
  function scatter(canvas, xs, ys, color){
    const ctx=canvas.getContext('2d'); ctx.clearRect(0,0,canvas.width,canvas.height);
    const pad={l:40,r:10,t:10,b:28}; const area={x:pad.l,y:pad.t,w:canvas.width-pad.l-pad.r,h:canvas.height-pad.t-pad.b};
    const xMin=Math.min(...xs), xMax=Math.max(...xs); const yMin=0, yMax=Math.max(1, ...ys, 1); drawAxes(ctx, area, yMin, yMax);
    ctx.fillStyle=color||'#e67e22'; const toXY=(xv,yv)=>({ x: area.x + ((xv-xMin)/(xMax-xMin||1))*area.w, y: area.y+area.h - ((yv-yMin)/(yMax-yMin||1))*area.h });
    for(let i=0;i<xs.length;i++){ const p=toXY(xs[i], ys[i]); ctx.beginPath(); ctx.arc(p.x,p.y,4,0,Math.PI*2); ctx.fill(); }
  }
  function grouped(canvas, labels, series, colors, legend){
    const ctx=canvas.getContext('2d'); ctx.clearRect(0,0,canvas.width,canvas.height);
    const pad={l:40,r:10,t:10,b:28}; const area={x:pad.l,y:pad.t,w:canvas.width-pad.l-pad.r,h:canvas.height-pad.t-pad.b};
    const all=series.flat(); const min=0, max=Math.max(1, ...all, 1); drawAxes(ctx, area, min, max);
    const n=labels.length, g=series.length; const groupW=(area.w/Math.max(1,n))*0.8; const barW=Math.max(6, groupW/Math.max(1,g));
    for(let i=0;i<n;i++){ const baseX=area.x+(i+0.5)*(area.w/n)-groupW/2; for(let j=0;j<g;j++){ const v=series[j][i]; const h=((v-min)/(max-min||1))*area.h;
        const x=baseX+j*barW; const y=area.y+area.h-h; ctx.fillStyle=colors[j%colors.length]; ctx.fillRect(x,y,barW,h); }
      ctx.fillStyle='#333'; ctx.font='10px sans-serif'; ctx.textAlign='center'; ctx.fillText(String(labels[i]), baseX+groupW/2, area.y+area.h+14); }
    // legend
    let lx=area.x+area.w-110, ly=area.y+6; for(let k=0;k<legend.length;k++){ ctx.fillStyle=colors[k%colors.length]; ctx.fillRect(lx, ly+k*14,10,10);
      ctx.fillStyle='#333'; ctx.fillText(legend[k], lx+14, ly+9+k*14); }
  }
  function barWithCIAndPoints(canvas, labels, means, lows, highs, pointsByLabel, color){
    const ctx=canvas.getContext('2d'); ctx.clearRect(0,0,canvas.width,canvas.height);
    const pad={l:46,r:12,t:12,b:34}; const area={x:pad.l,y:pad.t,w:canvas.width-pad.l-pad.r,h:canvas.height-pad.t-pad.b};
    const min=Math.min(0, ...lows); const max=Math.max(1, ...highs, 1); drawAxes(ctx, area, min, max);
    const n=means.length; const barW=Math.max(12, (area.w/Math.max(1,n))*0.55);
    ctx.strokeStyle='#333'; ctx.fillStyle=color||'#1f77b4';
    for(let i=0;i<n;i++){
      const cx=area.x+(i+0.5)*(area.w/n);
      const mean=means[i], low=lows[i], high=highs[i];
      const yMean=area.y+area.h-((mean-min)/(max-min||1))*area.h;
      const yLow=area.y+area.h-((low-min)/(max-min||1))*area.h;
      const yHigh=area.y+area.h-((high-min)/(max-min||1))*area.h;
      ctx.beginPath(); ctx.moveTo(cx, yLow); ctx.lineTo(cx, yHigh); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx-barW*0.3, yLow); ctx.lineTo(cx+barW*0.3, yLow); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx-barW*0.3, yHigh); ctx.lineTo(cx+barW*0.3, yHigh); ctx.stroke();
      const xBar=cx-barW/2; const yBar=yMean-barW*0.14; const hBar=barW*0.28;
      ctx.fillRect(xBar, yBar, barW, hBar);
      ctx.fillStyle='#333'; ctx.font='10px sans-serif'; ctx.textAlign='center'; ctx.fillText(String(labels[i]), cx, area.y+area.h+16);
      ctx.fillStyle=color||'#1f77b4';

      // Overlay jittered run-level points
      const pts = pointsByLabel[labels[i]] || [];
      const jitter = (seed) => { const x=Math.sin(seed*999 + seed*seed)*43758.5453; return (x - Math.floor(x)); };
      ctx.fillStyle='rgba(0,0,0,0.18)'; ctx.strokeStyle='rgba(255,255,255,0.6)';
      pts.forEach((yVal, idx) => {
        const j = (jitter(idx + i*13) - 0.5) * barW * 0.6;
        const py = area.y+area.h-((yVal-min)/(max-min||1))*area.h;
        ctx.beginPath(); ctx.arc(cx + j, py, 3, 0, Math.PI*2); ctx.fill(); ctx.stroke();
      });
      ctx.fillStyle=color||'#1f77b4';
      ctx.strokeStyle='#333';
    }
  }
  function heatmap(canvas, rows, cols, values, opts){
    const ctx = canvas.getContext('2d'); ctx.clearRect(0,0,canvas.width,canvas.height);
    if(!rows.length || !cols.length) return;
    const pad={l:70,r:80,t:30,b:48};
    const area={x:pad.l,y:pad.t,w:canvas.width-pad.l-pad.r,h:canvas.height-pad.t-pad.b};
    const flat = values.flat().filter(v=>isFinite(v));
    const min = flat.length ? Math.min(...flat) : 0;
    const max = flat.length ? Math.max(...flat) : 1;
    const scaleColor = (v)=>{
      const t = (v - min) / (max - min || 1);
      const r = Math.round(11 + (245-11)*t);
      const g = Math.round(114 + (159-114)*t);
      const b = Math.round(196 + (0-196)*t);
      return `rgb(${r},${g},${b})`;
    };
    const cellW = area.w / cols.length;
    const cellH = area.h / rows.length;
    for(let i=0;i<rows.length;i++){
      for(let j=0;j<cols.length;j++){
        const v = values[i]?.[j];
        ctx.fillStyle = isFinite(v) ? scaleColor(v) : '#e9ecef';
        ctx.fillRect(area.x + j*cellW, area.y + i*cellH, cellW, cellH);
      }
    }
    ctx.strokeStyle='rgba(0,0,0,0.2)';
    for(let i=0;i<=rows.length;i++){ const y=area.y+i*cellH; ctx.beginPath(); ctx.moveTo(area.x,y); ctx.lineTo(area.x+area.w,y); ctx.stroke(); }
    for(let j=0;j<=cols.length;j++){ const x=area.x+j*cellW; ctx.beginPath(); ctx.moveTo(x,area.y); ctx.lineTo(x,area.y+area.h); ctx.stroke(); }
    ctx.fillStyle='#333'; ctx.font='10px sans-serif'; ctx.textAlign='center';
    cols.forEach((c, j)=> ctx.fillText(c, area.x + j*cellW + cellW/2, area.y+area.h+14));
    ctx.textAlign='right';
    rows.forEach((r,i)=> ctx.fillText(r, area.x-6, area.y + i*cellH + cellH/2 + 3));

    // Legend
    const lx = area.x + area.w + 16, ly = area.y, lh = area.h;
    const lgSteps = 40;
    for(let s=0;s<=lgSteps;s++){
      const t=s/lgSteps; const val=min + t*(max-min); ctx.fillStyle=scaleColor(val);
      ctx.fillRect(lx, ly + (1-t)*lh, 14, lh/lgSteps + 1);
    }
    ctx.fillStyle='#333'; ctx.font='10px sans-serif'; ctx.textAlign='left';
    ctx.fillText((opts?.title || 'Top-2'), lx-2, area.y-8);
    ctx.fillText(min.toFixed(3), lx+20, ly+lh+4);
    ctx.fillText(max.toFixed(3), lx+20, ly+8);
  }
  function init(){
    const d=parseRows(); if(!d.length) return; const labels=d.map(x=>x.id), top2=d.map(x=>x.top2||0), topmax=d.map(x=>x.topmax||0), dur=d.map(x=>x.durSec||0), pix1=d.map(x=>x.pix1||0), pix2=d.map(x=>x.pix2||0);
    bar(document.getElementById('chartTop2Bar'), labels, top2, '#667eea');
    scatter(document.getElementById('chartDurScatter'), dur, top2, '#e67e22');
    grouped(document.getElementById('chartTopCompare'), labels, [top2, topmax], ['#4caf50','#03a9f4'], ['Top-2','Top-Max']);
    bar(document.getElementById('chartPix2Bar'), labels, pix2, '#9c27b0');
    grouped(document.getElementById('chartPixCompare'), labels, [pix1, pix2], ['#ff9800','#9c27b0'], ['Pixel-1','Pixel-2']);

    const agg = __AGG_JSON__;
    const aggWrap = document.getElementById('aggSections');
    const paramRuns = __PARAM_RUNS__;
    const paramWrap = document.getElementById('paramSections');
    const pairWrap = document.getElementById('pairSections');
    const pairData = __PAIR_JSON__;

    // Aggregated charts (automatic for all varying parameters)
    if (agg && agg.all && aggWrap){
      const colorPalette = ['#2ecc71','#03a9f4','#9c27b0','#ff9800','#667eea','#e67e22'];
      Object.keys(agg.all).forEach((paramKey, idx) => {
        const entry = agg.all[paramKey];
        const label = entry.label || paramKey;
        const groups = entry.groups || {};
        const block = document.createElement('div');
        block.className = 'chart-card';
        block.style.cssText = 'background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;';
        const title = document.createElement('div');
        title.style.cssText = 'font-weight:600;margin:2px 0 8px;';
        title.textContent = label + ' (avg Top-2)';
        block.appendChild(title);
        const canvas = document.createElement('canvas'); canvas.width=520; canvas.height=240; block.appendChild(canvas);
        const tw = document.createElement('div'); tw.className='table-wrapper';
        const table = document.createElement('table'); table.style.cssText='width:100%; border-collapse:collapse;';
        table.innerHTML = '<thead><tr><th>'+label+'</th><th>Top1</th><th>Top2</th><th>TopMax</th><th>BestPix@1</th><th>BestPix@2</th><th>Duration(s)</th><th>N</th></tr></thead><tbody></tbody>';
        tw.appendChild(table); block.appendChild(tw); aggWrap.appendChild(block);
        const keysRaw = Object.keys(groups);
        const numeric = keysRaw.every(k => !isNaN(Number(k)));
        const keys = numeric ? keysRaw.map(Number).sort((a,b)=>a-b) : keysRaw.sort();
        const vals = keys.map(k => groups[String(k)].avg_top2 || 0);
        bar(canvas, keys, vals, colorPalette[idx % colorPalette.length]);
        const tbody = table.querySelector('tbody');
        keys.forEach(k => { const m = groups[String(k)]; const tr = document.createElement('tr');
          tr.innerHTML = `<td>${k}</td><td>${(m.avg_top1||0).toFixed(3)}</td><td>${(m.avg_top2||0).toFixed(3)}</td><td>${(m.avg_topmax||0).toFixed(3)}</td><td>${(m.avg_pixel1||0).toFixed(3)}</td><td>${(m.avg_pixel2||0).toFixed(3)}</td><td>${(m.avg_duration||0).toFixed(1)}</td><td>${(m.count||0)}</td>`;
          tbody.appendChild(tr);
        });
      });
    }

    // Param-specific charts (bars + CI + jittered runs)
    if (paramRuns && paramWrap) {
      const palette = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#17becf','#2ecc71','#e67e22'];
      Object.keys(paramRuns).forEach((key, idx) => {
        const entry = paramRuns[key];
        const groups = entry.groups || {};
        const labels = (entry.order && entry.order.length) ? entry.order : Object.keys(groups);
        if (!labels.length) return;
        const block = document.createElement('div');
        block.className = 'chart-card';
        block.style.cssText = 'background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;';
        const title = document.createElement('div');
        title.style.cssText = 'font-weight:600;margin:2px 0 8px;';
        title.textContent = (entry.label || key) + ' · Top-2 by value';
        block.appendChild(title);
        const c1 = document.createElement('canvas'); c1.width=560; c1.height=260; block.appendChild(c1);
        const means = labels.map(k=> (groups[k]?.mean) ?? 0);
        const lows = labels.map(k=> (groups[k]?.ci_low) ?? 0);
        const highs = labels.map(k=> (groups[k]?.ci_high) ?? 0);
        const pointsByLabel = {};
        (entry.points||[]).forEach(p=>{
          const lab = String(p.value);
          const yVal = typeof p.y === 'number' ? p.y : null;
          if (!isFinite(yVal)) return;
          (pointsByLabel[lab] = pointsByLabel[lab] || []).push(yVal);
        });
        barWithCIAndPoints(c1, labels, means, lows, highs, pointsByLabel, palette[idx%palette.length]);

        const tw = document.createElement('div'); tw.className='table-wrapper'; tw.style.marginTop='8px';
        const table = document.createElement('table'); table.style.cssText='width:100%; border-collapse:collapse;';
        table.innerHTML = '<thead><tr><th>Value</th><th>Top2</th><th>95% CI</th><th>N</th><th>Avg Duration(s)</th></tr></thead><tbody></tbody>';
        const tbody = table.querySelector('tbody');
        labels.forEach((lab)=>{ const g = groups[lab] || {}; const tr = document.createElement('tr');
          const low = g.ci_low ?? 0, hi = g.ci_high ?? 0;
          tr.innerHTML = `<td>${lab}</td><td>${(g.mean||0).toFixed(3)}</td><td>${low.toFixed(3)} – ${hi.toFixed(3)}</td><td>${g.n||0}</td><td>${(g.avg_duration||0).toFixed(1)}</td>`;
          tbody.appendChild(tr);
        });
        tw.appendChild(table); block.appendChild(tw);
        paramWrap.appendChild(block);
      });
    }

    // Pairwise interactions (grouped bars + heatmaps)
    const pairs = (agg && agg.pairwise) ? agg.pairwise : (pairData && pairData.pairs) || [];
    if (pairWrap && pairs.length){
      const palette = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#17becf','#2ecc71','#f1c40f'];
      pairs.forEach((pair, idx) => {
        const labelsA = pair.values_a || [];
        const labelsB = pair.values_b || [];
        if(!labelsA.length || !labelsB.length) return;
        const matrix = pair.matrix || {};
        const block = document.createElement('div');
        block.className = 'chart-card';
        block.style.cssText = 'background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;';
        const title = document.createElement('div');
        title.style.cssText = 'font-weight:600;margin:2px 0 8px;';
        title.textContent = `${pair.label_a || pair.key_a} × ${pair.label_b || pair.key_b} · Top-2 interactions`;
        block.appendChild(title);
        const wrap = document.createElement('div');
        wrap.style.display='grid';
        wrap.style.gridTemplateColumns='repeat(auto-fit,minmax(320px,1fr))';
        wrap.style.gap='10px';
        const cBar = document.createElement('canvas'); cBar.width=520; cBar.height=260;
        const cHeat = document.createElement('canvas'); cHeat.width=520; cHeat.height=260;
        wrap.appendChild(cBar); wrap.appendChild(cHeat); block.appendChild(wrap);

        const series = labelsB.map((b)=> labelsA.map(a=> ((matrix[a]||{})[b]||{}).avg_top2 || 0));
        grouped(cBar, labelsA, series, palette, labelsB);

        const gridVals = labelsA.map(a=> labelsB.map(b=> ((matrix[a]||{})[b]||{}).avg_top2 ?? NaN));
        heatmap(cHeat, labelsA, labelsB, gridVals, {title:'Top-2'});

        const hint = document.createElement('div');
        hint.style.cssText='font-size:0.85em;color:#555;margin-top:6px;';
        hint.textContent = 'Grouped bars show Top-2 per '+(pair.label_b||pair.key_b)+' inside each '+(pair.label_a||pair.key_a)+' value; heatmap highlights interaction strength.';
        block.appendChild(hint);
        pairWrap.appendChild(block);
      });
    }
  }
  try{ init(); }catch(e){ console && console.warn && console.warn('Chart init failed', e); }
})();
</script>
"""
    # Safely inject JSON without interfering with JS braces in the template
    script_block = (
        script_block.replace("__AGG_JSON__", agg_json)
        .replace("__PARAM_RUNS__", param_runs_json)
        .replace("__PAIR_JSON__", pairwise_json)
    )

    report_html = f"""<!DOCTYPE html>
<html lang='en'>
<head>
<meta charset='UTF-8'/>
<title>Grid Search Results - {title}</title>
<style>
body {{ font-family: 'Segoe UI', Arial, sans-serif; background:#f5f5f7; margin:0; padding:20px; }}
.container {{ max-width:1400px; margin:0 auto; background:#fff; padding:30px; border-radius:12px; box-shadow:0 4px 12px rgba(0,0,0,0.07); }}
h1 {{ margin:0 0 10px; }}
.subtitle {{ color:#666; margin:4px 0 12px; }}
.stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:16px; margin:25px 0; }}
.card {{ background:linear-gradient(135deg,#667eea,#764ba2); color:#fff; padding:16px 18px; border-radius:10px; }}
.card h3 {{ margin:0 0 10px; font-size:1.05em; letter-spacing:0.5px; }}
.metric {{ display:flex; justify-content:space-between; font-size:0.9em; margin:4px 0; }}
.table-wrapper {{ overflow-x:auto; }}
.table-wrapper table {{ width:100%; border-collapse:collapse; }}
th, td {{ padding:8px 10px; font-size:0.8em; }}
th {{ background:#222; color:#fff; position:sticky; top:0; }}
tr:nth-child(even) {{ background:#fafafa; }}
.status-success td {{ border-left:4px solid #2ecc71; }}
.status-failed td {{ border-left:4px solid #e74c3c; }}
.parameters-cell {{ display:flex; flex-wrap:wrap; gap:4px; }}
.param-item {{ background:#eef1f7; padding:2px 6px; border-radius:4px; }}
.score-details {{ font-size:0.75em; line-height:1.2; }}
.score-details div {{ margin:1px 0; }}
.sub-id {{ font-size:0.7em; color:#777; }}
footer {{ margin-top:40px; text-align:center; font-size:0.75em; color:#777; }}
</style>
</head>
<body>
<div class='container'>
  <h1>🔍 Grid Search Results</h1>
  <div class='subtitle'>Report ID: {run_id}</div>
  <div class='subtitle'>Generated: {timestamp}</div>
  <div class='stats-grid'>
    <div class='card'>
      <h3>Overview</h3>
      <div class='metric'><span>Total Combinations</span><span>{total}</span></div>
      <div class='metric'><span>Successes</span><span>{successes}</span></div>
      <div class='metric'><span>Failures</span><span>{failures}</span></div>
      <div class='metric'><span>Success Rate</span><span>{(successes / total * 100 if total else 0):.1f}%</span></div>
    </div>
    <div class='card'>
      <h3>Top-2 Scores</h3>
      <div class='metric'><span>Best</span><span>{best_top2}</span></div>
      <div class='metric'><span>Worst</span><span>{worst_top2}</span></div>
      <div class='metric'><span>Average</span><span>{avg_top2}</span></div>
    </div>
    <div class='card'>
      <h3>Top-Max Scores</h3>
      <div class='metric'><span>Best</span><span>{best_top_max}</span></div>
      <div class='metric'><span>Worst</span><span>{worst_top_max}</span></div>
      <div class='metric'><span>Average</span><span>{avg_top_max}</span></div>
    </div>
    <div class='card'>
      <h3>Pixel Acc (Top-2)</h3>
      <div class='metric'><span>Best</span><span>{best_pix2}</span></div>
      <div class='metric'><span>Worst</span><span>{worst_pix2}</span></div>
      <div class='metric'><span>Average</span><span>{avg_pix2}</span></div>
    </div>
  </div>
  <h2 style="margin-top:28px;">📈 Visualizations</h2>
  <div class="charts" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px;margin:14px 0 24px;align-items:start;">
    <div class="chart-card" style="background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;">
      <div style="font-weight:600;margin:2px 0 8px;">Top-2 Score by Run</div>
      <canvas id="chartTop2Bar" width="520" height="260"></canvas>
    </div>
    <div class="chart-card" style="background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;">
      <div style="font-weight:600;margin:2px 0 8px;">Duration vs Top-2 (scatter)</div>
      <canvas id="chartDurScatter" width="520" height="260"></canvas>
    </div>
    <div class="chart-card" style="background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;">
      <div style="font-weight:600;margin:2px 0 8px;">Top-Max vs Top-2 (comparison)</div>
      <canvas id="chartTopCompare" width="520" height="260"></canvas>
    </div>
    <div class="chart-card" style="background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;">
      <div style="font-weight:600;margin:2px 0 8px;">Pixel-2 by Run</div>
      <canvas id="chartPix2Bar" width="520" height="260"></canvas>
    </div>
    <div class="chart-card" style="background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;">
      <div style="font-weight:600;margin:2px 0 8px;">Pixel-1 vs Pixel-2 (comparison)</div>
      <canvas id="chartPixCompare" width="520" height="260"></canvas>
    </div>
  </div>
  <h2 style="margin-top:28px;">📊 Aggregations (Collapsed Across Levels)</h2>
  <div id="aggSections" class="charts" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px;margin:14px 0 24px;align-items:start;"></div>
  <h2 style="margin-top:12px;">🔬 Parameter-focused Charts</h2>
  <div id="paramSections" class="charts" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px;margin:10px 0 24px;align-items:start;"></div>
  <h2 style="margin-top:12px;">🧩 Interactions & Heatmaps</h2>
  <div id="pairSections" class="charts" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:18px;margin:10px 0 24px;align-items:start;"></div>
  <div class='table-wrapper'>
    <table>
      <thead>
        <tr>
          <th>ID</th><th>Score</th><th>Duration</th><th>Status</th><th>Parameters</th><th>Submission</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </div>
  <footer>Implicit Grid Search Report · {timestamp}</footer>
{script_block}
</body></html>"""
    return report_html


def write_reports(title: str, run_id: str, combinations: list[dict[str, Any]], output_prefix: str) -> dict[str, str]:
    ensure_report_dir()
    report_html = build_html_report(title, run_id, combinations, output_prefix)
    # Include run_id in filenames to avoid overwriting and improve traceability
    html_path = os.path.join(REPORT_DIR, f"{output_prefix}_{run_id}.html")
    json_path = os.path.join(REPORT_DIR, f"{output_prefix}_{run_id}.json")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(report_html)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "title": title,
                "run_id": run_id,
                "generated": datetime.datetime.utcnow().isoformat(),
                "combinations": combinations,
            },
            f,
            indent=2,
        )
    return {"html": html_path, "json": json_path}


# ---------------------------------------------------------------------------
# Simple metric extraction from run logs
# ---------------------------------------------------------------------------

_ERROR_PATTERNS = [
    re.compile(r"TTT failed for .*"),
    re.compile(r"Training failed: .*"),
    re.compile(r"Pretraining failed: .*"),
    re.compile(r"Inference failed: .*"),
    re.compile(r"RuntimeError: .*"),
    re.compile(r"CUDA out of memory.*"),
    re.compile(r"Out of memory.*"),
]


def _tail_text(path: str, max_bytes: int = 2_000_000) -> str:
    try:
        with open(path, "rb") as f:
            try:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - max_bytes))
            except OSError:
                f.seek(0)
            data = f.read()
        return data.decode("utf-8", errors="ignore")
    except Exception:
        return ""


def _extract_error_from_text(text: str) -> str | None:
    if not text:
        return None
    lines = text.splitlines()
    for pattern in _ERROR_PATTERNS:
        last = None
        for line in lines:
            if pattern.search(line):
                last = line.strip()
        if last:
            return last
    for line in reversed(lines):
        if "Error:" in line or "Exception:" in line:
            return line.strip()
    return None


def _extract_error_from_run_log(data: dict[str, Any]) -> str | None:
    status = str(data.get("status") or "").lower()
    if status and status not in {"completed", "success"}:
        return f"run status: {data.get('status')}"
    candidates: list[str] = []
    for key in ("console_log", "session_log"):
        session = data.get("session") or {}
        artifacts = data.get("artifacts") or {}
        for path in (session.get(key), artifacts.get(key)):
            if path and isinstance(path, str) and path not in candidates:
                candidates.append(path)
    for path in candidates:
        if os.path.exists(path):
            err = _extract_error_from_text(_tail_text(path))
            if err:
                return err
    return None


def find_latest_run_log(within_seconds: float = 3600) -> str | None:
    from .config import get_run_logs_dir  # local import to avoid cycles

    logs_dir = get_run_logs_dir()
    if not os.path.isdir(logs_dir):
        return None
    now = datetime.datetime.utcnow().timestamp()
    candidates = []
    for fn in os.listdir(logs_dir):
        if not fn.endswith(".json"):
            continue
        full = os.path.join(logs_dir, fn)
        try:
            mtime = os.path.getmtime(full)
        except OSError:
            continue
        if now - mtime <= within_seconds:
            candidates.append((mtime, full))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def extract_score_from_latest_run() -> float | None:
    path = find_latest_run_log()
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # Heuristic fields to try
        for key in ("final_score", "best_score", "overall_score"):
            if key in data and isinstance(data[key], (int, float)):
                return float(data[key])
        # Nested possibilities
        overall = data.get("overall_stats") or data.get("overall") or {}
        for k in ("validation_success_rate", "parsing_success_rate"):
            if k in overall and isinstance(overall[k], (int, float)):
                return float(overall[k])
    except Exception:
        return None
    return None


def extract_scoring_summary_from_latest_run(
    min_mtime: float | None = None,
    wait_seconds: float = 10.0,
    poll_interval: float = 0.5,
) -> dict[str, Any] | None:
    deadline = time.time() + max(wait_seconds, 0)
    last_path: str | None = None
    while True:
        # Use a large window (24h) to find any recent log, min_mtime filtering handles recency
        path = find_latest_run_log(within_seconds=86400)
        if path:
            try:
                if min_mtime is not None and os.path.getmtime(path) <= min_mtime:
                    path = None
                else:
                    last_path = path
            except OSError:
                path = None
        if not path:
            if time.time() >= deadline:
                return None
            time.sleep(poll_interval)
            continue
        try:
            with open(path, encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            if time.time() >= deadline:
                return None
            time.sleep(poll_interval)
            continue
        error_summary = _extract_error_from_run_log(data)
        if data.get('status') != 'completed':
            if error_summary:
                return {
                    'run_id': data.get('run_id'),
                    'run_title': data.get('run_title'),
                    'submission_path': (
                        data.get('submission_path')
                        or data.get('config', {}).get('SUBMISSION_PATH')
                        or data.get('SUBMISSION_PATH')
                    ),
                    'error_summary': error_summary,
                    'run_log_path': path,
                }
            if time.time() >= deadline:
                return None
            time.sleep(poll_interval)
            continue
        scoring = data.get('scoring_results') or {}
        overall = scoring.get('overall_stats') or data.get('overall_stats')
        augmentation_stats = scoring.get("augmentation_stats")
        task_coverage = _extract_task_coverage_details(data)
        submission_path = (data.get('submission_path')
                           or data.get('config', {}).get('SUBMISSION_PATH')
                           or data.get('SUBMISSION_PATH'))
        if overall:
            return {
                'overall_stats': overall,
                'task_stats': data.get('task_stats') or {},
                'task_coverage': task_coverage,
                'augmentation_stats': augmentation_stats,
                'run_id': data.get('run_id'),
                'run_title': data.get('run_title'),
                'submission_path': submission_path,
                'error_summary': error_summary,
                'run_log_path': path,
            }
        if time.time() >= deadline:
            if error_summary:
                return {
                    'run_id': data.get('run_id'),
                    'run_title': data.get('run_title'),
                    'submission_path': submission_path,
                    'error_summary': error_summary,
                    'run_log_path': path,
                }
            return None
        time.sleep(poll_interval)


def calculate_arc_scores(submission_path: str, solution_path: str | None = None) -> dict[str, Any]:
    """Calculate ARC evaluation scores from submission file.

    Returns:
        Dict with keys: top1_score, top2_score, pixel_acc_top1, pixel_acc_top2, num_test_cases
    """
    if not os.path.exists(submission_path):
        return {"error": "Submission file not found"}

    # Default solution paths
    if solution_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        solution_path = os.path.join(base_dir, "data", "arc-agi-1_evaluation_solutions.json")

    if not os.path.exists(solution_path):
        return {"error": "Solution file not found"}

    try:
        # Load submission and solutions
        with open(submission_path) as f:
            submission = json.load(f)
        with open(solution_path) as f:
            solutions = json.load(f)

        # Create mapping from task_N format to hex IDs if needed
        task_id_mapping = {}
        if any(key.startswith("task_") for key in submission):
            # Load challenges file to get ordered hex IDs
            challenges_path = solution_path.replace("_solutions.json", "_challenges.json")
            if os.path.exists(challenges_path):
                with open(challenges_path) as f:
                    challenges = json.load(f)
                sorted_hex_ids = sorted(challenges)

                for i, hex_id in enumerate(sorted_hex_ids, 1):
                    task_key = f"task_{i}"
                    task_id_mapping[task_key] = hex_id

        # Initialize counters
        top1_correct = 0
        top2_correct = 0
        pixel_acc_top1_total = 0
        pixel_acc_top2_total = 0
        total_pixels = 0
        num_test_cases = 0

        for task_id, task_predictions in submission.items():
            # Map task_N format to hex ID if needed
            actual_task_id = task_id_mapping.get(task_id, task_id)

            if actual_task_id not in solutions:
                continue

            expected_outputs = solutions[actual_task_id]

            for test_idx, test_predictions in enumerate(task_predictions):
                if test_idx >= len(expected_outputs):
                    continue

                expected = expected_outputs[test_idx]
                num_test_cases += 1

                # Get top 2 attempts
                attempt1 = test_predictions.get("attempt_1", [])
                attempt2 = test_predictions.get("attempt_2", [])

                # Check exact matches
                top1_match = attempt1 == expected
                top2_match = (attempt1 == expected) or (attempt2 == expected)

                if top1_match:
                    top1_correct += 1
                if top2_match:
                    top2_correct += 1

                # Calculate pixel accuracy
                if attempt1 and expected:
                    pixels_correct_1 = calculate_pixel_accuracy(attempt1, expected)
                    pixel_acc_top1_total += pixels_correct_1

                if attempt2 and expected:
                    pixels_correct_2 = max(
                        calculate_pixel_accuracy(attempt1, expected), calculate_pixel_accuracy(attempt2, expected)
                    )
                    pixel_acc_top2_total += pixels_correct_2

                if expected:
                    total_pixels += count_pixels(expected)

        # Calculate final scores
        top1_score = top1_correct / num_test_cases if num_test_cases > 0 else 0
        top2_score = top2_correct / num_test_cases if num_test_cases > 0 else 0
        pixel_acc_top1 = pixel_acc_top1_total / total_pixels if total_pixels > 0 else 0
        pixel_acc_top2 = pixel_acc_top2_total / total_pixels if total_pixels > 0 else 0

        return {
            "top1_score": top1_score,
            "top2_score": top2_score,
            "pixel_acc_top1": pixel_acc_top1,
            "pixel_acc_top2": pixel_acc_top2,
            "num_test_cases": num_test_cases,
        }

    except Exception as e:
        return {"error": f"Failed to calculate scores: {e!s}"}


def calculate_pixel_accuracy(predicted, expected):
    """Calculate number of pixels that match between predicted and expected grids."""
    if not predicted or not expected:
        return 0

    correct_pixels = 0

    for i in range(min(len(predicted), len(expected))):
        pred_row = predicted[i] if i < len(predicted) else []
        exp_row = expected[i] if i < len(expected) else []

        for j in range(min(len(pred_row), len(exp_row))):
            if pred_row[j] == exp_row[j]:
                correct_pixels += 1

    return correct_pixels


def count_pixels(grid):
    """Count total pixels in a grid."""
    if not grid:
        return 0
    return sum(len(row) for row in grid)


__all__ = ["extract_score_from_latest_run", "write_reports"]
