#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable
import csv
import json
import math
from pathlib import Path
import random
from typing import Any


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "on", "t")


def _stable_value_label(value: object) -> str:
    if isinstance(value, bool):
        return "T" if value else "F"
    if value is None:
        return "None"
    if isinstance(value, (int, float, str)):
        return str(value)
    try:
        return json.dumps(value, sort_keys=True)
    except Exception:
        return str(value)


def _mean_std(values: list[float]) -> tuple[float | None, float]:
    if not values:
        return None, 0.0
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return mean, math.sqrt(var)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _cohen_d(a: list[float], b: list[float]) -> float | None:
    if not a or not b:
        return None
    n1 = len(a)
    n2 = len(b)
    m1 = _mean(a)
    m2 = _mean(b)
    if n1 < 2 or n2 < 2:
        return None
    v1 = sum((x - m1) ** 2 for x in a) / (n1 - 1)
    v2 = sum((x - m2) ** 2 for x in b) / (n2 - 1)
    pooled = ((n1 - 1) * v1 + (n2 - 1) * v2) / max(1, (n1 + n2 - 2))
    if pooled <= 0:
        return None
    return (m1 - m2) / math.sqrt(pooled)


def _permutation_test_pvalue_mean_diff(
    a: list[float],
    b: list[float],
    *,
    n_perm: int = 20_000,
    seed: int = 0,
) -> float | None:
    if not a or not b:
        return None
    n1 = len(a)
    pooled = list(a) + list(b)
    observed = abs(_mean(a) - _mean(b))
    rng = random.Random(seed)

    hits = 0
    for _ in range(max(1, int(n_perm))):
        rng.shuffle(pooled)
        a_perm = pooled[:n1]
        b_perm = pooled[n1:]
        stat = abs(_mean(a_perm) - _mean(b_perm))
        if stat + 1e-12 >= observed:
            hits += 1
    # add-one smoothing
    return (hits + 1) / (n_perm + 1)


def _find_boolean_param_keys(combinations: Iterable[dict[str, Any]]) -> list[str]:
    candidates: set[str] = set()
    for combo in combinations:
        params = combo.get("parameters_used")
        if not isinstance(params, dict):
            continue
        for k, v in params.items():
            if isinstance(v, bool):
                candidates.add(str(k))
    return sorted(candidates)


def _resolve_grouping_keys(combinations: list[dict[str, Any]], requested: list[str] | None) -> list[str]:
    if requested:
        return [k.strip() for k in requested if k.strip()]

    preferred = [
        "training.latent_refinement.enabled",
        "inference.latent_refinement.enabled",
    ]
    all_keys = set(_find_boolean_param_keys(combinations))
    if all(k in all_keys for k in preferred):
        return preferred

    bool_keys = _find_boolean_param_keys(combinations)
    if bool_keys:
        return [bool_keys[0]]

    any_keys: set[str] = set()
    for combo in combinations:
        params = combo.get("parameters_used")
        if isinstance(params, dict):
            any_keys.update(str(k) for k in params)
    if any_keys:
        return [sorted(any_keys)[0]]
    return []


def _extract_scores(combo: dict[str, Any], metric_keys: list[str]) -> dict[str, float] | None:
    score = combo.get("score")
    if not isinstance(score, dict):
        return None
    out: dict[str, float] = {}
    for key in metric_keys:
        value = score.get(key)
        if value is None:
            continue
        try:
            out[key] = float(value)
        except Exception:
            continue
    return out


def _build_condition_label(
    keys: list[str],
    params: dict[str, Any],
) -> str:
    if not keys:
        return "all"
    if len(keys) == 1:
        k = keys[0]
        return f"{k}={_stable_value_label(params.get(k))}"
    return ",".join(_stable_value_label(params.get(k)) for k in keys)


def _build_condition_sort_key(keys: list[str], params: dict[str, Any]) -> tuple:
    if not keys:
        return ()

    def _rank(v: object) -> tuple[int, str]:
        if isinstance(v, bool):
            return (0, "T" if v else "F")
        return (1, _stable_value_label(v))
    return tuple(_rank(params.get(k)) for k in keys)


def _load_report_combinations(report_path: Path) -> list[dict[str, Any]]:
    obj = json.loads(report_path.read_text())
    combinations = obj.get("combinations", [])
    if not isinstance(combinations, list) or not combinations:
        raise ValueError(f"Report has no 'combinations' list: {report_path}")
    return combinations


def _load_training_overall_run_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    run_ids: set[str] = set()
    try:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rid = row.get("run_id")
                if rid:
                    run_ids.add(str(rid))
    except Exception:
        return set()
    return run_ids


def _find_training_steps_files(training_logs_dir: Path, run_id: str) -> list[Path]:
    if not training_logs_dir.exists():
        return []
    pattern = f"training_steps_{run_id}_*.jsonl"
    return sorted(training_logs_dir.glob(pattern))


def _is_training_complete(training_logs_dir: Path, run_id: str) -> tuple[bool, str | None]:
    files = _find_training_steps_files(training_logs_dir, run_id)
    if not files:
        return False, "missing_training_steps_jsonl"
    path = files[0]
    try:
        lines = path.read_text().splitlines()
        if not lines:
            return False, "empty_training_steps_jsonl"
        last = json.loads(lines[-1])
    except Exception:
        return False, "unreadable_training_steps_jsonl"

    # Heuristic: HF trainer writes a final metrics line containing train_runtime/train_loss.
    if isinstance(last, dict) and ("train_runtime" in last or "train_loss" in last):
        return True, None
    # Fallback: consider epoch close to 1.0 as complete if present.
    try:
        epoch = float(last.get("epoch")) if isinstance(last, dict) and last.get("epoch") is not None else None
    except Exception:
        epoch = None
    if epoch is not None and epoch >= 0.99:
        return True, None
    return False, "missing_final_train_metrics"


def plot_report(  # noqa: PLR0912, PLR0915
    report_paths: list[Path],
    *,
    grouping_keys: list[str],
    out_dir: Path,
    include_positions: bool,
    run_significance: bool,
    drop_top2_le: float | None,
    require_training_overall: bool,
    require_training_complete: bool,
) -> list[Path]:
    all_combinations: list[dict[str, Any]] = []
    for path in report_paths:
        all_combinations.extend(_load_report_combinations(path))

    score_metrics: list[tuple[str, str, tuple[float, float] | None]] = [
        ("top1_score", "Top-1 score", (0.0, 1.0)),
        ("top2_score", "Top-2 score", (0.0, 1.0)),
        ("top_max_score", "Top-max score", (0.0, 1.0)),
    ]
    position_metrics: list[tuple[str, str, tuple[float, float] | None]] = [
        ("avg_correct_position", "Avg correct position", None),
        ("median_correct_position", "Median correct position", None),
    ]
    metrics = list(score_metrics) + (position_metrics if include_positions else [])
    metric_keys = [m[0] for m in metrics]

    values_by_condition: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    ns_by_condition: dict[str, int] = defaultdict(int)
    condition_param_preview: dict[str, dict[str, Any]] = {}
    dropped: list[dict[str, Any]] = []

    training_logs_dir = (out_dir / "training_logs") if (out_dir / "training_logs").exists() else Path("training_logs")
    scoped_run_ids: set[str] = set()
    for combo in all_combinations:
        rid = combo.get("run_id")
        if rid:
            scoped_run_ids.add(str(rid))

    require_training_overall_effective = require_training_overall
    overall_run_ids: set[str] = set()
    if require_training_overall_effective:
        overall_run_ids = _load_training_overall_run_ids(training_logs_dir / "training_overall.csv")
        if scoped_run_ids and overall_run_ids and not any(rid in overall_run_ids for rid in scoped_run_ids):
            require_training_overall_effective = False

    require_training_complete_effective = require_training_complete
    if require_training_complete_effective and scoped_run_ids:
        has_any_scoped_steps = any(_find_training_steps_files(training_logs_dir, rid) for rid in scoped_run_ids)
        if not has_any_scoped_steps:
            require_training_complete_effective = False

    for combo in all_combinations:
        if combo.get("status") != "success":
            continue
        params = combo.get("parameters_used") or {}
        if not isinstance(params, dict):
            params = {}

        run_id = str(combo.get("run_id") or "")
        if require_training_overall_effective and run_id and run_id not in overall_run_ids:
            score_blob = combo.get("score")
            top2_raw = (score_blob or {}).get("top2_score") if isinstance(score_blob, dict) else ""
            dropped.append(
                {
                    "run_id": run_id,
                    "combination_id": combo.get("combination_id"),
                    "status": combo.get("status"),
                    "top2_score": top2_raw,
                    "parameters_used": json.dumps(params, sort_keys=True),
                    "report_sources": ",".join(str(p.name) for p in report_paths),
                    "drop_reason": "missing_training_overall_row",
                }
            )
            continue

        if require_training_complete_effective and run_id:
            ok, reason = _is_training_complete(training_logs_dir, run_id)
            if not ok:
                score_blob = combo.get("score")
                top2_raw = (score_blob or {}).get("top2_score") if isinstance(score_blob, dict) else ""
                dropped.append(
                    {
                        "run_id": run_id,
                        "combination_id": combo.get("combination_id"),
                        "status": combo.get("status"),
                        "top2_score": top2_raw,
                        "parameters_used": json.dumps(params, sort_keys=True),
                        "report_sources": ",".join(str(p.name) for p in report_paths),
                        "drop_reason": reason or "incomplete_training",
                    }
                )
                continue

        score_blob = combo.get("score")
        if isinstance(score_blob, dict) and drop_top2_le is not None:
            try:
                top2 = score_blob.get("top2_score")
                if top2 is not None and float(top2) <= float(drop_top2_le):
                    dropped.append(
                        {
                            "run_id": combo.get("run_id"),
                            "combination_id": combo.get("combination_id"),
                            "status": combo.get("status"),
                            "top2_score": float(top2),
                            "parameters_used": json.dumps(params, sort_keys=True),
                            "report_sources": ",".join(str(p.name) for p in report_paths),
                            "drop_reason": f"top2_score_le_{drop_top2_le:g}",
                        }
                    )
                    continue
            except Exception:
                pass

        scores = _extract_scores(combo, metric_keys)
        if not scores:
            continue
        condition = _build_condition_label(grouping_keys, params)
        for key, value in scores.items():
            values_by_condition[condition][key].append(value)
        ns_by_condition[condition] += 1
        if condition not in condition_param_preview:
            condition_param_preview[condition] = dict(params)

    if not values_by_condition:
        raise ValueError("No successful combinations with score metrics found.")

    conditions_sorted = sorted(
        values_by_condition.keys(),
        key=lambda cond: _build_condition_sort_key(grouping_keys, condition_param_preview.get(cond, {})),
    )

    stem = report_paths[0].stem if report_paths else "implicit_grid_search_report"
    if len(report_paths) > 1:
        stem = f"{stem}__combined_{len(report_paths)}"
    if drop_top2_le is not None:
        stem = f"{stem}__drop_top2_le_{drop_top2_le:g}"
    if require_training_overall:
        stem = f"{stem}__require_training_overall"
    if require_training_complete:
        stem = f"{stem}__require_training_complete"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = out_dir / f"{stem}_condition_means.csv"
    with summary_csv.open("w", newline="") as f:
        fieldnames = (
            ["condition", "n_combinations"]
            + [k for k, _, _ in metrics]
            + [f"{k}_std" for k, _, _ in metrics]
        )
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cond in conditions_sorted:
            row: dict[str, Any] = {
                "condition": cond,
                "n_combinations": ns_by_condition.get(cond, 0),
            }
            for key, _, _ in metrics:
                mean, std = _mean_std(values_by_condition[cond].get(key, []))
                row[key] = "" if mean is None else mean
                row[f"{key}_std"] = "" if mean is None else std
            writer.writerow(row)

    if dropped:
        dropped_csv = out_dir / f"{stem}_dropped_rows.csv"
        with dropped_csv.open("w", newline="") as f:
            fieldnames = [
                "run_id",
                "combination_id",
                "status",
                "top2_score",
                "parameters_used",
                "report_sources",
                "drop_reason",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in sorted(dropped, key=lambda r: (r.get("top2_score", 0.0), str(r.get("run_id") or ""))):
                writer.writerow(row)
        written = [summary_csv, dropped_csv]
    else:
        written = [summary_csv]

    if run_significance and len(conditions_sorted) >= 2:
        # Pairwise permutation tests (mean diff), plus effect sizes.
        sig_csv = out_dir / f"{stem}_significance.csv"
        num_tests = len(metrics) * (len(conditions_sorted) * (len(conditions_sorted) - 1) // 2)
        with sig_csv.open("w", newline="") as f:
            fieldnames = [
                "metric",
                "condition_a",
                "condition_b",
                "n_a",
                "n_b",
                "mean_a",
                "mean_b",
                "mean_diff_a_minus_b",
                "p_permutation_two_sided",
                "p_bonferroni",
                "cohen_d",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for metric_key, _, _ in metrics:
                for i in range(len(conditions_sorted)):
                    for j in range(i + 1, len(conditions_sorted)):
                        ca = conditions_sorted[i]
                        cb = conditions_sorted[j]
                        a = values_by_condition[ca].get(metric_key, [])
                        b = values_by_condition[cb].get(metric_key, [])
                        if not a or not b:
                            continue
                        p_val = _permutation_test_pvalue_mean_diff(a, b, n_perm=20_000, seed=0)
                        p_bonf = None if p_val is None else min(1.0, float(p_val) * max(1, num_tests))
                        writer.writerow(
                            {
                                "metric": metric_key,
                                "condition_a": ca,
                                "condition_b": cb,
                                "n_a": len(a),
                                "n_b": len(b),
                                "mean_a": _mean(a),
                                "mean_b": _mean(b),
                                "mean_diff_a_minus_b": _mean(a) - _mean(b),
                                "p_permutation_two_sided": p_val,
                                "p_bonferroni": p_bonf,
                                "cohen_d": _cohen_d(a, b),
                            }
                        )
        if sig_csv not in written:
            written.append(sig_csv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for key, title, ylim in metrics:
        means: list[float] = []
        stds: list[float] = []
        ns: list[int] = []
        for cond in conditions_sorted:
            vals = values_by_condition[cond].get(key, [])
            mean, std = _mean_std(vals)
            means.append(float("nan") if mean is None else float(mean))
            stds.append(float(std))
            ns.append(len(vals))

        fig, ax = plt.subplots(figsize=(max(6.5, 1.2 * len(conditions_sorted)), 4.0), dpi=200)
        xs = list(range(len(conditions_sorted)))
        bars = ax.bar(xs, means, yerr=stds if any(s > 0 for s in stds) else None, capsize=3, color="#4C78A8")

        ax.set_xticks(xs)
        pretty_labels = [f"{cond}\\n(n={n})" for cond, n in zip(conditions_sorted, ns, strict=False)]
        ax.set_xticklabels(pretty_labels, rotation=0, fontsize=9)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

        if ylim is not None:
            ax.set_ylim(*ylim)
            y_top = ylim[1]
        else:
            finite = [m for m in means if not (math.isnan(m) or math.isinf(m))]
            y_top = max(finite) if finite else 1.0
            ax.set_ylim(0, y_top + max(0.5, 0.12 * y_top))

        ylabel = "score" if key in {"top1_score", "top2_score", "top_max_score"} else "position (lower is better)"
        ax.set_ylabel(ylabel)

        for bar, value in zip(bars, means, strict=False):
            if math.isnan(value) or math.isinf(value):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.01 * y_top,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
            )

        fig.tight_layout()
        out_path = out_dir / f"{stem}_cond_{key}.png"
        fig.savefig(out_path)
        plt.close(fig)
        written.append(out_path)

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot condition-averaged metrics from an implicit grid search report.")
    parser.add_argument("reports", type=Path, nargs="+", help="Path(s) to implicit_grid_search_report_*.json")
    parser.add_argument(
        "--group-keys",
        type=str,
        default="",
        help="Comma-separated parameter keys to group by (1 or 2 keys recommended).",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: report's directory).")
    parser.add_argument(
        "--no-positions",
        action="store_true",
        help="Only plot top1/top2/top_max (skip position charts).",
    )
    parser.add_argument(
        "--no-significance",
        action="store_true",
        help="Skip statistical significance tests between conditions.",
    )
    parser.add_argument(
        "--drop-top2-le",
        type=float,
        default=None,
        help="Drop combinations with top2_score <= this value (useful to remove suspected bad/OOM runs).",
    )
    parser.add_argument(
        "--require-training-overall",
        action="store_true",
        help="Drop runs missing a row in training_logs/training_overall.csv (proxy for incomplete/failed training).",
    )
    parser.add_argument(
        "--require-training-complete",
        action="store_true",
        help="Drop runs whose training_steps_*.jsonl lacks the final train_runtime/train_loss record.",
    )
    args = parser.parse_args()

    combinations: list[dict[str, Any]] = []
    for report in args.reports:
        combinations.extend(_load_report_combinations(report))

    requested = [k.strip() for k in args.group_keys.split(",")] if args.group_keys else None
    grouping_keys = _resolve_grouping_keys(combinations, requested)
    out_dir = args.out_dir or args.reports[0].parent

    written = plot_report(
        list(args.reports),
        grouping_keys=grouping_keys,
        out_dir=out_dir,
        include_positions=not args.no_positions,
        run_significance=not args.no_significance,
        drop_top2_le=args.drop_top2_le,
        require_training_overall=bool(args.require_training_overall),
        require_training_complete=bool(args.require_training_complete),
    )
    print("Wrote:")
    for p in written:
        print(f"  {p}")
    if grouping_keys:
        print("Grouping keys:", ", ".join(grouping_keys))
    else:
        print("Grouping keys: none (aggregated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
