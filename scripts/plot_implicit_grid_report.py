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


def plot_report(  # noqa: PLR0912, PLR0915
    report_paths: list[Path],
    *,
    grouping_keys: list[str],
    out_dir: Path,
    include_positions: bool,
    run_significance: bool,
    drop_top2_le: float | None,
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
    for combo in all_combinations:
        if combo.get("status") != "success":
            continue
        params = combo.get("parameters_used") or {}
        if not isinstance(params, dict):
            params = {}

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
            fieldnames = ["run_id", "combination_id", "status", "top2_score", "parameters_used", "report_sources"]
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
