"""CPU-only retrospective confidence audit; never changes submission admission.

Construct features and percentile selections before opening any solution file.
Runs remain separate because repeated arms and hard11 overlap are not independent.
"""
from __future__ import annotations

import argparse
import bz2
from collections import defaultdict
import json
import math
from pathlib import Path
import pickle
import statistics


def grid_key(grid):
    if hasattr(grid, "tolist"):
        grid = grid.tolist()
    if not isinstance(grid, list) or not grid or len(grid) > 30:
        return None
    if any(not isinstance(r, list) or not r or len(r) != len(grid[0]) for r in grid):
        return None
    if len(grid[0]) > 30 or any(type(c) is not int or not 0 <= c <= 9 for r in grid for c in r):
        return None
    return tuple(map(tuple, grid))


def features(run):
    summary = json.loads((run / "summary.json").read_text())
    assert summary["run_valid"] is True
    assert summary["executed_settings"]["selection_algorithm"] == "score_kgmon"
    grouped = defaultdict(lambda: defaultdict(list))
    for path in sorted((run / "inference_outputs").iterdir()):
        if not path.is_file() or path.name.startswith(".") or ".tmp" in path.name:
            continue
        with bz2.open(path, "rb") as stream:
            samples = pickle.load(stream)  # Locally produced, trusted run artifacts.
        for sample in samples:
            key = grid_key(sample.get("solution"))
            if key is not None:
                values = sample.get("score_aug")
                values = list(values) if values is not None and len(values) else [sample["beam_score"]]
                assert values and all(math.isfinite(float(v)) for v in values)
                grouped[path.name.split(".")[0]][key].append({
                    "view": path.name, "loss": statistics.mean(values),
                    "beam_loss": float(sample["beam_score"]),
                })
    submission = json.loads((run / "submission.json").read_text())
    rows = []
    for task_id in summary["task_ids"]:
        for index, guesses in enumerate(submission[task_id]):
            key = f"{task_id}_{index}"
            candidates = grouped.get(key, {})
            top = grid_key(guesses.get("attempt_1"))
            second = grid_key(guesses.get("attempt_2"))
            row = {"task_id": task_id, "test_index": index, "valid_decodes": sum(map(len, candidates.values())),
                   "distinct_candidates": len(candidates), "has_prediction": top in candidates,
                   "has_two_real_attempts": top in candidates and second in candidates,
                   "attempt_1": guesses.get("attempt_1"), "attempt_2": guesses.get("attempt_2")}
            if top in candidates:
                scores = {g: len(v) - statistics.mean(s["loss"] for s in v) for g, v in candidates.items()}
                # Prove that the measured top answer is the actual notebook's selection.
                assert abs(scores[top] - max(scores.values())) < 1e-7, (run, key)
                own = candidates[top]
                mean_loss = statistics.mean(s["loss"] for s in own)
                cells = len(top) * len(top[0])
                others = [s for g, s in scores.items() if g != top]
                row.update(top1_votes=len(own), vote_share=len(own) / row["valid_decodes"],
                    kgmon_score=scores[top], kgmon_margin=scores[top] - max(others) if others else None,
                    negative_mean_loss=-mean_loss, negative_loss_per_cell=-mean_loss / cells,
                    output_cells=cells, view_support=len({s["view"] for s in own}),
                    observed_views=len({s["view"] for v in candidates.values() for s in v}),
                    mean_beam_loss=statistics.mean(s["beam_loss"] for s in own))
            rows.append(row)
    return {"run": str(run), "settings": summary["executed_settings"], "rows": rows}


METRICS = ("top1_votes", "vote_share", "kgmon_score", "kgmon_margin", "negative_mean_loss", "negative_loss_per_cell")


def choose(report, fraction):
    pools = {}
    for pool, condition in (("any_prediction", "has_prediction"), ("two_real_attempts", "has_two_real_attempts")):
        pools[pool] = {}
        for metric in METRICS:
            rows = [r for r in report["rows"] if r[condition] and r.get(metric) is not None]
            ranked = sorted(rows, key=lambda r: (r[metric], r["task_id"], r["test_index"]))
            k = math.ceil(fraction * len(ranked))
            values = [r[metric] for r in ranked]
            mu, sigma = (statistics.mean(values), statistics.pstdev(values)) if values else (0, 0)
            selected = [{"task_id": r["task_id"], "test_index": r["test_index"],
                         "value": r[metric], "z_score": (r[metric] - mu) / sigma if sigma else None}
                        for r in ranked[:k]]
            pools[pool][metric] = {"eligible": len(ranked), "selected": selected,
                "boundary_tie": bool(0 < k < len(ranked) and ranked[k - 1][metric] == ranked[k][metric])}
    report["selection"] = pools
    report["labels_used_for_selection"] = False


def score(report):
    run = Path(report["run"])
    solutions = json.loads((run.parent / "solutions.json").read_text())
    by_query = {}
    for row in report["rows"]:
        truth = solutions[row["task_id"]][row["test_index"]]
        row["top1_correct"] = row["attempt_1"] == truth
        row["top2_correct"] = row["top1_correct"] or row["attempt_2"] == truth
        by_query[row["task_id"], row["test_index"]] = row
    for pools in report["selection"].values():
        for selection in pools.values():
            chosen = [by_query[s["task_id"], s["test_index"]] for s in selection["selected"]]
            selection.update(selected_count=len(chosen), top1_errors=sum(not r["top1_correct"] for r in chosen),
                             top2_errors=sum(not r["top2_correct"] for r in chosen))
    present = [r for r in report["rows"] if r["has_prediction"]]
    report["summary"] = {"queries": len(report["rows"]), "with_predictions": len(present),
        "missing": len(report["rows"]) - len(present),
        "top1_correct": sum(r["top1_correct"] for r in report["rows"]),
        "top2_correct": sum(r["top2_correct"] for r in report["rows"]),
        "errors_among_predictions_top1": sum(not r["top1_correct"] for r in present),
        "errors_among_predictions_top2": sum(not r["top2_correct"] for r in present)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [features(run) for run in args.run]
    for report in reports:
        choose(report, 0.1)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "label_free_features_and_selections.json").write_text(json.dumps(reports, indent=2) + "\n")
    for report in reports:
        score(report)
    (args.output / "scored_confidence_audit.json").write_text(json.dumps(reports, indent=2) + "\n")
    for report in reports:
        print(Path(report["run"]).parent.name, Path(report["run"]).name, report["summary"])
        for metric, stats in report["selection"]["two_real_attempts"].items():
            print(metric, {k: stats[k] for k in ("eligible", "selected_count", "top1_errors", "top2_errors", "boundary_tie")})


if __name__ == "__main__":
    main()
