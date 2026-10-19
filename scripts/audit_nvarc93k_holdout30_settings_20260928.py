"""Host-side audit of frozen 93k holdout30 predictions and prior control."""

from __future__ import annotations

import bz2
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "work/ensemble_selection_20260928/mirror_r3/nvarc93k_holdout30_r3"
PLAN = ROOT / "work/ensemble_selection_20260928/bundle_r3/PLAN.json"
NOTEBOOK = ROOT / "work/ensemble_selection_20260928/bundle_r3/notebooks/nvarc_component.ipynb"
SOLUTIONS = ROOT / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
HISTORICAL = Path("/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_full30_combined_local3090_20260901")
OUTPUT = ROOT / "work/ensemble_selection_20260928/holdout30_93k_settings_audit_r3.json"


def solved_keys(submission: dict, solutions: dict, rank: int) -> list[str]:
    return sorted(
        f"{task}_{index}"
        for task, pairs in submission.items()
        for index, pair in enumerate(pairs)
        if any(pair[f"attempt_{attempt}"] == solutions[task][index] for attempt in range(1, rank + 1))
    )


def main() -> None:
    plan = json.loads(PLAN.read_text())
    summary = json.loads((RUN / "summary.json").read_text())
    notebook = json.loads(NOTEBOOK.read_text())
    solver_source = "".join(notebook["cells"][4]["source"])
    assert "learning_rate=5e-5" in solver_source
    assert "learning_rate=5e-5" in "".join(json.loads((ROOT / "notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb").read_text())["cells"][5]["source"])
    assert plan["primary_recipe"]["lr"] == 5e-5
    assert summary["learning_rate"] == "2e-5"  # Runner's unused environment default.
    assert (summary["executed_settings"]["train_aug_count"], summary["executed_settings"]["inference_aug_count"], summary["executed_settings"]["rescore_aug_count"]) == (32, 16, 8)

    solutions = json.loads(SOLUTIONS.read_text())
    current = json.loads((RUN / "submission.json").read_text())
    old = json.loads((HISTORICAL / "submission.json").read_text())
    old_audit = json.loads((HISTORICAL / "SOURCE_AUDIT.json").read_text())
    assert old_audit["source_hashes"]["challenges"] == plan["panels"]["holdout30"]["sha256"]
    assert old_audit["source_hashes"]["solutions"] == __import__("hashlib").sha256(SOLUTIONS.read_bytes()).hexdigest()
    assert old_audit["executed_settings"]["train_aug_count"] == 32
    assert old_audit["executed_settings"]["inference_aug_count"] == 16
    assert old_audit["executed_settings"]["rescore_aug_count"] == 8

    by_key = defaultdict(list)
    for path in sorted((RUN / "inference_outputs").iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            samples = pickle.loads(bz2.decompress(path.read_bytes()))
        except (OSError, EOFError, pickle.UnpicklingError):
            continue
        for sample in samples:
            if isinstance(sample, dict) and "solution" in sample:
                by_key[path.name.split(".")[0]].append(sample)

    raw_hits = []
    alternative_top2 = {"score_kgmon": [], "score_full_probmul_3": [], "vote_count": []}
    for key, samples in by_key.items():
        task, index = key.rsplit("_", 1)
        truth = np.asarray(solutions[task][int(index)])
        if any(np.array_equal(np.asarray(sample["solution"]), truth) for sample in samples):
            raw_hits.append(key)
        groups = defaultdict(list)
        for sample in samples:
            groups[tuple(map(tuple, np.asarray(sample["solution"]).tolist()))].append(sample)
        for method in alternative_top2:
            scores = []
            for grid, occurrences in groups.items():
                if method == "vote_count":
                    score = len(occurrences)
                elif method == "score_kgmon":
                    score = len(occurrences) - float(np.mean([
                        np.mean(sample.get("score_aug") or [sample.get("beam_score", 999)])
                        for sample in occurrences
                    ]))
                else:
                    inference = sum(3 - sample.get("beam_score", 3) for sample in occurrences)
                    rescore = np.mean([
                        sum(3 - value for value in (sample.get("score_aug") or [sample.get("beam_score", 999)]))
                        for sample in occurrences
                    ])
                    score = float(inference + rescore)
                scores.append((score, grid))
            scores.sort(key=lambda item: item[0], reverse=True)
            if any(np.array_equal(np.asarray(grid), truth) for _, grid in scores[:2]):
                alternative_top2[method].append(key)

    current_top1 = solved_keys(current, solutions, 1)
    current_top2 = solved_keys(current, solutions, 2)
    old_top1 = solved_keys(old, solutions, 1)
    old_top2 = solved_keys(old, solutions, 2)
    same_pairs = sum(
        current[task][index] == old[task][index]
        for task, pairs in current.items()
        for index in range(len(pairs))
    )
    assert len(current_top1) == len(current_top2) == len(old_top2) == 6
    assert current_top2 == old_top2
    assert sorted(alternative_top2["score_kgmon"]) == current_top2
    report = {
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "panel": "reused public holdout30; host-side labels only after prediction freeze",
        "effective_learning_rate_from_solver_make_train_args": 5e-5,
        "plan_learning_rate": plan["primary_recipe"]["lr"],
        "summary_learning_rate_field": summary["learning_rate"],
        "summary_learning_rate_field_status": "misleading unused environment default; not effective modern-notebook optimizer setting",
        "training_inference_rescore_views": [32, 16, 8],
        "current_top1": current_top1,
        "current_top2": current_top2,
        "historical_top1": old_top1,
        "historical_top2": old_top2,
        "identical_prediction_pairs_of_50": same_pairs,
        "raw_candidate_oracle_hits": sorted(raw_hits),
        "raw_candidate_oracle_count": len(raw_hits),
        "raw_candidates_not_selected_top2": sorted(set(raw_hits) - set(current_top2)),
        "preexisting_label_blind_alternative_top2": {
            method: sorted(keys) for method, keys in alternative_top2.items()
        },
        "oracle_qualification": "descriptive diversity ceiling; cannot use labels to choose deployment ranking",
        "conclusion": "6/50 reproduces the historical exact-runtime holdout30 score; the effective LR matches plan. Ranking discards six correct raw candidate keys. No isolated new settings failure established.",
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
