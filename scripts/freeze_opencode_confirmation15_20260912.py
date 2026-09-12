#!/usr/bin/env python3
"""Freeze a label-free public-eval confirmation panel disjoint from current tuning.

Read task keys and test-list lengths from challenges, never query solutions or
scores. The historical exposure audit supplies only task-ID exclusion sets.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/arc-agi-2_evaluation_challenges.json"
AUDIT = ROOT / "docs/experiments/opencode_rlm_provenance_panel_audit_20260908.json"
HOLDOUT = ROOT / "docs/experiments/arc2_holdout30_label_free_panels_v1.json"
RANDOM15 = ROOT / "eval_out/opencode_rlm_matched_public_pairs_20260908/random15/challenges.json"
PUBLIC30 = ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c12_seed1846_20260912/challenges.json"
SMALLEST15 = ROOT / "eval_out/opencode_original_fullconcurrency_eval15_20260906/challenges.json"
OLD_CONFIRM15 = ROOT / "eval_out/opencode_rlm_matched_public_pairs_20260908/confirmation15/challenges.json"
OUT = ROOT / "eval_out/opencode_confirmation15_public30_disjoint_20260912"
DOCS_MANIFEST = ROOT / "docs/experiments/opencode_confirmation15_public30_disjoint_20260912.json"
SEED = 20260912
SOURCE_SHA256 = "e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids_sha(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def main() -> None:
    assert sha(SOURCE) == SOURCE_SHA256, "Public evaluation source changed"
    source = json.loads(SOURCE.read_text())
    audit = json.loads(AUDIT.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    exclusions = {
        "known_training_or_collection": set().union(
            *(set(v["task_ids"]) for v in audit["known_exposure_sets"].values())
        ),
        "prior_holdout30": set(holdout["dev_task_ids"] + holdout["confirm_task_ids"]),
        "current_random15": set(json.loads(RANDOM15.read_text())),
        "current_public30_tuning": set(json.loads(PUBLIC30.read_text())),
        "prior_smallest15": set(json.loads(SMALLEST15.read_text())),
        "prior_deferred_confirmation15": set(json.loads(OLD_CONFIRM15.read_text())),
    }
    eligible = sorted(set(source) - set().union(*exclusions.values()))
    if len(eligible) < 15:
        raise RuntimeError(f"Only {len(eligible)} eligible tasks")
    selected = sorted(random.Random(SEED).sample(eligible, 15))
    assert all(not (set(selected) & excluded) for excluded in exclusions.values())
    challenges = {task_id: source[task_id] for task_id in selected}
    prior_manifest = DOCS_MANIFEST if DOCS_MANIFEST.exists() else OUT / "PANEL_MANIFEST.json"
    frozen_at = (json.loads(prior_manifest.read_text())["created_utc"]
                 if prior_manifest.exists() else datetime.now(timezone.utc).isoformat())
    manifest = {
        "schema": "opencode-public-eval-confirmation-panel-v1",
        "created_utc": frozen_at,
        "source": {"path": str(SOURCE.relative_to(ROOT)), "sha256": sha(SOURCE), "task_count": len(source)},
        "selection": {
            "algorithm": "sorted(random.Random(seed).sample(sorted(eligible), 15))",
            "seed": SEED,
            "eligible_count": len(eligible),
            "eligible_ids_sha256": ids_sha(eligible),
            "score_or_answer_filter": False,
            "query_labels_read": False,
            "known_prior_generated_and_scored_count": 15,
            "historically_untouched_claim": False,
        },
        "exclusions": {
            name: {"count": len(ids), "task_ids_sha256": ids_sha(sorted(ids)), "source_sha256": sha(path)}
            for name, ids, path in (
                ("known_training_or_collection", exclusions["known_training_or_collection"], AUDIT),
                ("prior_holdout30", exclusions["prior_holdout30"], HOLDOUT),
                ("current_random15", exclusions["current_random15"], RANDOM15),
                ("current_public30_tuning", exclusions["current_public30_tuning"], PUBLIC30),
                ("prior_smallest15", exclusions["prior_smallest15"], SMALLEST15),
                ("prior_deferred_confirmation15", exclusions["prior_deferred_confirmation15"], OLD_CONFIRM15),
            )
        },
        "task_count": len(selected),
        "query_count_metadata_only": sum(len(task["test"]) for task in challenges.values()),
        "task_ids": selected,
        "task_ids_sha256": ids_sha(selected),
        "challenge_sha256": hashlib.sha256(
            json.dumps(challenges, indent=2).encode()
        ).hexdigest(),
        "status": "frozen_for_future_confirmation; no solver dispatched",
        "limitations": [
            "All 120 public evaluation IDs have prior direct generation and scoring evidence.",
            "Model pretraining exposure is unknown; no adapter is configured in the current RLM bundle.",
            "This selection is heavily constrained by exclusion sets and is not a representative random draw from all 120 tasks.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        OUT / "challenges.json": json.dumps(challenges, indent=2).encode(),
        OUT / "PANEL_MANIFEST.json": (json.dumps(manifest, indent=2) + "\n").encode(),
        DOCS_MANIFEST: (json.dumps(manifest, indent=2) + "\n").encode(),
    }
    for path, content in files.items():
        if path.exists() and path.read_bytes() != content:
            raise RuntimeError(f"Refusing to replace frozen artifact: {path}")
    for path, content in files.items():
        path.write_bytes(content)
    print(json.dumps({"selected": selected, "eligible_count": len(eligible),
                      "queries": manifest["query_count_metadata_only"],
                      "manifest_sha256": sha(OUT / "PANEL_MANIFEST.json")}, indent=2))


if __name__ == "__main__":
    main()
