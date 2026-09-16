#!/usr/bin/env python3
"""Measure label-free prompt volume and output opportunity for the all-multi panel."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from analyze_opencode_multi_test_first_opportunity_20260915 import wave_summary


ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_preparation_20260915.json"
OUTPUT = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_opportunity_20260915.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    prep = json.loads(PREP.read_text())
    source_bundle = Path(prep["source_bundle"])
    treatment_bundle = Path(prep["treatment_bundle"])
    source_tasks = json.loads((source_bundle / "challenges.json").read_text())
    treatment_tasks = json.loads((treatment_bundle / "challenges.json").read_text())
    source_order = json.loads((source_bundle / "task_order_manifest.json").read_text())["task_ids"]
    treatment_order = json.loads(
        (treatment_bundle / "task_order_manifest.json").read_text()
    )["task_ids"]
    concurrency = int(prep["concurrency"])
    source_initial = wave_summary(source_order[:concurrency], source_tasks)
    treatment_initial = wave_summary(treatment_order[:concurrency], treatment_tasks)
    source_full = wave_summary(source_order, source_tasks)
    treatment_full = wave_summary(treatment_order, treatment_tasks)
    return {
        "schema": "opencode-multi-only-opportunity-v1",
        "status": "label_free_frozen_panel_analysis_not_score_evidence",
        "generated_unix": time.time(),
        "source_run_id": prep["source_run_id"],
        "treatment_run_id": prep["treatment_run_id"],
        "concurrency": concurrency,
        "source_initial_wave": source_initial,
        "treatment_initial_wave": treatment_initial,
        "source_full_panel": source_full,
        "treatment_full_panel": treatment_full,
        "initial_output_opportunity_ratio": (
            treatment_initial["test_output_opportunities"]
            / source_initial["test_output_opportunities"]
        ),
        "initial_serialized_challenge_char_ratio": (
            treatment_initial["serialized_challenge_chars"]
            / source_initial["serialized_challenge_chars"]
        ),
        "initial_visible_grid_cell_ratio": (
            treatment_initial["visible_grid_cells"] / source_initial["visible_grid_cells"]
        ),
        "full_output_opportunity_ratio": (
            treatment_full["test_output_opportunities"]
            / source_full["test_output_opportunities"]
        ),
        "full_serialized_challenge_char_ratio": (
            treatment_full["serialized_challenge_chars"]
            / source_full["serialized_challenge_chars"]
        ),
        "labels_scores_and_outcomes_read": False,
        "interpretation": (
            "Visible output opportunity and serialized task volume only. More query outputs do "
            "not imply proportional solve yield, and the panels differ on 18 tasks."
        ),
        "source_sha256": {
            "preparation": sha(PREP),
            "source_challenges": sha(source_bundle / "challenges.json"),
            "source_order": sha(source_bundle / "task_order_manifest.json"),
            "treatment_challenges": sha(treatment_bundle / "challenges.json"),
            "treatment_order": sha(treatment_bundle / "task_order_manifest.json"),
        },
    }


def main() -> None:
    payload = build()
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
