#!/usr/bin/env python3
"""Freeze the hard81-100 LLaDA agreement-early-stop confirmation plan."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path("/home/jcole75/arc2026")
SOURCE_PLAN = ROOT / (
    "docs/experiments/"
    "architects_llada_arc15_hard81_100_confirm20_selected_plan_20260901.json"
)
RUNNER = ROOT / "scripts/run_architects_llada_ttt_curve.py"
OUTPUT = ROOT / (
    "docs/experiments/"
    "architects_llada_arc15_hard81_100_zero_agreement_earlystop_confirm20_"
    "plan_20260901.json"
)
REFERENCE_ARCHIVE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "architects_llada_arc15_hard81_100_confirm20_ttt16_r4_a8_b2_step16_"
    "gh200b_20260901"
)
EXPECTED_RUNNER_SHA = (
    "95b1993592181470bd769423d1f1df197da886f1067b4faa946e347e37c287cd"
)
EXPECTED_REFERENCE_MANIFEST_SHA = (
    "ce83e35ed92a842b9a2f45929387a8effbd763f6b006b9a36d2dc502a8aaadbd"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise SystemExit(f"refusing existing plan: {OUTPUT}")
    if sha256(RUNNER) != EXPECTED_RUNNER_SHA:
        raise SystemExit("validated early-stop runner drift")
    if sha256(REFERENCE_ARCHIVE / "SHA256SUMS") != EXPECTED_REFERENCE_MANIFEST_SHA:
        raise SystemExit("frozen hard81-100 reference manifest drift")

    plan = json.loads(SOURCE_PLAN.read_text(encoding="utf-8"))
    plan["run_id"] = (
        "architects_llada_arc15_hard81_100_confirm20_earlystop_r4_a8_b2_"
        "step16_gh200b_20260901"
    )
    plan["protocol"] = (
        "architects-llada-hard81-100-zero-agreement-earlystop-confirm20-v1"
    )
    plan["runtime"]["runner_sha256"] = EXPECTED_RUNNER_SHA
    plan["runtime"]["timeout_seconds"] = 3600
    plan["ttt"]["early_stop_on_zero_shot_agreement"] = True
    plan["selection_provenance"]["early_stop_reference"] = {
        "archive": str(REFERENCE_ARCHIVE),
        "archive_manifest_sha256": EXPECTED_REFERENCE_MANIFEST_SHA,
        "policy": (
            "reuse zero-shot predictions only when every valid candidate agrees "
            "for every query; otherwise run the complete frozen TTT16 schedule"
        ),
        "uses_query_labels": False,
    }
    plan["promotion"].update(
        {
            "requires_exact_step0_and_step16_predictions_match_reference": True,
            "requires_all_disagreements_execute_ttt16": True,
            "primary_metric": "same-host wall reduction with semantic preservation",
        }
    )
    OUTPUT.write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(OUTPUT)
    print(sha256(OUTPUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
