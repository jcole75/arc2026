#!/usr/bin/env python3
"""Build the promoted NVARC -> routed LLaDA -> OpenCode L4x4 notebook."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import create_nvarc_llada_missing_only_notebook as llada  # noqa: E402
from scripts import create_nvarc_opencode_ensemble_notebook as opencode  # noqa: E402


OUTPUT_NOTEBOOK = ROOT / "notebooks/arc2026-nvarc-llada-opencode-l4x4-kaggle.ipynb"
LLADA_CHECKPOINT = 16
LLADA_RESERVE_SECONDS = 75 * 60
POST_LLADA_OPENCODE_RESERVE_SECONDS = 4 * 3600 + 30 * 60
MERGE_POLICY = "occurrence-second-llada2"


INTRO = """# ARC Prize 2026 — NVARC + routed LLaDA + OpenCode

Offline, label-safe L4x4 submission. NVARC runs first with its proven visible-size
LPT schedule and continuously refreshed submission. The promoted LLaDA lane then
preserves every NVARC attempt 1 and replaces only attempt-2 candidates whose
label-free NVARC occurrence count is at most two, using the independently frozen
LLaDA candidate 2. Four independent LLaDA workers use visible-cell balanced SJF
for at most 75 minutes. The measured actual-L4 gate reproduced the additive
positive control in 312.35 seconds/task with 18.10 GB peak reserved.

After LLaDA exits, four independent Qwen3.8 OpenCode servers use the remaining
4h30m. OpenCode preserves every valid NVARC/LLaDA candidate and fills only explicit
hard holes. Every phase publishes submission.json atomically after completed tasks;
no query label is available to generation, routing, adaptation, or scheduling.
When all valid zero-shot LLaDA candidates agree for every query, the phase
reuses them and skips per-task TTT; any disagreement runs the full frozen TTT16
schedule. The matched same-3090 control saved 59.5% on the agreement task with
identical predictions.
"""


def _writefile_cell(name: str, source: str) -> dict:
    return opencode._code(f"%%writefile {name}\n{source}")


def _patch_combined_settings(source: str) -> str:
    anchor = "ENSEMBLE_OPENCODE_RESERVE_SECONDS = 5 * 3600 + 45 * 60\n"
    addition = anchor + (
        f"ENSEMBLE_LLADA_PHASE_SECONDS = {LLADA_RESERVE_SECONDS}\n"
        "ENSEMBLE_POST_LLADA_OPENCODE_RESERVE_SECONDS = "
        f"{POST_LLADA_OPENCODE_RESERVE_SECONDS}\n"
    )
    if source.count(anchor) != 1:
        raise RuntimeError("combined notebook reserve anchor drift")
    return source.replace(anchor, addition, 1)


def _combined_llada_phase() -> str:
    plan = llada.production_plan(LLADA_CHECKPOINT, 2, MERGE_POLICY)
    plan["runtime"]["phase_wall_seconds"] = LLADA_RESERVE_SECONDS
    plan["runtime"]["post_phase_opencode_reserve_seconds"] = (
        POST_LLADA_OPENCODE_RESERVE_SECONDS
    )
    plan["runtime"]["actual_l4_gate"] = {
        "archive": (
            "/media/jcole75/8T/arc2026-runs/"
            "vast_llada_step8_ttt16_occurrence2_runtime2_20260901"
        ),
        "approved": True,
        "seconds_per_task": 312.3477076292038,
        "peak_reserved_bytes": 18100518912,
        "task100_candidate2_exact": True,
        "task82_candidate2_exact": False,
    }
    source = llada.llada_phase_source(plan, LLADA_CHECKPOINT, MERGE_POLICY)
    old = '    hard_stop = float(clock["hard_stop"])\n'
    new = (
        '    ensemble_hard_stop = float(clock["hard_stop"])\n'
        '    if not CFG.is_rerun():\n'
        '        raise TimeoutError("visible smoke skips LLaDA to preserve weekly quota")\n'
        "    hard_stop = ensemble_hard_stop - int(\n"
        "        CFG.ENSEMBLE_POST_LLADA_OPENCODE_RESERVE_SECONDS\n"
        "    )\n"
    )
    if source.count(old) != 1:
        raise RuntimeError("LLaDA phase deadline anchor drift")
    return source.replace(old, new, 1)


def build_notebook() -> dict:
    notebook = opencode.build_notebook()
    cells = notebook["cells"]
    cells[0] = {"cell_type": "markdown", "metadata": {}, "source": opencode._lines(INTRO)}
    settings_cells = [cell for cell in cells if "ENSEMBLE_OPENCODE_RESERVE_SECONDS" in opencode._text(cell["source"])]
    if len(settings_cells) != 1:
        raise RuntimeError("expected one combined settings cell")
    settings_cells[0]["source"] = opencode._lines(
        _patch_combined_settings(opencode._text(settings_cells[0]["source"]))
    )
    run_indices = [
        index
        for index, cell in enumerate(cells)
        if "Starting NVARC primary solver" in opencode._text(cell["source"])
    ]
    if len(run_indices) != 1:
        raise RuntimeError("expected one NVARC execution cell")
    insert_at = run_indices[0] + 1
    support = [
        _writefile_cell("qwen_drm_ensemble.py", llada.QWEN_HELPER.read_text(encoding="utf-8")),
        _writefile_cell(
            "build_llada_eligible_slots_from_nvarc.py",
            llada.ELIGIBILITY_BUILDER.read_text(encoding="utf-8"),
        ),
        _writefile_cell(
            "run_architects_llada_kaggle_parallel.py",
            llada.COORDINATOR.read_text(encoding="utf-8"),
        ),
        opencode._code(_combined_llada_phase()),
    ]
    cells[insert_at:insert_at] = support
    opencode._with_cell_ids(cells)
    notebook["metadata"]["nvarc_llada_opencode"] = {
        "merge_policy": MERGE_POLICY,
        "llada_checkpoint": LLADA_CHECKPOINT,
        "llada_phase_seconds": LLADA_RESERVE_SECONDS,
        "post_llada_opencode_reserve_seconds": POST_LLADA_OPENCODE_RESERVE_SECONDS,
        "primary_attempt_1_preserved": True,
        "llada_candidate": "attempt_2",
        "query_labels_available_to_generation": False,
        "actual_l4_gate_approved": True,
        "llada_zero_shot_agreement_early_stop": True,
    }
    return notebook


def main() -> int:
    notebook = build_notebook()
    OUTPUT_NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(OUTPUT_NOTEBOOK)
    print("notebook_sha256", llada.sha256(OUTPUT_NOTEBOOK))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
