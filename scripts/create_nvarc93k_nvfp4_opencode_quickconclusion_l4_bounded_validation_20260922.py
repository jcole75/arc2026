#!/usr/bin/env python3
"""Build a one-hour four-L4 NVARC plus promoted OpenCode integration check.

This artifact is deliberately separate from the hidden submission notebooks.  It
executes the real NVARC handoff on a small, fixed public panel and then enters
the same holes-only OpenCode path when the primary leaves residual slots.  The
clock includes setup, model startup, generation, publication, and cleanup.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import create_nvarc93k_nvfp4_multitest_first_notebook as base
import create_nvarc93k_nvfp4_opencode_quickconclusion_20260919 as quick
from opencode_kaggle_runtime_overlay_20260922 import patch_l4_no_write_rescue_launch
from repair_nvarc_kaggle_site_path_20260922 import repair_notebook


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/arc2026-nvarc-opencode-l4-audit-20260922.ipynb"
DIST = ROOT / "dist/kaggle-kernels/nvarc-opencode-l4-audit-20260922"
DIST_OUTPUT = DIST / OUTPUT.name
BASE_KERNEL_METADATA = (
    ROOT
    / "dist/kaggle-kernels/nvarc93k-nvfp4-opencode-multi-test-first-20260915/kernel-metadata.json"
)
SLUG = "jcole75/nvarc-opencode-l4-audit-20260922"
RUN_ID = "nvarc_opencode_l4_audit_20260922"

VALIDATION_TOTAL_SECONDS = 3600
NVARC_TOTAL_SECONDS = 1500
NVARC_TIMEOUT_SAFETY_SECONDS = 120
NVARC_MAX_SECONDS_PER_KEY = 420
MIN_RESIDUAL_SECONDS = 900
ARCHIVE_RESERVE_SECONDS = 120
PANEL_IDS = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]
FORCED_HOLE_PLAN = {
    "one_slot": {
        "task_id": "981571dc",
        "test_index": 0,
        "empty_slots": ["attempt_1"],
        "retained_slots": ["attempt_2"],
    },
    "both_slots": {
        "task_id": "0934a4d8",
        "test_index": 0,
        "empty_slots": ["attempt_1", "attempt_2"],
    },
    "multi_test_sibling": {
        "task_id": "36a08778",
        "forced_test_index": 0,
        "empty_slots": ["attempt_1", "attempt_2"],
        "sibling_test_indices": [1],
        "sibling_policy": "preserve_raw_nvarc_rows_and_send_task_atomically",
    },
}


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"expected one {label} anchor, found {count}")
    return text.replace(old, new, 1)


def _replace_assignment(source: str, name: str, value: dict) -> str:
    tree = ast.parse(source)
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.Assign)
        and len(item.targets) == 1
        and isinstance(item.targets[0], ast.Name)
        and item.targets[0].id == name
    )
    lines = source.splitlines(keepends=True)
    return "".join(lines[: node.lineno - 1]) + f"{name} = {value!r}\n" + "".join(lines[node.end_lineno :])


def _source(notebook: dict, index: int) -> str:
    return base._text(notebook["cells"][index])


def _patch_validation_gates(notebook: dict) -> None:
    # Cell 2 executes before settings.py and all later handoff cells.  Make the
    # validation mode available to every cell without changing Kaggle's rerun
    # environment variable or the hidden submission path.
    cell2 = _source(notebook, 2)
    cell2 = (
        f"PUBLIC_L4_VALIDATION = True\n"
        f"VALIDATION_TOTAL_SECONDS = {VALIDATION_TOTAL_SECONDS}\n"
        f"VALIDATION_MIN_RESIDUAL_SECONDS = {MIN_RESIDUAL_SECONDS}\n\n"
        + cell2
    )
    cell2 = _replace_once(
        cell2,
        "_EARLY_TOTAL_SECONDS = 12 * 3600",
        "_EARLY_TOTAL_SECONDS = VALIDATION_TOTAL_SECONDS",
        "bounded early clock duration",
    )
    cell2 = _replace_once(
        cell2,
        'if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):',
        'if os.getenv("KAGGLE_IS_COMPETITION_RERUN") or PUBLIC_L4_VALIDATION:',
        "bounded early clock gate",
    )
    base._set_text(notebook["cells"][2], cell2)

    # Run the real NVARC process for the fixed public panel.  It retains the
    # canonical model/runtime hashes and only shortens the validation budget.
    cell3 = _source(notebook, 3)
    cell3 = _replace_once(cell3, "TOTAL_RUN_SECONDS = 12 * 3600", f"TOTAL_RUN_SECONDS = {NVARC_TOTAL_SECONDS}", "NVARC total clock")
    cell3 = _replace_once(cell3, "TIMEOUT_SAFETY_SECONDS = 10 * 60", f"TIMEOUT_SAFETY_SECONDS = {NVARC_TIMEOUT_SAFETY_SECONDS}", "NVARC safety clock")
    cell3 = _replace_once(cell3, "MAX_SECONDS_PER_KEY = 1320", f"MAX_SECONDS_PER_KEY = {NVARC_MAX_SECONDS_PER_KEY}", "NVARC per-key budget")
    cell3 = _replace_once(
        cell3,
        'EVAL_ONLY_KEYS = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]',
        f"EVAL_ONLY_KEYS = {PANEL_IDS!r}",
        "validation panel",
    )
    cell3 += "\nPUBLIC_L4_VALIDATION = True\n"
    base._set_text(notebook["cells"][3], cell3)

    # Cells 11-16 normally gate the primary and ensemble behind
    # KAGGLE_IS_COMPETITION_RERUN.  Validation keeps the same code path while
    # using public evaluation challenges and the fixed panel above.
    cell11 = _source(notebook, 11)
    # Cell 11 also contains a challenge-resolution helper that intentionally
    # remains rerun-only.  The producer gate is the later top-level guard;
    # target that occurrence instead of broadening the helper accidentally.
    producer_gate = cell11.rfind("if CFG.is_rerun():")
    if producer_gate < 0:
        raise RuntimeError("producer gate missing from cell 11")
    cell11 = (
        cell11[:producer_gate]
        + "if CFG.is_rerun() or PUBLIC_L4_VALIDATION:"
        + cell11[producer_gate + len("if CFG.is_rerun():") :]
    )
    cell11 = _replace_once(
        cell11,
        'int(clock.get("total_seconds", -1)) != 12 * 3600',
        'int(clock.get("total_seconds", -1)) != VALIDATION_TOTAL_SECONDS',
        "validation clock check",
    )
    expected, _ = base._literal_assignment(cell11, "expected_runtime_hashes")
    # Recompute the accepted settings hash after the bounded panel overrides.
    settings_code = cell3.split("\n", 1)[1]
    expected["settings.py"] = list(expected["settings.py"]) + [
        hashlib.sha256(settings_code.encode()).hexdigest(),
        hashlib.sha256((settings_code.rstrip("\n") + "\n").encode()).hexdigest(),
    ]
    cell11 = _replace_assignment(cell11, "expected_runtime_hashes", expected)
    expected_settings, _ = base._literal_assignment(cell11, "expected_primary_settings")
    expected_settings.update(
        TOTAL_RUN_SECONDS=NVARC_TOTAL_SECONDS,
        TIMEOUT_SAFETY_SECONDS=NVARC_TIMEOUT_SAFETY_SECONDS,
        MAX_SECONDS_PER_KEY=NVARC_MAX_SECONDS_PER_KEY,
    )
    cell11 = _replace_assignment(cell11, "expected_primary_settings", expected_settings)
    cell11 = cell11.replace(
        "resolved NVARC settings differ from scored ref 55728713",
        "resolved NVARC settings differ from bounded validation contract",
    )
    base._set_text(notebook["cells"][11], cell11)

    cell12 = _source(notebook, 12)
    cell12 = _replace_once(
        cell12,
        "if not CFG.is_rerun():",
        "if not CFG.is_rerun() and not PUBLIC_L4_VALIDATION:",
        "primary visible preflight gate",
    )
    base._set_text(notebook["cells"][12], cell12)

    cell13 = _source(notebook, 13)
    cell13 = _replace_once(cell13, "if CFG.is_rerun():", "if CFG.is_rerun() or PUBLIC_L4_VALIDATION:", "ensemble receipt gate")
    cell13 = _replace_once(cell13, "ENSEMBLE_TOTAL_SECONDS = 12 * 3600", f"ENSEMBLE_TOTAL_SECONDS = {VALIDATION_TOTAL_SECONDS}", "ensemble validation clock")
    cell13 = _replace_once(cell13, "ENSEMBLE_FINAL_BUFFER_SECONDS = 10 * 60", f"ENSEMBLE_FINAL_BUFFER_SECONDS = {ARCHIVE_RESERVE_SECONDS}", "ensemble archive reserve")
    cell13 = _replace_once(cell13, "ENSEMBLE_OPENCODE_MIN_START_SECONDS = 70 * 60", f"ENSEMBLE_OPENCODE_MIN_START_SECONDS = {MIN_RESIDUAL_SECONDS}", "ensemble minimum residual")
    base._set_text(notebook["cells"][13], cell13)

    cell15 = _source(notebook, 15)
    cell15 = _replace_once(cell15, "if CFG.is_rerun():", "if CFG.is_rerun() or PUBLIC_L4_VALIDATION:", "slot-routing gate")
    base._set_text(notebook["cells"][15], cell15)

    cell16 = _source(notebook, 16)
    cell16 = _replace_once(cell16, "if CFG.is_rerun():", "if CFG.is_rerun() or PUBLIC_L4_VALIDATION:", "handoff gate")
    base._set_text(notebook["cells"][16], cell16)


def _patch_forced_hole_canary(notebook: dict) -> None:
    """Make the integration check exercise OpenCode even after a full NVARC fill.

    The raw NVARC submission is copied byte-for-byte before this diagnostic
    creates a separate baseline with explicit placeholders.  The baseline is
    used only for slot routing and OpenCode; the original receipt/hash remains
    available for audit and is checked again before the fallback starts.
    """
    cell15 = _source(notebook, 15)
    old_primary_block = (
        "    nvarc = json.loads(final_path.read_text()) if final_path.is_file() else empty_submission(challenges)\n"
        "    atomic_write_json(nvarc_path, nvarc)\n"
        "    counts = load_nvarc_occurrence_counts(CFG.OUTPUT_DIR)\n"
        "    slots = classify_nvarc_slots(\n"
    )
    new_primary_block = (
        "    raw_primary_bytes = final_path.read_bytes() if final_path.is_file() else b\"\"\n"
        "    raw_nvarc = json.loads(raw_primary_bytes.decode()) if raw_primary_bytes else empty_submission(challenges)\n"
        "    nvarc = json.loads(json.dumps(raw_nvarc))\n"
        "    if PUBLIC_L4_VALIDATION:\n"
        "        # Keep the exact primary artifact separate from this forced-hole\n"
        "        # diagnostic baseline.  Never overwrite the primary receipt.\n"
        "        original_path = working / \"nvarc_primary_submission_original.json\"\n"
        "        original_tmp = original_path.with_name(original_path.name + \".tmp\")\n"
        "        original_tmp.write_bytes(raw_primary_bytes)\n"
        "        original_tmp.replace(original_path)\n"
        "        one_row = nvarc.get(\"981571dc\", [])[0]\n"
        "        both_row = nvarc.get(\"0934a4d8\", [])[0]\n"
        "        sibling_rows = nvarc.get(\"36a08778\", [])\n"
        "        def _validation_grid(value):\n"
        "            return (\n"
        "                isinstance(value, list)\n"
        "                and bool(value)\n"
        "                and all(isinstance(row, list) and row for row in value)\n"
        "                and len({len(row) for row in value}) == 1\n"
        "                and all(type(cell) is int and 0 <= cell <= 9 for row in value for cell in row)\n"
        "                and value != [[0]]\n"
        "            )\n"
        "        if not _validation_grid(one_row.get(\"attempt_2\")):\n"
        "            raise RuntimeError(\"forced one-slot canary needs a retained NVARC attempt_2\")\n"
        "        if len(sibling_rows) < 2:\n"
        "            raise RuntimeError(\"forced multi-test canary task lost its sibling test row\")\n"
        "        sibling_before = json.dumps(sibling_rows[1], sort_keys=True, separators=(\",\", \":\"))\n"
        "        one_row[\"attempt_1\"] = [[0]]\n"
        "        both_row[\"attempt_1\"] = [[0]]\n"
        "        both_row[\"attempt_2\"] = [[0]]\n"
        "        sibling_rows[0][\"attempt_1\"] = [[0]]\n"
        "        sibling_rows[0][\"attempt_2\"] = [[0]]\n"
        "        if json.dumps(sibling_rows[1], sort_keys=True, separators=(\",\", \":\")) != sibling_before:\n"
        "            raise RuntimeError(\"forced multi-test canary mutated the sibling NVARC row\")\n"
        "        forced_receipt = {\n"
        "            \"mode\": \"forced_holes_public_panel_execution_check\",\n"
        "            \"score_claim\": False,\n"
        "            \"original_primary_bytes_sha256\": hashlib.sha256(raw_primary_bytes).hexdigest(),\n"
        "            \"one_slot\": {\"task_id\": \"981571dc\", \"test_index\": 0, \"empty_slots\": [\"attempt_1\"], \"retained_slots\": [\"attempt_2\"]},\n"
        "            \"both_slots\": {\"task_id\": \"0934a4d8\", \"test_index\": 0, \"empty_slots\": [\"attempt_1\", \"attempt_2\"]},\n"
        "            \"multi_test_sibling\": {\n"
        "                \"task_id\": \"36a08778\",\n"
        "                \"forced_test_index\": 0,\n"
        "                \"sibling_test_indices\": [1],\n"
        "                \"sibling_test_1_sha256\": hashlib.sha256(sibling_before.encode()).hexdigest(),\n"
        "            },\n"
        "        }\n"
        "        atomic_write_json(working / \"nvarc_validation_forced_holes.json\", forced_receipt)\n"
        "    atomic_write_json(nvarc_path, nvarc)\n"
        "    counts = load_nvarc_occurrence_counts(CFG.OUTPUT_DIR)\n"
        "    slots = classify_nvarc_slots(\n"
    )
    cell15 = _replace_once(cell15, old_primary_block, new_primary_block, "validation primary baseline")
    cell15 = _replace_once(
        cell15,
        "    import json\n",
        "    import hashlib\n    import json\n",
        "validation hashlib import",
    )
    forced_slot_anchor = (
        "    slots = classify_nvarc_slots(\n"
        "        nvarc,\n"
        "        challenges,\n"
        "        occurrence_counts=counts,\n"
        "        min_occurrences_attempt_1=int(getattr(CFG, \"ENSEMBLE_NVARC_MIN_OCCURRENCES_ATTEMPT_1\", 1)),\n"
        "        min_occurrences_attempt_2=int(getattr(CFG, \"ENSEMBLE_NVARC_MIN_OCCURRENCES_ATTEMPT_2\", 1)),\n"
        "        preserve_all_valid_candidates=True,\n"
        "    )\n"
    )
    forced_slot_replacement = forced_slot_anchor + (
        "    if PUBLIC_L4_VALIDATION:\n"
        "        for _task_id, _test_index, _attempts in (\n"
        "            (\"981571dc\", 0, (\"attempt_1\",)),\n"
        "            (\"0934a4d8\", 0, (\"attempt_1\", \"attempt_2\")),\n"
        "            (\"36a08778\", 0, (\"attempt_1\", \"attempt_2\")),\n"
        "        ):\n"
        "            _status = slots[_task_id][_test_index]\n"
        "            for _attempt in _attempts:\n"
        "                _status[_attempt] = {\"grid\": [[0]], \"occurrences\": 0, \"copy_input\": False, \"keep\": False}\n"
        "                if _attempt in _status[\"kept\"]:\n"
        "                    _status[\"kept\"].remove(_attempt)\n"
        "                if _attempt not in _status[\"empty\"]:\n"
        "                    _status[\"empty\"].append(_attempt)\n"
        "        _retained = slots[\"981571dc\"][0]\n"
        "        if _retained[\"kept\"] != [\"attempt_2\"] or _retained[\"empty\"] != [\"attempt_1\"]:\n"
        "            raise RuntimeError(\"forced one-slot canary did not retain a real NVARC candidate\")\n"
    )
    cell15 = _replace_once(cell15, forced_slot_anchor, forced_slot_replacement, "forced validation slots")
    base._set_text(notebook["cells"][15], cell15)

    cell16 = _source(notebook, 16)
    cell16 = _replace_once(
        cell16,
        "    current_submission_sha256 = hashlib.sha256(\n"
        "        (working / \"submission.json\").read_bytes()\n"
        "    ).hexdigest()\n",
        "    audited_primary_path = (\n"
        "        working / \"nvarc_primary_submission_original.json\"\n"
        "        if PUBLIC_L4_VALIDATION\n"
        "        else working / \"submission.json\"\n"
        "    )\n"
        "    if not audited_primary_path.is_file():\n"
        "        raise RuntimeError(\"byte-exact NVARC primary artifact is missing\")\n"
        "    current_submission_sha256 = hashlib.sha256(\n"
        "        audited_primary_path.read_bytes()\n"
        "    ).hexdigest()\n",
        "byte-exact primary receipt check",
    )
    cell16 = _replace_once(
        cell16,
        "    if not isinstance(jobs, list):\n"
        "        raise RuntimeError(\"OpenCode task plan is missing its jobs list\")\n"
        "    expected_job_ids = set()\n",
        "    if not isinstance(jobs, list):\n"
        "        raise RuntimeError(\"OpenCode task plan is missing its jobs list\")\n"
        "    allowed_job_ids = (\n"
        "        None\n"
        "        if CFG.is_rerun()\n"
        "        else set(getattr(CFG, \"EVAL_ONLY_KEYS\", None) or ())\n"
        "    )\n"
        "    expected_job_ids = set()\n",
        "validation allowed job ids",
    )
    cell16 = _replace_once(
        cell16,
        "        if task_has_hole:\n"
        "            expected_job_ids.add(task_id)\n",
        "        if task_has_hole and (allowed_job_ids is None or task_id in allowed_job_ids):\n"
        "            expected_job_ids.add(task_id)\n",
        "validation expected job filter",
    )
    base._set_text(notebook["cells"][16], cell16)

    cell17 = _source(notebook, 17)
    cell17 = _replace_once(
        cell17,
        'ROOT_SUBMISSION = Path("/kaggle/working/submission.json")\n',
        'ROOT_SUBMISSION = Path("/kaggle/working/submission.json")\n'
        '\n'
        'def _canonical_raw_primary_path():\n'
        '    """Return the handoff-root copy written by the NVARC producer."""\n'
        '    return ROOT_SUBMISSION.parent / "nvarc_primary_submission_original.json"\n',
        "canonical raw NVARC path helper",
    )
    cell17 = _replace_once(
        cell17,
        "        if not HIDDEN_RERUN:\n            STATE[\"status\"] = \"visible_structural_preflight_only\"\n",
        "        if not HIDDEN_RERUN and not PUBLIC_L4_VALIDATION:\n            STATE[\"status\"] = \"visible_structural_preflight_only\"\n",
        "OpenCode validation execution gate",
    )
    cell17 = _replace_once(
        cell17,
        "        primary = json.loads(primary_path.read_text())\n"
        "        plan = json.loads(plan_path.read_text())\n",
        "        primary = json.loads(primary_path.read_text())\n"
        "        if PUBLIC_L4_VALIDATION:\n"
        "            original_primary_path = _canonical_raw_primary_path()\n"
        "            if not original_primary_path.is_file():\n"
        "                raise RuntimeError(\"forced-hole validation lost the raw NVARC primary artifact\")\n"
        "            STATE[\"nvarc_primary_original\"] = {\n"
        "                \"path\": str(original_primary_path),\n"
        "                \"sha256\": digest(original_primary_path),\n"
        "                \"score_claim\": False,\n"
        "            }\n"
        "        plan = json.loads(plan_path.read_text())\n",
        "raw NVARC artifact receipt in OpenCode main",
    )
    cell17 = _replace_once(
        cell17,
        "        original_hole_order = {task_id: index for index, task_id in enumerate(hole_ids)}\n",
        "        if PUBLIC_L4_VALIDATION:\n"
        "            allowed_panel_ids = {str(value) for value in META.get(\"l4_validation_panel\", ())}\n"
        "            required_forced_hole_ids = {\"0934a4d8\", \"981571dc\", \"36a08778\"}\n"
        "            if not set(hole_ids).issubset(allowed_panel_ids):\n"
        "                raise RuntimeError(\"OpenCode validation plan admitted a task outside the fixed panel\")\n"
        "            if not required_forced_hole_ids.issubset(set(hole_ids)):\n"
        "                raise RuntimeError(\"OpenCode validation plan did not retain every forced-hole canary task\")\n"
        "        original_hole_order = {task_id: index for index, task_id in enumerate(hole_ids)}\n",
        "validation public panel job guard",
    )
    base._set_text(notebook["cells"][17], cell17)


def build_notebook() -> dict:
    notebook = quick.build_notebook()
    _patch_validation_gates(notebook)
    _patch_forced_hole_canary(notebook)
    repair_notebook(notebook)

    source = _source(notebook, 17)
    constants, _ = base._literal_assignment(source, "CONSTANTS")
    metadata = constants["METADATA"]
    metadata.update(
        run_id=RUN_ID,
        visible_max_seconds=float(VALIDATION_TOTAL_SECONDS),
        visible_archive_reserve_seconds=float(ARCHIVE_RESERVE_SECONDS),
        hidden_submission_candidate=False,
        l4_bounded_validation=True,
        l4_validation_panel=PANEL_IDS,
        l4_validation_panel_count=len(PANEL_IDS),
        l4_validation_primary_seconds=NVARC_TOTAL_SECONDS,
        l4_validation_min_residual_seconds=MIN_RESIDUAL_SECONDS,
        l4_validation_clock_seconds=VALIDATION_TOTAL_SECONDS,
        pip_install_no_compile=True,
        l4_validation_mode="forced_holes_public_panel_execution_check",
        l4_validation_forced_hole_plan=FORCED_HOLE_PLAN,
        l4_validation_requires_opencode=True,
        l4_validation_score_claim=False,
        l4_validation_preserves_raw_nvarc_receipt=True,
        l4_validation_nvarc_worker_count=4,
        l4_validation_flash_attention_canary="/kaggle/working/nvarc_flash_attention_fallback_canary.json",
        l4_validation_flash_attention_bottom_right_causal=True,
        l4_validation_flash_attention_shim_copies_compared=True,
        l4_validation_flash_attention_all_false_rows_checked=True,
        opencode_rescue_timeout_seconds=180,
        opencode_rescue_timeout_policy="reserved inside shared task and notebook deadlines",
        opencode_rescue_max_steps=3,
    )
    source = _replace_assignment(source, "CONSTANTS", constants)
    source = patch_l4_no_write_rescue_launch(source)
    source = _replace_once(
        source,
        'HIDDEN_RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true", "yes", "on"}\n',
        'HIDDEN_RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true", "yes", "on"}\nPUBLIC_L4_VALIDATION = True\n',
        "OpenCode validation mode",
    )
    source = _replace_once(
        source,
        '            "mode": "hidden_test",\n',
        '            "mode": ("public_l4_bounded_validation" if PUBLIC_L4_VALIDATION and not HIDDEN_RERUN else "hidden_test"),\n',
        "validation competition mode",
    )
    residual_gate = '        if remaining() < 4200:\n'
    if source.count(residual_gate) != 2:
        raise RuntimeError(
            "expected two quick-conclusion residual gates, "
            f"found {source.count(residual_gate)}"
        )
    source = source.replace(
        residual_gate,
        '        if remaining() < VALIDATION_MIN_RESIDUAL_SECONDS:\n',
    )
    # Avoid compiling every wheel into bytecode during the offline vLLM
    # install.  Python still compiles modules when imported, so this only saves
    # unused wheelhouse work on the startup critical path.
    source = _replace_once(
        source,
        '"--no-index", "--no-deps",\n',
        '"--no-index", "--no-deps", "--no-compile",\n',
        "offline pip flags",
    )
    compile(source, "<nvarc-quickconclusion-l4-bounded-validation>", "exec")
    base._set_text(notebook["cells"][17], source)

    intro = base._text(notebook["cells"][0])
    intro += (
        "\n\n## Four-L4 bounded ensemble validation\n\n"
        f"Runs the canonical NVARC primary on the fixed four-task public panel {PANEL_IDS!r} "
        f"with a {NVARC_TOTAL_SECONDS}-second primary budget inside a {VALIDATION_TOTAL_SECONDS}-second "
        "startup-through-publication clock. The promoted quick-conclusion OpenCode residual keeps "
        "holes-only atomic merging, TP4/MTP2, concurrency 16, and a minimum residual gate. "
        "After saving the byte-exact NVARC receipt, this diagnostic creates a labeled baseline "
        "with one forced attempt hole, one forced two-attempt hole, and one forced two-attempt "
        "hole on the first row of the two-test task while preserving its sibling row. This "
        "guarantees OpenCode execution even when the primary filled every selected slot. "
        "A rank-zero worker also records a CUDA fallback-attention equivalence check against native "
        "FlashAttention when present, including bottom-right cached decode semantics. The forced "
        "baseline is for runtime integration only and carries no ensemble score claim.\n"
    )
    base._set_text(notebook["cells"][0], intro)
    notebook.setdefault("metadata", {})["arc2026_l4_bounded_validation"] = metadata.copy()
    return notebook


def main() -> None:
    notebook = build_notebook()
    payload = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.write_text(payload)
    DIST.mkdir(parents=True, exist_ok=True)
    DIST_OUTPUT.write_text(payload)
    base_metadata = json.loads(BASE_KERNEL_METADATA.read_text())
    metadata = {
        "id": SLUG,
        "title": "NVARC OpenCode L4 Audit 20260922",
        "code_file": OUTPUT.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [
            "jcole75/qwen38-27b-nvfp4-hf-snapshot",
            "jcole75/qwen38-vllm0271-cu130-packs-20260822bm",
            "jcole75/arc2026-qwen38-opencode-runtime",
        ],
        "competition_sources": ["arc-prize-2026-arc-agi-2"],
        "kernel_sources": list(base_metadata.get("kernel_sources", [])),
        "model_sources": ["jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1"],
        "machine_shape": "NvidiaL4",
        "docker_image": base_metadata["docker_image"],
        "docker_image_pinning_type": base_metadata.get("docker_image_pinning_type", "original"),
    }
    (DIST / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    receipt = {
        "run_id": RUN_ID,
        "kernel": SLUG,
        "notebook": str(OUTPUT),
        "notebook_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "panel_ids": PANEL_IDS,
        "total_seconds": VALIDATION_TOTAL_SECONDS,
        "nvarc_total_seconds": NVARC_TOTAL_SECONDS,
        "nvarc_timeout_safety_seconds": NVARC_TIMEOUT_SAFETY_SECONDS,
        "nvarc_max_seconds_per_key": NVARC_MAX_SECONDS_PER_KEY,
        "minimum_residual_seconds": MIN_RESIDUAL_SECONDS,
        "archive_reserve_seconds": ARCHIVE_RESERVE_SECONDS,
        "concurrency": 16,
        "pip_install_no_compile": True,
        "hidden_submission_candidate": False,
        "machine_shape": "NvidiaL4",
    }
    (DIST / "BUILD_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
