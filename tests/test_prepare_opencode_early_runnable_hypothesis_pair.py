"""CPU-only receipts for the prepare-only early-hypothesis pair."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.prepare_opencode_early_runnable_hypothesis_pair_20260909 import (
    INPUT_FILES,
    TREATMENT_RUN_ID,
    CONTROL_RUN_ID,
    normalize_command,
    sha256_file,
    verify_manifest,
)


ARCHIVE_ROOT = Path("/media/jcole75/8T/arc2026-runs")


def _bundle(run_id: str) -> Path:
    path = ARCHIVE_ROOT / run_id / "bundle"
    if not path.is_dir():
        pytest.skip(f"prepared 8T bundle is unavailable: {path}")
    return path


def test_prepared_pair_is_unqueued_and_input_bound() -> None:
    control = _bundle(CONTROL_RUN_ID)
    treatment = _bundle(TREATMENT_RUN_ID)
    cp = json.loads((control / "PLAN.json").read_text())
    tp = json.loads((treatment / "PLAN.json").read_text())
    cc = json.loads((control / "COMMANDS.json").read_text())
    tc = json.loads((treatment / "COMMANDS.json").read_text())

    assert cp["status_at_freeze"] == tp["status_at_freeze"] == "prepared_not_dispatched"
    assert cp["dispatch_status"] == tp["dispatch_status"] == "prepared_not_dispatched"
    assert cp["early_runnable_hypothesis"] is False
    assert tp["early_runnable_hypothesis"] is True
    assert cp["native_compaction_continue"] is False
    assert tp["native_compaction_continue"] is False
    for plan, commands in ((cp, cc), (tp, tc)):
        assert commands["predecessor"] == plan["predecessor"]
        assert commands["predecessor_success_marker"] == plan["predecessor_success_marker"]
        assert commands["predecessor_terminal_marker"] == plan["predecessor_terminal_marker"]
        assert commands["predecessor_gate_schema"] is None
        assert commands["predecessor_contract_schema"] == plan["predecessor_contract"]["schema"]
        assert commands["sampling_seed"]["plan_seed"] == plan["seed"] == 20260910
        assert commands["sampling_seed"]["driver_environment"] == "ARC_OPENCODE_SAMPLING_SEED"
        assert commands["sampling_seed"]["driver_source"] == "scripts/run_rlm_vision_pair.py"
        assert commands["sampling_seed"]["request_rewriter_source"] == "src/modules/opencode_arc_runner.py"
        assert commands["parser_receipt"]["parser"]["seed"] is None
    assert "--early-runnable-hypothesis" not in cc["argv"]
    assert tc["argv"].count("--early-runnable-hypothesis") == 1
    # The frozen plan records preparation state.  Run-level marker files live
    # outside this checkout and may legitimately appear after dispatch, so they
    # are not a stable property of the checked-in preparation receipt.
    assert verify_manifest(control)
    assert verify_manifest(treatment)
    for name in INPUT_FILES:
        assert sha256_file(control / name) == sha256_file(treatment / name)

    control_norm = normalize_command(cc["argv"], cp)
    treatment_norm = normalize_command(tc["argv"], tp, drop_early=True)
    assert control_norm == treatment_norm


def test_prepared_pair_sources_are_byte_identical() -> None:
    control = _bundle(CONTROL_RUN_ID)
    treatment = _bundle(TREATMENT_RUN_ID)
    control_files = {p.relative_to(control).as_posix() for p in control.rglob("*") if p.is_file()}
    treatment_files = {p.relative_to(treatment).as_posix() for p in treatment.rglob("*") if p.is_file()}
    assert control_files == treatment_files
    mutable = {"PLAN.json", "COMMANDS.json", "SHA256SUMS"}
    for relative in sorted(control_files - mutable):
        assert (control / relative).read_bytes() == (treatment / relative).read_bytes(), relative
