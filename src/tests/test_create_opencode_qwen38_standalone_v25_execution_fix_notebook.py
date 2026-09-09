from __future__ import annotations

import ast
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import create_opencode_qwen38_standalone_v24_visiblecap_notebook as v24  # noqa: E402
import create_opencode_qwen38_standalone_v25_execution_fix_notebook as v25  # noqa: E402


def _source(notebook: dict, index: int) -> str:
    value = notebook["cells"][index]["source"]
    return "".join(value) if isinstance(value, list) else str(value)


def test_v25_visible_deadlines_and_hidden_branch_are_emitted() -> None:
    notebook = v25.build_notebook()
    settings = _source(notebook, 1)
    ast.parse(settings.split("%%writefile settings.py\n", 1)[1])
    assert "VISIBLE_RUN_SECONDS = 30 * 60" in settings
    assert "TOTAL_RUN_SECONDS = 12 * 3600 if _VISIBLE_SETTINGS_RERUN else VISIBLE_RUN_SECONDS" in settings
    assert "FINAL_BUFFER_SECONDS = 10 * 60 if _VISIBLE_SETTINGS_RERUN else 2 * 60" in settings
    assert (
        "25 * 60 if not _VISIBLE_SETTINGS_RERUN else 30 * 60"
        in settings
    )
    assert 'CORRECTION_PROFILE = "v25-execution-fix-l4-smoke-budget-and-proot-write-v1"' in settings


def test_v25_preserves_v24_embedded_runtime_and_scheduler() -> None:
    base = v24.build_notebook()
    candidate = v25.build_notebook()
    for index in (2, 3, 4):
        assert _source(candidate, index) == _source(base, index)
    runtime = _source(candidate, 4)
    ast.parse(runtime)
    assert "available_first_pass_seconds = max(" in runtime
    assert "retry_reserve_seconds = min(" in runtime


def test_v25_metadata_binds_private_four_l4_smoke_contract() -> None:
    notebook = v25.build_notebook()
    metadata = notebook["metadata"]["arc2026_v25_execution_fix"]
    assert metadata == {
        "base": "v24-visible-cap",
        "kernel_id": v25.KERNEL_ID,
        "title": v25.TITLE,
        "visibility": "private",
        "machine_shape": "NvidiaL4",
        "accelerator": "nvidiaL4",
        "enable_internet": False,
        "visible_panel_task_ids": v25.VISIBLE_TASK_IDS,
        "visible_run_seconds": 1800,
        "visible_startup_timeout_seconds": 1500,
        "visible_final_buffer_seconds": 120,
        "hidden_competition_rerun_seconds": 43200,
        "hidden_startup_timeout_seconds": 1800,
        "hidden_competition_rerun_final_buffer_seconds": 600,
        "execution_contract": "startup-readiness-deadline-25m-hard-wall-30m-v1",
        "purpose": (
            "real-model validation of the v24 fit-to-budget scheduler and "
            "probe-validated PRoot native-write workaround on four L4 workers"
        ),
        "embedded_runner_probe_receipt": "eval_out/opencode_proot_native_tools_probe_20260907.json",
        "no_code_dataset_upload_required": True,
        "push_status": "prepared_not_pushed",
    }


def test_checked_in_v25_notebook_matches_builder() -> None:
    assert json.loads(v25.OUTPUT.read_text(encoding="utf-8")) == v25.build_notebook()
