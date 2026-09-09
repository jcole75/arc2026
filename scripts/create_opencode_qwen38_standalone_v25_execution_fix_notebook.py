#!/usr/bin/env python3
"""Build the private v25 OpenCode execution-fix L4 smoke notebook.

v25 is a separate candidate derived from the corrected v24 artifact.  It keeps
the v24 fit-to-budget scheduler and probe-validated embedded PRoot definitions,
but gives the visible smoke a 30-minute wall clock with a 25-minute server
startup/readiness deadline.  Competition reruns retain v24's 12-hour clock and
30-minute startup allowance.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import create_opencode_qwen38_standalone_v24_visiblecap_notebook as v24


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = (
    ROOT
    / "notebooks/arc2026-opencode-qwen38-l4x4-standalone-v25-execution-fix-kaggle.ipynb"
)
KERNEL_ID = "jcole75/opencode-qwen3-8-l4x4-v25-execution-fix"
TITLE = "OpenCode Qwen3.8 L4x4 v25 Execution Fix"
VISIBLE_TASK_IDS = ["16de56c4", "221dfab4", "247ef758", "4a21e3da"]
VISIBLE_RUN_SECONDS = 30 * 60
VISIBLE_STARTUP_TIMEOUT_SECONDS = 25 * 60
HIDDEN_RUN_SECONDS = 12 * 3600
HIDDEN_STARTUP_TIMEOUT_SECONDS = 30 * 60
VISIBLE_FINAL_BUFFER_SECONDS = 2 * 60
HIDDEN_FINAL_BUFFER_SECONDS = 10 * 60


def source(cell: dict) -> str:
    value = cell.get("source") or []
    return "".join(value) if isinstance(value, list) else str(value)


def set_source(cell: dict, value: str) -> None:
    cell["source"] = value.splitlines(keepends=True)


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"expected one {label} fragment, got {count}")
    return text.replace(old, new, 1)


def _patch_intro(text: str) -> str:
    text = _replace_once(
        text,
        "This v24 artifact also surgically refreshes only the embedded historical ",
        "This v25 artifact retains v24's surgical refresh of only the embedded historical ",
        "v24 intro provenance",
    )
    return _replace_once(
        text,
        "the prompt steers the model away from native edit.",
        "the prompt steers the model away from native edit. v25 bounds visible "
        "server startup and readiness at 25 minutes from the startup cell and the "
        "visible hard wall clock at 30 minutes from the settings clock.",
        "v25 deadline explanation",
    )


def _patch_settings(text: str) -> str:
    text = _replace_once(
        text,
        'CORRECTION_PROFILE = "v23-coverage-standard-noprecommit-stage1200-readiness-buffer-checkpoint-v1"',
        'CORRECTION_PROFILE = "v25-execution-fix-l4-smoke-budget-and-proot-write-v1"',
        "v25 correction profile",
    )
    text = _replace_once(
        text,
        "VISIBLE_RUN_SECONDS = 25 * 60",
        "VISIBLE_RUN_SECONDS = 30 * 60",
        "v25 visible clock",
    )
    text = _replace_once(
        text,
        "ENSEMBLE_OPENCODE_SERVER_START_TIMEOUT = 1800",
        "ENSEMBLE_OPENCODE_SERVER_START_TIMEOUT = (\n"
        "    25 * 60 if not _VISIBLE_SETTINGS_RERUN else 30 * 60\n"
        ")",
        "v25 startup deadline",
    )
    text = _replace_once(
        text,
        '            "startup_failure_policy": STARTUP_FAILURE_POLICY,\n',
        '            "startup_failure_policy": STARTUP_FAILURE_POLICY,\n'
        '            "startup_timeout_seconds": ENSEMBLE_OPENCODE_SERVER_START_TIMEOUT,\n'
        '            "visible_hard_wall_clock_seconds": (\n'
        '                TOTAL_RUN_SECONDS if not KAGGLE_IS_COMPETITION_RERUN else None\n'
        '            ),\n',
        "v25 execution contract logging",
    )
    return text


def build_notebook() -> dict:
    notebook = v24.build_notebook()
    notebook["cells"][0]["source"] = _patch_intro(
        source(notebook["cells"][0])
    ).splitlines(keepends=True)
    notebook["cells"][1]["source"] = _patch_settings(
        source(notebook["cells"][1])
    ).splitlines(keepends=True)

    metadata = notebook.setdefault("metadata", {})
    metadata["arc2026_v25_execution_fix"] = {
        "base": "v24-visible-cap",
        "kernel_id": KERNEL_ID,
        "title": TITLE,
        "visibility": "private",
        "machine_shape": "NvidiaL4",
        "accelerator": "nvidiaL4",
        "enable_internet": False,
        "visible_panel_task_ids": VISIBLE_TASK_IDS,
        "visible_run_seconds": VISIBLE_RUN_SECONDS,
        "visible_startup_timeout_seconds": VISIBLE_STARTUP_TIMEOUT_SECONDS,
        "visible_final_buffer_seconds": VISIBLE_FINAL_BUFFER_SECONDS,
        "hidden_competition_rerun_seconds": HIDDEN_RUN_SECONDS,
        "hidden_startup_timeout_seconds": HIDDEN_STARTUP_TIMEOUT_SECONDS,
        "hidden_competition_rerun_final_buffer_seconds": HIDDEN_FINAL_BUFFER_SECONDS,
        "execution_contract": "startup-readiness-deadline-25m-hard-wall-30m-v1",
        "purpose": (
            "real-model validation of the v24 fit-to-budget scheduler and "
            "probe-validated PRoot native-write workaround on four L4 workers"
        ),
        "embedded_runner_probe_receipt": str(
            v24.PROBE_RECEIPT_PATH.relative_to(ROOT)
        ),
        "no_code_dataset_upload_required": True,
        "push_status": "prepared_not_pushed",
    }
    return notebook


def concatenated_source_sha256(notebook: dict) -> str:
    joined = "".join(source(cell) for cell in notebook.get("cells") or [])
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def main() -> int:
    notebook = build_notebook()
    OUTPUT.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print("Wrote", OUTPUT)
    print("Notebook SHA256", hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
    print("Cell-source SHA256", concatenated_source_sha256(notebook))
    print("Push status: not pushed; private visible-smoke candidate only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
