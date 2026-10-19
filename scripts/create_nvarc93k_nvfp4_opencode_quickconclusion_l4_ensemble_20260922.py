#!/usr/bin/env python3
"""Build the audited normal-budget NVARC plus OpenCode ensemble candidate.

This candidate keeps the regular hidden-rerun gates and twelve-hour ensemble
clock.  It is separate from the forced-hole one-hour validation notebook so a
runtime check can never be mistaken for a submission candidate.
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
OUTPUT = ROOT / "notebooks/arc2026-nvarc-opencode-l4-ensemble-20260922.ipynb"
DIST = ROOT / "dist/kaggle-kernels/nvarc-opencode-l4-ensemble-20260922"
DIST_OUTPUT = DIST / OUTPUT.name
SLUG = "jcole75/nvarc-opencode-l4-ensemble-20260922"
TITLE = "NVARC OpenCode L4 Ensemble 20260922"
RUN_ID = "nvarc_opencode_l4_ensemble_20260922"


def _replace_assignment(source: str, name: str, value: dict) -> str:
    tree = ast.parse(source)
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in item.targets)
    )
    lines = source.splitlines(keepends=True)
    return "".join(lines[: node.lineno - 1]) + f"{name} = {value!r}\n" + "".join(lines[node.end_lineno :])


def build_notebook() -> dict:
    notebook = quick.build_notebook()
    repair_notebook(notebook)
    runtime = base._text(notebook["cells"][17])
    constants, _ = base._literal_assignment(runtime, "CONSTANTS")
    metadata = constants["METADATA"]
    metadata.update(
        run_id=RUN_ID,
        production_candidate=True,
        hidden_submission_candidate=True,
        l4_audited_ensemble_candidate=True,
        l4_validation_artifact=False,
        audited_runtime_overlay="opencode_kaggle_runtime_overlay_20260922",
        opencode_rescue_timeout_seconds=180,
        opencode_rescue_timeout_policy="reserved inside shared task and notebook deadlines",
        opencode_rescue_max_steps=3,
        audited_ensemble_source_sha256=hashlib.sha256(
            (ROOT / "src/modules/nvarc_opencode_ensemble.py").read_bytes()
        ).hexdigest(),
    )
    runtime = _replace_assignment(runtime, "CONSTANTS", constants)
    runtime = patch_l4_no_write_rescue_launch(runtime)
    compile(runtime, "<nvarc-opencode-l4-ensemble>", "exec")
    base._set_text(notebook["cells"][17], runtime)

    intro = base._text(notebook["cells"][0])
    intro += (
        "\n\n## Audited normal-budget ensemble candidate\n\n"
        "This candidate keeps the regular hidden-rerun gates and twelve-hour "
        "startup-through-cleanup clock. It embeds the current NVARC ensemble "
        "module, corrected cached-decode fallback attention shim and CUDA canary, "
        "the publisher helper, and the selective runtime overlay. The one-hour "
        "forced-hole notebook is the execution validation artifact; this notebook "
        "retains the normal hidden path and is the production candidate.\n"
    )
    base._set_text(notebook["cells"][0], intro)
    notebook.setdefault("metadata", {})["arc2026_nvarc_opencode_l4_ensemble_candidate"] = metadata.copy()
    return notebook


def main() -> None:
    notebook = build_notebook()
    payload = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.write_text(payload)
    DIST.mkdir(parents=True, exist_ok=True)
    DIST_OUTPUT.write_text(payload)

    base_metadata_path = (
        ROOT
        / "dist/kaggle-kernels/nvarc93k-nvfp4-opencode-multi-test-first-20260915/kernel-metadata.json"
    )
    source_metadata = json.loads(base_metadata_path.read_text())
    metadata = dict(source_metadata)
    metadata.update(
        id=SLUG,
        title=TITLE,
        code_file=OUTPUT.name,
        machine_shape="NvidiaL4",
    )
    (DIST / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    receipt = {
        "run_id": RUN_ID,
        "kernel": SLUG,
        "title": TITLE,
        "notebook": str(OUTPUT),
        "notebook_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "total_seconds": 12 * 3600,
        "nvarc_total_seconds": 12 * 3600,
        "ensemble_total_seconds": 12 * 3600,
        "archive_reserve_seconds": 10 * 60,
        "minimum_opencode_start_seconds": 70 * 60,
        "concurrency": 16,
        "machine_shape": "NvidiaL4",
        "hidden_rerun_gates_preserved": True,
        "hidden_submission_candidate": True,
        "forced_holes": False,
    }
    (DIST / "BUILD_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
