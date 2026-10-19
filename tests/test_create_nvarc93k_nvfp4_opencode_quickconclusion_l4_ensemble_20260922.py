from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import nbformat


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import create_nvarc93k_nvfp4_opencode_quickconclusion_l4_ensemble_20260922 as builder  # noqa: E402


def _source(notebook: dict, index: int) -> str:
    return "".join(notebook["cells"][index].get("source", []))


def test_production_candidate_keeps_normal_hidden_budget_and_audited_runtime():
    notebook = builder.build_notebook()
    cell3 = _source(notebook, 3)
    cell13 = _source(notebook, 13)
    cell17 = _source(notebook, 17)
    constants, _ = builder.base._literal_assignment(cell17, "CONSTANTS")

    assert "TOTAL_RUN_SECONDS = 12 * 3600" in cell3
    assert "ENSEMBLE_TOTAL_SECONDS = 12 * 3600" in cell13
    assert "ENSEMBLE_FINAL_BUFFER_SECONDS = 10 * 60" in cell13
    assert "ENSEMBLE_OPENCODE_MIN_START_SECONDS = 70 * 60" in cell13
    assert "PUBLIC_L4_VALIDATION" not in cell17
    assert 'if CFG.is_rerun():' in _source(notebook, 15)
    assert 'if CFG.is_rerun():' in _source(notebook, 16)

    metadata = constants["METADATA"]
    assert metadata["run_id"] == builder.RUN_ID
    assert metadata["production_candidate"] is True
    assert metadata["hidden_submission_candidate"] is True
    assert metadata["l4_validation_artifact"] is False
    assert metadata["audited_runtime_overlay"] == "opencode_kaggle_runtime_overlay_20260922"
    assert metadata["opencode_policy"] == "quick-conclusion-step6-multitest-first"
    assert metadata["opencode_max_unmodified_solver_steps"] == 6
    assert metadata["opencode_rescue_disable_thinking"] is True
    assert metadata["opencode_rescue_timeout_seconds"] == 180
    assert metadata["opencode_rescue_max_steps"] == 3
    assert '"--no-write-rescue-timeout", "180"' in cell17
    assert '"--no-write-rescue-max-steps", "3"' in cell17
    assert "def proot_bridge_cpu_probe(bundle):" in cell17
    assert cell17.count("\n        proot_bridge_cpu_probe(bundle)\n") == 1
    assert cell17.index("\n        proot_cpu_probe(bundle)\n") < cell17.index(
        "\n        proot_bridge_cpu_probe(bundle)\n"
    ) < cell17.index("\n        model_root, site, runtime = prepare_assets()\n")

    # The base generator embeds the current fallback shim and CUDA canary in
    # both starter and worker copies; the runtime bundle carries the same
    # current ensemble module and selective overlay as the validation build.
    assert "_STARTER_FALLBACK_FLASH_ATTN" in _source(notebook, 7)
    assert "all_false_row_max_abs_error" in _source(notebook, 7)
    files, _ = builder.quick._unpack_bundle(constants["BUNDLE_B64"])
    runner = files[builder.quick.runtime_overlay.RUNNER_NAME].decode()
    evaluator = files[builder.quick.runtime_overlay.EVALUATOR_NAME].decode()
    assert "scheduler_stop_unix(args, started)" in runner
    assert "baseline_submission=nvarc_submission" in runner
    assert "validate_slot_report(" in runner
    assert "stage_remaining_seconds(args, stage_budget" in evaluator
    assert files[builder.quick.runtime_overlay.ENSEMBLE_NAME] == (
        ROOT / builder.quick.runtime_overlay.ENSEMBLE_NAME
    ).read_bytes()


def test_production_candidate_artifact_and_metadata_are_reproducible():
    notebook = builder.build_notebook()
    nbformat.validate(nbformat.from_dict(notebook))
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = _source(notebook, index)
        if source.startswith("%%writefile "):
            source = source.split("\n", 1)[1]
        ast.parse(source, filename=f"cell-{index}")

    subprocess.run([sys.executable, str(Path(builder.__file__))], check=True)
    assert json.loads(builder.OUTPUT.read_text()) == builder.build_notebook()
    metadata = json.loads((builder.DIST / "kernel-metadata.json").read_text())
    assert metadata["id"] == builder.SLUG
    assert metadata["title"] == builder.TITLE
    assert metadata["machine_shape"] == "NvidiaL4"
    receipt = json.loads((builder.DIST / "BUILD_RECEIPT.json").read_text())
    assert receipt["notebook_sha256"] == hashlib.sha256(builder.OUTPUT.read_bytes()).hexdigest()
    assert receipt["total_seconds"] == 12 * 3600
    assert receipt["hidden_rerun_gates_preserved"] is True
    assert receipt["forced_holes"] is False
