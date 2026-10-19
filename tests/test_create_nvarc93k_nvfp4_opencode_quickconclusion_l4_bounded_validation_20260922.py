from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import types

import nbformat


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import create_nvarc93k_nvfp4_opencode_quickconclusion_l4_bounded_validation_20260922 as builder  # noqa: E402


def source(notebook: dict, index: int) -> str:
    return "".join(notebook["cells"][index].get("source", []))


def _top_level_function(source_text: str, name: str) -> str:
    tree = ast.parse(source_text)
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == name
    )
    lines = source_text.splitlines(keepends=True)
    return "".join(lines[node.lineno - 1 : node.end_lineno])


def test_bounded_validation_runs_all_producer_gates_and_preserves_policy():
    notebook = builder.build_notebook()
    cell2 = source(notebook, 2)
    cell3 = source(notebook, 3)
    cell11 = source(notebook, 11)
    cell12 = source(notebook, 12)
    cell13 = source(notebook, 13)
    cell15 = source(notebook, 15)
    cell16 = source(notebook, 16)
    runtime = source(notebook, 17)
    constants, _ = builder.base._literal_assignment(runtime, "CONSTANTS")

    assert cell2.startswith("PUBLIC_L4_VALIDATION = True\n")
    assert "_EARLY_TOTAL_SECONDS = VALIDATION_TOTAL_SECONDS" in cell2
    assert 'if os.getenv("KAGGLE_IS_COMPETITION_RERUN") or PUBLIC_L4_VALIDATION:' in cell2
    assert "TOTAL_RUN_SECONDS = 1500" in cell3
    assert "TIMEOUT_SAFETY_SECONDS = 120" in cell3
    assert "MAX_SECONDS_PER_KEY = 420" in cell3

    # The challenge-resolution helper remains rerun-aware, while the actual
    # producer guard is explicitly opened for this public validation mode.
    assert cell11.count("if CFG.is_rerun() or PUBLIC_L4_VALIDATION:") == 1
    assert cell11.count("if CFG.is_rerun():") == 1
    assert "'TOTAL_RUN_SECONDS': 1500" in cell11
    assert "'TIMEOUT_SAFETY_SECONDS': 120" in cell11
    assert "'MAX_SECONDS_PER_KEY': 420" in cell11
    assert "VALIDATION_TOTAL_SECONDS" in cell11
    assert "if not CFG.is_rerun() and not PUBLIC_L4_VALIDATION:" in cell12
    assert "if CFG.is_rerun() or PUBLIC_L4_VALIDATION:" in cell13
    assert "if CFG.is_rerun() or PUBLIC_L4_VALIDATION:" in cell15
    assert "if CFG.is_rerun() or PUBLIC_L4_VALIDATION:" in cell16

    metadata = constants["METADATA"]
    assert metadata["hidden_submission_candidate"] is False
    assert metadata["l4_bounded_validation"] is True
    assert metadata["l4_validation_panel"] == builder.PANEL_IDS
    assert metadata["l4_validation_primary_seconds"] == builder.NVARC_TOTAL_SECONDS
    assert metadata["l4_validation_clock_seconds"] == builder.VALIDATION_TOTAL_SECONDS
    assert metadata["pip_install_no_compile"] is True
    assert metadata["l4_validation_requires_opencode"] is True
    assert metadata["l4_validation_score_claim"] is False
    assert metadata["l4_validation_preserves_raw_nvarc_receipt"] is True
    assert metadata["opencode_rescue_timeout_seconds"] == 180
    assert metadata["opencode_rescue_max_steps"] == 3
    assert '"--no-write-rescue-timeout", "180"' in runtime
    assert '"--no-write-rescue-max-steps", "3"' in runtime
    assert metadata["l4_validation_flash_attention_bottom_right_causal"] is True
    assert metadata["l4_validation_flash_attention_shim_copies_compared"] is True
    assert metadata["l4_validation_flash_attention_all_false_rows_checked"] is True
    assert metadata["l4_validation_flash_attention_canary"].endswith(
        "nvarc_flash_attention_fallback_canary.json"
    )
    assert "nvarc_primary_submission_original.json" in source(notebook, 15)
    assert "nvarc_validation_forced_holes.json" in source(notebook, 15)
    assert builder.FORCED_HOLE_PLAN["one_slot"]["task_id"] == "981571dc"
    assert builder.FORCED_HOLE_PLAN["both_slots"]["task_id"] == "0934a4d8"
    assert "and value != [[0]]" in source(notebook, 15)
    assert "forced one-slot canary did not retain a real NVARC candidate" in source(notebook, 15)
    assert "nvarc_primary_original" in runtime
    assert "forced-hole validation lost the raw NVARC primary artifact" in runtime
    assert "if not HIDDEN_RERUN and not PUBLIC_L4_VALIDATION:" in runtime
    assert "36a08778" in source(notebook, 15)
    assert "sibling_test_indices" in source(notebook, 15) or "sibling" in source(notebook, 15)
    assert "sibling_test_1_sha256" in source(notebook, 15)
    assert "mutated the sibling NVARC row" in source(notebook, 15)
    assert "allowed_panel_ids" in runtime
    assert "required_forced_hole_ids" in runtime
    assert runtime.count("if remaining() < VALIDATION_MIN_RESIDUAL_SECONDS:") == 2
    assert "if remaining() < 4200:" not in runtime
    assert '"--no-index", "--no-deps", "--no-compile"' in runtime
    assert "unchanged_publication_cache" in runtime
    assert "completed prediction removed or changed" in runtime
    assert "def proot_bridge_cpu_probe(bundle):" in runtime
    assert runtime.count("\n        proot_bridge_cpu_probe(bundle)\n") == 1
    assert runtime.index("\n        proot_cpu_probe(bundle)\n") < runtime.index(
        "\n        proot_bridge_cpu_probe(bundle)\n"
    ) < runtime.index("\n        model_root, site, runtime = prepare_assets()\n")
    assert constants["METADATA"]["proot_bridge_cpu_probe_donor"] == (
        "notebooks/arc2026-opencode-public2h-c16-bounded-20260919.ipynb"
    )
    donor_probe = builder.quick._donor_function_source("proot_bridge_cpu_probe")
    bridge_header = (
        "def proot_bridge_cpu_probe(bundle):\n"
        '    """Exercise the real PRoot child -> TCP bridge -> Unix relay path before GPU startup."""\n'
    )
    assert donor_probe.replace(
        bridge_header, bridge_header + "    _activate_solver_package(bundle)\n", 1
    ) in runtime

    cell14 = source(notebook, 14)
    embedded, _ = builder.base._literal_assignment(cell14, "embedded")
    expected_modules, _ = builder.base._literal_assignment(cell14, "expected")
    audited_module = builder.quick.AUDITED_ENSEMBLE_SOURCE.read_text()
    assert embedded["src/modules/nvarc_opencode_ensemble.py"] == audited_module
    assert expected_modules["src/modules/nvarc_opencode_ensemble.py"] == __import__(
        "hashlib"
    ).sha256(audited_module.encode()).hexdigest()
    assert embedded["src/modules/arc_tools.py"] == (
        builder.base._literal_assignment(
            builder.base._text(builder.quick.bounded.build_notebook()["cells"][14]),
            "embedded",
        )[0]["src/modules/arc_tools.py"]
    )

    # The packed runtime must carry the current selective overlay.  This is
    # the build boundary that prevents a future refactor from silently
    # returning to the incompatible historical patch against checked-in
    # sources.
    files, _ = builder.quick._unpack_bundle(constants["BUNDLE_B64"])
    current_runner = (ROOT / builder.quick.runtime_overlay.RUNNER_NAME).read_text()
    packed_runner = files[builder.quick.runtime_overlay.RUNNER_NAME].decode()
    for function_name in ("_evaluate_job", "_bounded_worker_args"):
        assert _top_level_function(packed_runner, function_name) == _top_level_function(
            current_runner, function_name
        )
    assert files[builder.quick.runtime_overlay.ENSEMBLE_NAME] == (
        ROOT / builder.quick.runtime_overlay.ENSEMBLE_NAME
    ).read_bytes()
    assert builder.quick.runtime_overlay.DEADLINE_NAME in files
    assert b"scheduler_stop_unix" in files[builder.quick.runtime_overlay.RUNNER_NAME]
    assert b"stage_remaining_seconds" in files[builder.quick.runtime_overlay.EVALUATOR_NAME]
    sha_lines = files["SHA256SUMS"].decode().splitlines()
    assert all(
        f"{__import__('hashlib').sha256(files[name]).hexdigest()}  {name}" in sha_lines
        for name in files
        if name != "SHA256SUMS"
    )


def test_bounded_validation_notebook_and_kernel_metadata_are_parseable_and_reproducible():
    notebook = builder.build_notebook()
    nbformat.validate(nbformat.from_dict(notebook))
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        text = source(notebook, index)
        if text.startswith("%%writefile "):
            text = text.split("\n", 1)[1]
        ast.parse(text, filename=f"cell-{index}")

    subprocess.run([sys.executable, str(Path(builder.__file__))], check=True)
    assert json.loads(builder.OUTPUT.read_text()) == builder.build_notebook()
    metadata = json.loads((builder.DIST / "kernel-metadata.json").read_text())
    assert metadata["id"] == builder.SLUG
    assert metadata["id"] == "jcole75/nvarc-opencode-l4-audit-20260922"
    assert metadata["title"] == "NVARC OpenCode L4 Audit 20260922"
    assert metadata["machine_shape"] == "NvidiaL4"
    assert metadata["docker_image"].endswith(
        "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
    )
    assert "sorokin/pip-install-unsloth-flash-patch" in metadata["kernel_sources"]
    assert metadata["model_sources"] == [
        "jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1"
    ]
    receipt = json.loads((builder.DIST / "BUILD_RECEIPT.json").read_text())
    assert receipt["hidden_submission_candidate"] is False
    assert receipt["panel_ids"] == builder.PANEL_IDS
    assert receipt["pip_install_no_compile"] is True


def test_raw_primary_receipt_binds_handoff_root_when_work_differs(tmp_path):
    """Execute the generated path helper with distinct handoff and WORK roots."""
    runtime = source(builder.build_notebook(), 17)
    helper = _top_level_function(runtime, "_canonical_raw_primary_path")
    handoff_root = tmp_path / "kaggle-working"
    run_work = handoff_root / builder.RUN_ID
    handoff_root.mkdir()
    run_work.mkdir()
    namespace = {"ROOT_SUBMISSION": handoff_root / "submission.json"}
    exec(compile(helper, "canonical_raw_primary_path", "exec"), namespace)
    raw_path = namespace["_canonical_raw_primary_path"]()
    assert raw_path == handoff_root / "nvarc_primary_submission_original.json"
    assert raw_path != run_work / "nvarc_primary_submission_original.json"
    assert "original_primary_path = _canonical_raw_primary_path()" in runtime
    assert '"path": str(original_primary_path)' in runtime


def test_validation_handoff_executes_with_full_challenges_but_panel_scoped_jobs(tmp_path, monkeypatch):
    """The strict receipt check must accept four selected jobs among all tasks."""
    notebook = builder.build_notebook()
    handoff = source(notebook, 16).replace(
        'Path("/kaggle/working")', f"Path({str(tmp_path)!r})"
    )
    task_ids = ["selected", "unselected_a", "unselected_b"]
    challenges = {task_id: {"test": [{"input": [[1]]}]} for task_id in task_ids}
    challenge_path = tmp_path / "challenges.json"
    challenge_path.write_text(json.dumps(challenges))
    submission = {
        task_id: [{"attempt_1": [[1]], "attempt_2": [[2]]}]
        for task_id in task_ids
    }
    submission_bytes = (json.dumps(submission) + "\n").encode()
    (tmp_path / "nvarc_primary_submission_original.json").write_bytes(submission_bytes)
    (tmp_path / "submission.json").write_bytes(submission_bytes)
    (tmp_path / "nvarc_submission.json").write_bytes(submission_bytes)
    (tmp_path / "nvarc_primary_process_receipt.json").write_text(
        json.dumps(
            {
                "status": "success",
                "process_returncode": 0,
                "starter_returncode": 0,
                "usable_nonzero_grid_count": 3,
                "submission_sha256": __import__("hashlib").sha256(submission_bytes).hexdigest(),
            }
        )
    )
    slot_row = {
        "kept": [],
        "empty": ["attempt_1", "attempt_2"],
        "attempt_1": {"keep": False},
        "attempt_2": {"keep": False},
    }
    (tmp_path / "nvarc_slot_report.json").write_text(
        json.dumps({"slots": {task_id: [dict(slot_row)] for task_id in task_ids}})
    )
    (tmp_path / "opencode_fallback_plan.json").write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "task_id": "selected",
                        "all_test_indices": [0],
                    }
                ]
            }
        )
    )
    settings = types.ModuleType("settings")
    settings.is_rerun = lambda: False
    settings.challenges_path = lambda: str(challenge_path)
    settings.EVAL_ONLY_KEYS = ["selected"]
    monkeypatch.setitem(sys.modules, "settings", settings)
    exec(compile(handoff, "validation_handoff", "exec"), {"PUBLIC_L4_VALIDATION": True})
