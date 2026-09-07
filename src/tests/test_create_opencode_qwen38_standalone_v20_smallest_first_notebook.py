from __future__ import annotations

import ast
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import create_opencode_qwen38_standalone_v20_recovery_notebook as v20  # noqa: E402
import create_opencode_qwen38_standalone_v20_smallest_first_notebook as builder  # noqa: E402


def _source(notebook: dict, index: int) -> str:
    value = notebook["cells"][index]["source"]
    return "".join(value) if isinstance(value, list) else str(value)


def test_smallest_first_preserves_serving_topology_and_updates_solver_policy() -> None:
    baseline = v20.build_notebook()
    candidate = builder.build_notebook()
    settings = _source(candidate, 1)
    assert 'ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"' in settings
    assert "ENSEMBLE_OPENCODE_SERVER_COUNT = 4" in settings
    assert "ENSEMBLE_OPENCODE_SERVER_PARALLEL = 1" in settings
    assert "ENSEMBLE_OPENCODE_CONTEXT_SIZE = 65536" in settings
    assert "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 32768" in settings
    assert "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 1200" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 1" in settings
    assert "ENSEMBLE_OPENCODE_MAX_UNMODIFIED_SOLVER_STEPS = 6" in settings
    assert "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_TIMEOUT = 600" in settings
    assert "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_MAX_STEPS = 8" in settings
    assert "ENSEMBLE_OPENCODE_DETAILED_TRAINING_FEEDBACK = True" in settings
    assert "ENSEMBLE_OPENCODE_STOP_ON_TRAINING_PASS = False" in settings
    assert "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = True" in settings
    assert "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = True" in settings
    assert "ENSEMBLE_OPENCODE_PROMPT_ONLY_TEST_INPUTS = True" in settings
    assert 'EVAL_ONLY_KEYS = ["78332cb0", "d35bdbdc"]' in settings
    assert 'ENSEMBLE_OPENCODE_SERVER_COUNT = 4' in _source(baseline, 1)


def test_embedded_runtime_matches_checked_in_sources() -> None:
    source = _source(builder.build_notebook(), 2)
    tree = ast.parse(source)
    assignment = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "embedded" for target in node.targets)
    )
    embedded = ast.literal_eval(assignment.value)
    assert tuple(embedded) == builder.CURRENT_RUNTIME_FILES
    for relative, content in embedded.items():
        assert content == (ROOT / relative).read_text(encoding="utf-8")


def test_smallest_first_queue_is_label_free_and_runtime_is_fail_closed() -> None:
    notebook = builder.build_notebook()
    bootstrap = _source(notebook, 3)
    runtime = _source(notebook, 4)
    assert "visible_task_cost" in bootstrap
    assert '"smallest_first_queue": smallest_first_queue' in bootstrap
    assert 'allowed = None if CFG.is_rerun() else CFG.EVAL_ONLY_KEYS' in bootstrap
    assert '"--job-order", str(getattr(CFG, "ENSEMBLE_OPENCODE_JOB_ORDER"' in runtime
    assert 'if job_order != "visible-sjf"' in runtime
    assert "'--max-unmodified-solver-steps'" in runtime
    assert "'--no-write-rescue-timeout'" in runtime
    assert "command.append('--detailed-training-feedback')" in runtime
    assert "command.append('--single-code-only')" in runtime
    assert "command.append('--code-only-phase2-prompt')" in runtime
    assert "command.append('--prompt-only-test-inputs')" in runtime
    assert "test output" not in bootstrap.lower()


def test_smallest_first_notebook_parses_and_matches_generated_artifact() -> None:
    notebook = builder.build_notebook()
    for index, cell in enumerate(notebook["cells"]):
        source = _source(notebook, index)
        if cell["cell_type"] != "code" or source.startswith("%%writefile"):
            continue
        ast.parse(source)
    checked_in = json.loads(builder.OUTPUT_NOTEBOOK.read_text(encoding="utf-8"))
    assert checked_in == notebook


def test_smallest_first_source_receipt_pins_scored_version() -> None:
    assert builder.SOURCE_SUBMISSION == {
        "competition_submission_ref": 55829128,
        "kernel": "jcole75/opencode-qwen3-8-l4x4-standalone-v20-recovery",
        "script_version_id": 345487787,
        "public_score": "5.00",
        "status": "COMPLETE",
    }
