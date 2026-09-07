from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import create_opencode_qwen38_standalone_v20_recovery_notebook as v20  # noqa: E402
import create_opencode_qwen38_standalone_v23_coverage_notebook as v23  # noqa: E402


def _source(notebook: dict, index: int) -> str:
    value = notebook["cells"][index]["source"]
    return "".join(value) if isinstance(value, list) else str(value)


def _settings_assignments(source: str) -> dict[str, str]:
    lines = source.splitlines(keepends=True)
    assert lines[0].strip() == "%%writefile settings.py"
    tree = ast.parse("".join(lines[1:]))
    result: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    result[target.id] = ast.unparse(node.value)
    return result


def test_v23_changes_only_the_preregistered_settings_and_intro() -> None:
    base = v20.build_notebook()
    candidate = v23.build_notebook()
    assert len(base["cells"]) == len(candidate["cells"]) == 5
    assert candidate["cells"][2]["source"] == base["cells"][2]["source"]
    assert candidate["cells"][3]["source"] == base["cells"][3]["source"]
    assert candidate["cells"][4]["source"] != base["cells"][4]["source"]

    base_values = _settings_assignments(_source(base, 1))
    candidate_values = _settings_assignments(_source(candidate, 1))
    assert set(candidate_values) - set(base_values) == {
        "ENSEMBLE_OPENCODE_RETRY_STAGE_TIMEOUT",
        "ENSEMBLE_OPENCODE_RETRY_RESERVE_SECONDS",
    }
    changed = {
        key
        for key in base_values
        if base_values[key] != candidate_values[key]
    }
    assert changed == set(v23.POLICY_DELTA) - {
        "ENSEMBLE_OPENCODE_RETRY_STAGE_TIMEOUT",
        "ENSEMBLE_OPENCODE_RETRY_RESERVE_SECONDS",
    }


def test_v23_effective_coverage_policy_is_exact() -> None:
    settings = _source(v23.build_notebook(), 1)
    values = _settings_assignments(settings)
    assert values["ENSEMBLE_OPENCODE_SERVER_COUNT"] == "4"
    assert values["ENSEMBLE_OPENCODE_CONCURRENCY"] == "4"
    assert values["ENSEMBLE_OPENCODE_SERVER_PARALLEL"] == "1"
    assert values["ENSEMBLE_OPENCODE_CONTEXT_SIZE"] == "65536"
    assert values["ENSEMBLE_OPENCODE_OUTPUT_LIMIT"] == "32768"
    assert values["ENSEMBLE_OPENCODE_VARIANT"] == "'xhigh'"
    assert values["ENSEMBLE_OPENCODE_JOB_ORDER"] == "'visible-sjf'"
    assert values["ENSEMBLE_OPENCODE_STAGE_TIMEOUT"] == "1200"
    assert values["ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT"] == "1"
    assert values["ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET"] == "0"
    assert values["ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING"] == "False"
    assert values["ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT"] == "1"
    assert values["ENSEMBLE_OPENCODE_RETRY_STAGE_TIMEOUT"] == "1800"
    assert values["ENSEMBLE_OPENCODE_RETRY_RESERVE_SECONDS"] == "3600"
    assert values["EVAL_ONLY_KEYS"] == "['16de56c4', '221dfab4', '247ef758', '4a21e3da']"
    assert values["CHECKPOINT_AFTER_EVERY_COMPLETED_ITEM"] == "True"


def test_v23_retains_standard_solver_and_has_no_shortcut_policy() -> None:
    notebook = v23.build_notebook()
    settings = _source(notebook, 1)
    runtime = _source(notebook, 4)
    combined = settings + runtime
    assert "ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST = False" in settings
    assert "ENSEMBLE_OPENCODE_SOLVER_USE_PRECOMMIT_REASONING = False" in settings
    for marker in (
        "SINGLE_CODE_ONLY",
        "single-code-only",
        "CODE_ONLY_PHASE2",
        "code-only-phase2",
        "STOP_ON_TRAINING_PASS",
        "stop-on-training-pass",
        "PROMPT_ONLY_TEST_INPUTS",
        "prompt-only-test-inputs",
        "--adaptive",
    ):
        assert marker not in combined
    assert '"--opencode-variant", requested_reasoning_effort' in runtime
    assert "atomic_write_json(output_path, merged)" in _source(notebook, 2)
    assert '_drop_cli_pair("--slot-report")' in runtime
    assert '_drop_cli_pair("--nvarc-output-dir")' in runtime
    assert '_set_cli_value("--nvarc-submission", working / "submission.json")' in runtime
    assert '"empty_placeholder_invalid_or_query_input_copy_only"' in runtime
    assert 'working / "opencode_retry_records.json"' in runtime
    assert "retry_process.wait(timeout=retry_timeout_seconds + 30)" in runtime


def test_v23_plan_capacity_and_push_gate_are_fail_closed() -> None:
    plan = json.loads(v23.PLAN.read_text())
    assert plan["status"] == "prepared_not_pushed_pending_actual_l4_quality_gate"
    capacity = plan["capacity_projection"]
    assert capacity["theoretical_worst_case_task_capacity"] >= capacity["target_hidden_task_count"]
    assert capacity["headroom_tasks_before_setup_overhead"] == 8
    assert set(plan["push_gate"]) == {
        "confirm_no_precommit",
        "maximum_confirm_task_worker_seconds_ratio",
        "dev_no_precommit",
        "maximum_dev_official_and_strict_point_loss_for_speed_path",
        "minimum_dev_fully_solved_tasks_per_hour_ratio_for_speed_path",
        "reliability",
        "actual_l4_quality",
        "remote_validation",
    }
    assert plan["push_gate"]["maximum_confirm_task_worker_seconds_ratio"] == 0.85
    assert (
        plan["push_gate"][
            "minimum_dev_fully_solved_tasks_per_hour_ratio_for_speed_path"
        ]
        == 1.1
    )
    metadata = v23.build_notebook()["metadata"]["arc2026_v23_coverage"]
    assert metadata["push_status"] == "not_pushed_pending_actual_l4_quality_gate"
    assert metadata["visible_actual_l4_gate_task_ids"] == [
        "16de56c4",
        "221dfab4",
        "247ef758",
        "4a21e3da",
    ]


def test_v23_intro_capacity_matches_preregistered_plan() -> None:
    plan = json.loads(v23.PLAN.read_text())
    capacity = plan["capacity_projection"]["theoretical_worst_case_task_capacity"]
    intro = _source(v23.build_notebook(), 0)
    assert f"capacity for {capacity} worst-case tasks" in intro
    assert "capacity for 141 worst-case tasks" not in intro


def test_v23_code_cells_parse_and_checked_in_notebook_matches() -> None:
    notebook = v23.build_notebook()
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if cell["cell_type"] != "code" or source.startswith("%%writefile"):
            continue
        ast.parse(source)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/create_opencode_qwen38_standalone_v23_coverage_notebook.py")],
        check=True,
    )
    checked_in = json.loads(v23.OUTPUT_NOTEBOOK.read_text())
    assert checked_in == notebook
    assert v23.concatenated_source_sha256(checked_in) == v23.concatenated_source_sha256(notebook)
