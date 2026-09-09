from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import create_opencode_qwen38_standalone_v24_visiblecap_notebook as v24  # noqa: E402
import create_opencode_qwen38_standalone_v23_coverage_notebook as v23  # noqa: E402


def _source(notebook: dict, index: int) -> str:
    value = notebook["cells"][index]["source"]
    return "".join(value) if isinstance(value, list) else str(value)


def _embedded_files(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "embedded" for target in node.targets)
    )
    value = ast.literal_eval(assignment.value)
    assert isinstance(value, dict)
    return value


def _definition_segments(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    result: dict[str, str] = {}
    for node in tree.body:
        name: str | None = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
        if name in v24.EMBEDDED_RUNNER_DEFINITIONS:
            result[name] = ast.get_source_segment(source, node) or ""
    return result


def _execute_emitted_permissions(runner_source: str) -> dict[str, object]:
    tree = ast.parse(runner_source)
    selected: list[ast.stmt] = []
    for node in tree.body:
        name = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in v24.EMBEDDED_RUNNER_DEFINITIONS:
            selected.append(node)
    assert len(selected) == 2
    namespace: dict[str, object] = {"json": json, "Path": Path}
    exec(compile(ast.Module(body=selected, type_ignores=[]), "<embedded-runner-guard>", "exec"), namespace)
    return namespace


def _emitted_budget_values(
    *,
    remaining_seconds: int,
    final_buffer_seconds: int,
    configured_stage_timeout: int,
    configured_retry_reserve: int,
) -> dict[str, int]:
    """Execute the scheduler assignments emitted into the notebook cell."""
    runtime = _source(v24.build_notebook(), 4)
    tree = ast.parse(runtime)
    names = {
        "first_pass_internal_buffer",
        "configured_stage_timeout",
        "available_first_pass_seconds",
        "minimum_first_pass_seconds",
        "configured_retry_reserve",
        "retry_reserve_seconds",
        "first_pass_process_timeout",
        "first_pass_deadline_seconds",
    }
    selected: list[ast.stmt] | None = None
    for statement in tree.body:
        if not isinstance(statement, ast.If):
            continue
        started = False
        candidate: list[ast.stmt] = []
        for nested in statement.body:
            assigned = {
                target.id
                for target in getattr(nested, "targets", [])
                if isinstance(target, ast.Name)
            }
            if not started and "first_pass_internal_buffer" in assigned:
                started = True
            if not started:
                continue
            if (
                isinstance(nested, ast.Expr)
                and isinstance(nested.value, ast.Call)
                and isinstance(nested.value.func, ast.Name)
                and nested.value.func.id == "print"
            ):
                break
            candidate.append(nested)
        candidate_names = {
            target.id
            for nested in candidate
            for target in getattr(nested, "targets", [])
            if isinstance(target, ast.Name)
        }
        if names <= candidate_names:
            selected = candidate
            break
    assert selected is not None
    namespace: dict[str, object] = {
        "remaining_seconds": remaining_seconds,
        "final_buffer_seconds": final_buffer_seconds,
        "CFG": SimpleNamespace(
            ENSEMBLE_OPENCODE_STAGE_TIMEOUT=configured_stage_timeout,
            ENSEMBLE_OPENCODE_RETRY_RESERVE_SECONDS=configured_retry_reserve,
        ),
    }
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, "<emitted-retry-budget>", "exec"), namespace)
    result_names = {
        "available_first_pass_seconds",
        "minimum_first_pass_seconds",
        "retry_reserve_seconds",
        "first_pass_process_timeout",
        "first_pass_deadline_seconds",
    }
    return {name: int(namespace[name]) for name in result_names}


@pytest.mark.parametrize(
    ("remaining_seconds", "final_buffer_seconds", "expected"),
    [
        (
            1242,
            120,
            {
                "available_first_pass_seconds": 1062,
                "minimum_first_pass_seconds": 1062,
                "retry_reserve_seconds": 0,
                "first_pass_process_timeout": 1062,
                "first_pass_deadline_seconds": 1122,
            },
        ),
        (
            42942,
            600,
            {
                "available_first_pass_seconds": 42282,
                "minimum_first_pass_seconds": 1200,
                "retry_reserve_seconds": 3600,
                "first_pass_process_timeout": 38682,
                "first_pass_deadline_seconds": 38742,
            },
        ),
        (
            4980,
            120,
            {
                "available_first_pass_seconds": 4800,
                "minimum_first_pass_seconds": 1200,
                "retry_reserve_seconds": 3600,
                "first_pass_process_timeout": 1200,
                "first_pass_deadline_seconds": 1260,
            },
        ),
        (
            4979,
            120,
            {
                "available_first_pass_seconds": 4799,
                "minimum_first_pass_seconds": 1200,
                "retry_reserve_seconds": 3599,
                "first_pass_process_timeout": 1200,
                "first_pass_deadline_seconds": 1260,
            },
        ),
    ],
)
def test_emitted_budget_handles_visible_hidden_and_reserve_boundary(
    remaining_seconds: int,
    final_buffer_seconds: int,
    expected: dict[str, int],
) -> None:
    observed = _emitted_budget_values(
        remaining_seconds=remaining_seconds,
        final_buffer_seconds=final_buffer_seconds,
        configured_stage_timeout=1200,
        configured_retry_reserve=3600,
    )
    assert observed == {
        "available_first_pass_seconds": expected["available_first_pass_seconds"],
        "minimum_first_pass_seconds": expected["minimum_first_pass_seconds"],
        "retry_reserve_seconds": expected["retry_reserve_seconds"],
        "first_pass_process_timeout": expected["first_pass_process_timeout"],
        "first_pass_deadline_seconds": expected["first_pass_deadline_seconds"],
    }


def test_v24_runtime_embeds_fit_to_budget_policy_and_metadata() -> None:
    notebook = v24.build_notebook()
    runtime = _source(notebook, 4)

    ast.parse(runtime)
    assert "available_first_pass_seconds = max(" in runtime
    assert "retry_reserve_seconds = min(" in runtime
    assert "fallback_timeout_seconds - retry_reserve_seconds" not in runtime
    assert "'OpenCode retry budget:'" in runtime
    metadata = notebook["metadata"]["arc2026_v24_visible_cap"]
    assert metadata["retry_budget_policy"] == "fit-reserve-after-stage-v1"
    assert metadata["retry_budget_internal_buffer_seconds"] == 60
    assert metadata["embedded_runner_patch"] == {
        "path": v24.EMBEDDED_RUNNER_PATH,
        "definitions": list(v24.EMBEDDED_RUNNER_DEFINITIONS),
        "policy": "surgical-ast-definition-splice-v2-proot-read-deny-edit-allow",
        "probe_receipt": "eval_out/opencode_proot_native_tools_probe_20260907.json",
        "validated_contract": "bash-read-existing-file-then-native-write-existing-file",
    }


def test_embedded_runner_changes_only_the_two_current_proot_definitions() -> None:
    historical_cell = _source(v23.build_notebook(), 2)
    candidate_cell = _source(v24.build_notebook(), 2)
    historical = _embedded_files(historical_cell)
    candidate = _embedded_files(candidate_cell)
    runner_path = v24.EMBEDDED_RUNNER_PATH
    assert tuple(historical) == tuple(candidate)
    for relative in historical:
        if relative != runner_path:
            assert candidate[relative] == historical[relative]

    historical_runner = historical[runner_path]
    candidate_runner = candidate[runner_path]
    expected_runner = v24._patch_embedded_runner(historical_runner)
    assert candidate_runner == expected_runner
    assert (
        v24._replace_embedded_file(candidate_cell, runner_path, historical_runner)
        == historical_cell
    )
    assert _definition_segments(candidate_runner) == {
        name: v24._definition_source(
            v24.CURRENT_RUNNER_PATH.read_text(encoding="utf-8"), name
        )
        for name in v24.EMBEDDED_RUNNER_DEFINITIONS
    }
    normalized = v24._replace_top_level_definitions(
        candidate_runner,
        {
            name: v24._definition_source(historical_runner, name)
            for name in v24.EMBEDDED_RUNNER_DEFINITIONS
        },
    )
    assert normalized == historical_runner


def test_embedded_proot_guard_matches_probe_validated_existing_file_write(tmp_path: Path) -> None:
    candidate = _embedded_files(_source(v24.build_notebook(), 2))
    namespace = _execute_emitted_permissions(candidate[v24.EMBEDDED_RUNNER_PATH])
    guard = namespace["enforce_proot_agent_permissions"]
    config_path = tmp_path / "opencode.json"
    config_path.write_text(
        json.dumps(
            {
                "permission": {
                    "*": "allow",
                    "bash": "allow",
                    "read": "allow",
                    "edit": "allow",
                    "external_directory": "allow",
                    "webfetch": "allow",
                    "websearch": "allow",
                }
            }
        )
    )

    assert guard(tmp_path, allow_hardened_shell=True) is True
    allowed = json.loads(config_path.read_text())["permission"]
    assert allowed["bash"] == "allow"
    assert allowed["read"] == "deny"
    assert allowed["edit"] == "allow"
    assert allowed["external_directory"] == "deny"

    receipt = json.loads(v24.PROBE_RECEIPT_PATH.read_text(encoding="utf-8"))
    probe = receipt["probe"]
    assert receipt["artifacts"]["opencode"]["version"]["stdout"] == "1.18.21"
    assert probe["tool_sequence"] == ["bash", "write"]
    assert probe["permission_after"]["read"] == "deny"
    assert probe["permission_after"]["edit"] == "allow"
    assert probe["validation"]["native_write_replaced_existing_file"] is True
    assert probe["validation"]["native_write_did_not_require_native_read"] is True


def test_checked_in_v24_notebook_matches_builder_and_preserves_clock_policy() -> None:
    notebook = v24.build_notebook()
    settings = _source(notebook, 1)
    assert "VISIBLE_RUN_SECONDS = 25 * 60" in settings
    assert "TOTAL_RUN_SECONDS = 12 * 3600 if _VISIBLE_SETTINGS_RERUN else VISIBLE_RUN_SECONDS" in settings
    assert "FINAL_BUFFER_SECONDS = 10 * 60 if _VISIBLE_SETTINGS_RERUN else 2 * 60" in settings

    checked_in = json.loads(v24.OUTPUT.read_text())
    assert checked_in == notebook
