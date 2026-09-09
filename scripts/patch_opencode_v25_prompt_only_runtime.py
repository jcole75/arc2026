"""Surgically backport the prompt-only query boundary to the frozen v25 runtime.

This is a declared Vast runtime change, not a replacement with the current
research harness. Query labels are never needed. Query inputs leave the model
workspace and reach host solver execution only through an explicit argument.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
import hashlib


HARNESS = "src/modules/opencode_arc_runner.py"
EVALUATOR = "scripts/eval_opencode_precommit_reconcile_arc2.py"


def replace_exact(source: str, old: str, new: str, count: int = 1) -> str:
    actual = source.count(old)
    if actual != count:
        raise ValueError(f"frozen runtime fragment drift: expected {count}, got {actual}: {old[:100]!r}")
    return source.replace(old, new)


def patch_function(source: str, name: str, patch: Callable[[str], str]) -> str:
    tree = ast.parse(source)
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(nodes) != 1:
        raise ValueError(f"expected one function {name}")
    node = nodes[0]
    lines = source.splitlines(keepends=True)
    old = "".join(lines[node.lineno - 1 : node.end_lineno])
    new = patch(old)
    ast.parse(new)
    return "".join(lines[: node.lineno - 1]) + new + "".join(lines[node.end_lineno :])


def _seed(source: str) -> str:
    source = replace_exact(source, '        "test_inputs": [pair.get("input") for pair in task.get("test", [])],\n', "")
    return replace_exact(
        source,
        "+ build_task_user_prompt(task)",
        '+ build_task_user_prompt({"train": task.get("train", []), "test": []})',
    )


def _audit(source: str) -> str:
    source = replace_exact(source, '        "test_inputs": [pair.get("input") for pair in task.get("test", [])],\n', "")
    return replace_exact(
        source,
        '        "label_free_test_projection": True,',
        '        "label_free_test_projection": True,\n'
        '        "agent_workspace_test_inputs_present": False,\n'
        '        "test_input_contract": "model_prompt_only_host_execution",',
    )


def _execute(source: str) -> str:
    source = replace_exact(
        source,
        "    host_fixture: dict[str, Any] | None = None,\n",
        "    host_fixture: dict[str, Any] | None = None,\n    test_inputs: list[Any],\n",
    )
    source = replace_exact(
        source,
        "    runner = (\n",
        '    encoded_test_inputs = json.dumps(test_inputs, separators=(",", ":"))\n'
        '    input_loader = "test_inputs=json.loads(" + repr(encoded_test_inputs) + ")\\n"\n'
        '    runner = (\n',
    )
    source = replace_exact(
        source,
        '        "data=json.loads(Path(\'arc_data.json\').read_text())\\n"\n        "values=[]\\n"',
        '        + input_loader\n        + "values=[]\\n"',
    )
    source = replace_exact(source, "enumerate(data['test_inputs'])", "enumerate(test_inputs)")
    return replace_exact(
        source,
        '    expected_count = len(json.loads((scratch_dir / "arc_data.json").read_text())["test_inputs"])',
        "    expected_count = len(test_inputs)",
    )


def _evaluate(source: str) -> str:
    # These task functions contain no other host_fixture call-site argument.
    calls = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "execute_task_solver"
    ]
    if not calls:
        raise ValueError("task evaluator has no host solver calls")
    source = replace_exact(
        source,
        "        host_fixture=host_fixture,\n",
        '        host_fixture=host_fixture,\n        test_inputs=[pair["input"] for pair in task.get("test", [])],\n',
        count=len(calls),
    )
    source = replace_exact(
        source,
        "    solver_stage = run_stage(\n",
        '    solver_prompt_used += (\n'
        '        "\\n\\nQuery inputs below are visible in this prompt only. "\n'
        '        "Use the training verifier; the host applies the final solver to queries.\\n\\n"\n'
        '        + harness.build_task_user_prompt(task)\n'
        '    )\n'
        '    solver_stage = run_stage(\n',
    )
    return source


def patch_embedded_sources(sources: dict[str, str]) -> tuple[dict[str, str], dict]:
    patched = dict(sources)
    patched[HARNESS] = patch_function(patched[HARNESS], "seed_task_code_workspace", _seed)
    for name, patch in (
        ("audit_seeded_workspace", _audit),
        ("execute_task_solver", _execute),
        ("evaluate_code_only_task", _evaluate),
        ("evaluate_task", _evaluate),
    ):
        patched[EVALUATOR] = patch_function(patched[EVALUATOR], name, patch)
    for source in patched.values():
        compile(source, "<patched-v25-runtime>", "exec")
    receipt = {
        "contract": "v25-vast-prompt-only-query-inputs-v1",
        "unconditional_bundle_contract": True,
        "query_inputs_in_initial_solver_prompt": True,
        "query_inputs_in_seeded_workspace": False,
        "query_outputs_in_generation": False,
        "host_query_execution_uses_explicit_inputs": True,
        "modern_harness_replacement": False,
        "changed_files": {
            name: {
                "before_sha256": hashlib.sha256(sources[name].encode()).hexdigest(),
                "after_sha256": hashlib.sha256(patched[name].encode()).hexdigest(),
            }
            for name in (HARNESS, EVALUATOR)
        },
    }
    return patched, receipt
