from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from patch_opencode_v25_prompt_only_runtime import patch_embedded_sources  # noqa: E402
from prepare_opencode_qwen38_v25_vast_bundle import _notebook_embedded_sources  # noqa: E402


def test_actual_patched_runtime_keeps_queries_out_of_workspace_and_executes_host_side(tmp_path):
    patched, receipt = patch_embedded_sources(_notebook_embedded_sources())
    for relative, source in patched.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    for relative in ("src/__init__.py", "src/modules/__init__.py"):
        (tmp_path / relative).write_text("")
    probe = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "scripts"))
from src.modules import opencode_arc_runner as h
import eval_opencode_precommit_reconcile_arc2 as e
task = {"train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[7, 8]], "output": [[9, 9]]}]}
scratch = Path("scratch")
h.seed_task_code_workspace(task, scratch, base_url="http://127.0.0.1:1", model_id="cpu-probe")
data = json.loads((scratch / "arc_data.json").read_text())
assert set(data) == {"train"}, data
readme = (scratch / "README.md").read_text()
assert "78" not in readme and "99" not in readme, readme
prompt = h.build_task_user_prompt(task)
assert "78" in prompt and "99" not in prompt, prompt
audit = e.audit_seeded_workspace(task, scratch)
assert audit["agent_workspace_test_inputs_present"] is False
(scratch / "solver.py").write_text("def transform(grid):\n    return [[x + 1 for x in row] for row in grid]\n")
result = e.execute_task_solver(scratch, bwrap_bin="unused", sandbox=False, test_inputs=[[[7, 8]]])
assert result["training_ok"] is True, result
assert result["candidates"] == [[[8, 9]]], result
assert set(json.loads((scratch / "arc_data.json").read_text())) == {"train"}
print(json.dumps({"audit": audit, "result": result}))
"""
    result = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["result"]["candidates"] == [[[8, 9]]]
    assert receipt["modern_harness_replacement"] is False


def test_all_task_solver_calls_explicitly_pass_host_inputs_and_initial_prompt_has_queries():
    patched, _ = patch_embedded_sources(_notebook_embedded_sources())
    tree = ast.parse(patched["scripts/eval_opencode_precommit_reconcile_arc2.py"])
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "execute_task_solver"
    ]
    assert len(calls) == 6
    assert all("test_inputs" in {keyword.arg for keyword in node.keywords} for node in calls)
    for function in tree.body:
        if isinstance(function, ast.FunctionDef) and function.name in ("evaluate_task", "evaluate_code_only_task"):
            additions = [
                node
                for node in ast.walk(function)
                if isinstance(node, ast.AugAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "solver_prompt_used"
            ]
            assert len(additions) == 1
            assert "harness.build_task_user_prompt(task)" in ast.unparse(additions[0])
