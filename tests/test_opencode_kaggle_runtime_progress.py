"""Exercise the actual generated notebook helper without launching its main cell."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace


def helper(run):
    source = Path(__file__).parents[1] / "scripts/create_opencode_kaggle_l4_solver3_diagnostic_20260909.py"
    spec = importlib.util.spec_from_file_location("kaggle_diagnostic_progress_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generated = module.source_cell("", "", "", {})
    # Compile the whole cell to detect source-template syntax errors, but execute
    # only the helper: no credentials, model loading, or task data are accessed.
    compile(generated, "generated_notebook", "exec")
    tree = ast.parse(generated)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "emit_runtime_progress")
    namespace = {
        "now": lambda: 120.0, "STARTED": 100.0, "os": os, "json": json,
        "subprocess": SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired),
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "helper", "exec"), namespace)
    return namespace["emit_runtime_progress"]


def test_progress_has_bounded_log_and_gpu_probe(tmp_path, capsys):
    calls = []
    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0, stdout="0, 97, 12000, 23034\n")
    emit = helper(run)
    log = tmp_path / "vllm_server.log"
    log.write_text("old-prefix" + "x" * 20000 + "latest-engine-status")
    result = emit("model_startup", SimpleNamespace(pid=42, poll=lambda: None), log, 200.0)
    assert len(result["server_log_tail"]) == 4000
    assert "old-prefix" not in result["server_log_tail"]
    assert result["server_log_tail"].endswith("latest-engine-status")
    assert result["phase_remaining_seconds"] == 80
    assert calls[0][1]["timeout"] == 2
    assert calls[0][0][0] == "nvidia-smi"
    line = capsys.readouterr().out
    assert json.loads(line.removeprefix("ARC_RUNTIME_PROGRESS ")) == result


def test_probe_failures_do_not_abort_solver(tmp_path):
    def timeout(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
    result = helper(timeout)("training", None, tmp_path / "missing.log", 110.0)
    assert result["phase_remaining_seconds"] == 0
    assert result["server_log_error"] == "FileNotFoundError"
    assert result["gpu_observation_error"] == "TimeoutExpired"
