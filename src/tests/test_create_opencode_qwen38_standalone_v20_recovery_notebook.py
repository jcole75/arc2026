from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import create_opencode_qwen38_standalone_v20_recovery_notebook as builder  # noqa: E402


def _source(notebook: dict, index: int) -> str:
    value = notebook["cells"][index]["source"]
    return "".join(value) if isinstance(value, list) else str(value)


def _baseline() -> dict:
    raw = subprocess.check_output(
        ["git", "show", f"{builder.BASELINE_COMMIT}:{builder.BASELINE_NOTEBOOK_PATH}"],
        cwd=ROOT,
    )
    assert hashlib.sha256(raw).hexdigest() == builder.BASELINE_NOTEBOOK_SHA256
    return json.loads(raw)


def _settings_ast(source: str) -> ast.Module:
    lines = source.splitlines(keepends=True)
    assert lines and lines[0].strip() == "%%writefile settings.py"
    return ast.parse("".join(lines[1:]))


def _module_assignments(source: str) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for node in _settings_ast(source).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignments[target.id] = ast.unparse(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assignments[node.target.id] = ast.unparse(node.value)
    return assignments


def _embedded_files(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "embedded"
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            assert isinstance(value, dict)
            return value
    raise AssertionError("embedded file map missing")


def test_v20_recovery_derives_from_immutable_baseline_and_preserves_embedded_runtime() -> None:
    baseline = _baseline()
    candidate = builder.build_notebook()

    # The cell carrying all embedded source is byte-for-byte the historical
    # artifact. This prevents a moving source file from changing the solver.
    assert candidate["cells"][2] == baseline["cells"][2]
    base_embedded = _embedded_files(_source(baseline, 2))
    candidate_embedded = _embedded_files(_source(candidate, 2))
    assert candidate_embedded == base_embedded
    fallback = candidate_embedded["scripts/run_nvarc_opencode_fallback.py"]
    assert fallback.count("atomic_write_json(output_path, merged)") == 1
    assert fallback.count("publish_progress(") >= 3


def test_v20_recovery_keeps_every_baseline_effective_setting_and_allows_only_declared_additions() -> None:
    baseline_settings = _module_assignments(_source(_baseline(), 1))
    candidate_settings = _module_assignments(_source(builder.build_notebook(), 1))

    # Every baseline top-level setting must remain present and identical.
    for name, value in baseline_settings.items():
        assert candidate_settings.get(name) == value, name

    allowed_additions = {
        "V20_BASELINE_GIT_COMMIT",
        "V20_BASELINE_NOTEBOOK_SHA256",
        "V20_BASELINE_TOPOLOGY",
        "CORRECTION_PROFILE",
        "ENSEMBLE_FINAL_BUFFER_SECONDS",
        "ENSEMBLE_OPENCODE_VARIANT",
        "ENSEMBLE_OPENCODE_SERVER_REASONING_EFFORT",
        "CHECKPOINT_AFTER_EVERY_COMPLETED_ITEM",
        "STARTUP_FAILURE_POLICY",
        "KAGGLE_IS_COMPETITION_RERUN_RAW",
        "KAGGLE_IS_COMPETITION_RERUN",
    }
    assert set(candidate_settings) - set(baseline_settings) <= allowed_additions
    assert candidate_settings["ENSEMBLE_FINAL_BUFFER_SECONDS"] == "FINAL_BUFFER_SECONDS"
    assert candidate_settings["ENSEMBLE_OPENCODE_VARIANT"] == "'xhigh'"
    assert (
        candidate_settings["ENSEMBLE_OPENCODE_SERVER_REASONING_EFFORT"]
        == "ENSEMBLE_OPENCODE_VARIANT"
    )
    assert candidate_settings["CHECKPOINT_AFTER_EVERY_COMPLETED_ITEM"] == "True"


def test_v20_recovery_command_guard_rejects_solver_policy_or_topology_drift() -> None:
    baseline = _baseline()
    runtime = _source(builder.build_notebook(), 4)
    settings = _source(builder.build_notebook(), 1)

    # These are the effective v20 serving controls; only reasoning effort is
    # parameterized by the new consistency check.
    unchanged_runtime_markers = (
        '"--model", str(gguf), "--host", "127.0.0.1", "--port", str(port),',
        '"--alias", model_id, "--ctx-size",',
        '"--n-gpu-layers", "999", "--flash-attn", "on", "--cache-type-k",',
        '"--cache-type-v", str(getattr(CFG, "ENSEMBLE_OPENCODE_KV_CACHE_TYPE", "q8_0")),',
        '"--batch-size", str(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_BATCH_SIZE", 2048)),',
        '"--ubatch-size", str(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_UBATCH_SIZE", 512)),',
        '"--threads", "4", "--parallel",',
        '"--cont-batching", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",',
        '"--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",',
        '"--repeat-penalty", "1.0", "--presence-penalty", "0.0", "--offline", "--jinja",',
        '"--reasoning", "on", "--reasoning-format", "deepseek",',
        '"--reasoning-budget",',
        '"--no-reasoning-preserve",',
    )
    for marker in unchanged_runtime_markers:
        assert marker in runtime

    assert 'ENSEMBLE_OPENCODE_SERVER_PARALLEL = 1' in settings
    assert 'ENSEMBLE_OPENCODE_SERVER_BATCH_SIZE = 2048' in settings
    assert 'ENSEMBLE_OPENCODE_SERVER_UBATCH_SIZE = 512' in settings
    assert 'ENSEMBLE_OPENCODE_KV_CACHE_TYPE = "q8_0"' in settings
    assert "--reasoning-effort\", server_reasoning_effort" in runtime
    assert '"--opencode-variant", requested_reasoning_effort' in runtime

    # The candidate must never acquire knobs from the moving ensemble builder
    # or an unproven stop/short-cut policy.
    forbidden_drift = (
        "STOP_ON_TRAINING_PASS",
        "stop-on-training-pass",
        "PROMPT_ONLY_TEST_INPUTS",
        "prompt-only-test-inputs",
        "PROGRESSIVE_MULTIPLEX_ENDPOINTS",
        "progressive-multiplex-endpoints",
        "SINGLE_CODE_ONLY",
        "single-code-only",
        "CODE_ONLY_PHASE2",
        "code-only-phase2",
        "SERVER_CONTEXT_SIZE",
        "--adaptive",
    )
    combined = settings + runtime
    for marker in forbidden_drift:
        assert marker not in combined

    # Baseline command fragments remain directly inspectable for an audit.
    base_runtime = _source(baseline, 4)
    assert '"--reasoning-effort", "xhigh"' in base_runtime
    assert '"--reasoning-effort", "xhigh"' not in runtime


def test_v20_recovery_logs_only_operational_receipts_and_readiness_fail_closed() -> None:
    notebook = builder.build_notebook()
    settings = _source(notebook, 1)
    bootstrap = _source(notebook, 3)
    runtime = _source(notebook, 4)
    assert 'os.getenv("KAGGLE_IS_COMPETITION_RERUN")' in settings
    assert "KAGGLE_EXECUTION_MODE:" in settings
    assert "KAGGLE_IS_COMPETITION_RERUN bootstrap:" in bootstrap
    assert "KAGGLE_IS_COMPETITION_RERUN runtime:" in runtime
    assert "FINAL_BUFFER_SECONDS = 10 * 60" in settings
    assert "ENSEMBLE_FINAL_BUFFER_SECONDS = FINAL_BUFFER_SECONDS" in settings
    assert "final-buffer environment/configuration mismatch" in runtime
    assert 'ENSEMBLE_OPENCODE_VARIANT = "xhigh"' in settings
    assert "ENSEMBLE_OPENCODE_SERVER_REASONING_EFFORT = ENSEMBLE_OPENCODE_VARIANT" in settings
    assert "reasoning-effort contract mismatch" in runtime
    assert '"--opencode-variant", requested_reasoning_effort' in runtime

    assert 'endpoint + "/health"' in runtime
    assert 'endpoint + "/v1/models"' in runtime
    assert "model listing has no data rows" in runtime
    assert "alias=present" in runtime
    assert "def _terminate_partial_servers():" in runtime
    assert "bounded_startup_failure=true" in runtime
    assert "bounded_partial_startup_failure=true" in runtime
    assert "process.wait(timeout=10)" in runtime
    assert "process.kill()" in runtime
    assert "raise RuntimeError(message)" in runtime
    cleanup_start = runtime.index("def _terminate_partial_servers():")
    cleanup_end = runtime.index("\n\nif not ready:", cleanup_start)
    cleanup = runtime[cleanup_start:cleanup_end]
    assert "for process in process_handles:" in cleanup
    assert "pkill" not in cleanup and "killall" not in cleanup and "os.kill(" not in cleanup


def test_v20_recovery_announces_baseline_atomic_per_item_checkpointing() -> None:
    notebook = builder.build_notebook()
    bootstrap = _source(notebook, 3)
    runtime = _source(notebook, 4)
    embedded = _embedded_files(_source(notebook, 2))
    fallback = embedded["scripts/run_nvarc_opencode_fallback.py"]
    assert "CHECKPOINT_AFTER_EVERY_COMPLETED_ITEM = True" in _source(notebook, 1)
    assert "Checkpoint policy: submission.json after every completed item" in bootstrap
    assert "Checkpoint policy: submission.json after every completed item" in runtime
    assert "atomic_write_json(output_path, merged)" in fallback
    assert "publish_progress(" in fallback


def test_v20_recovery_code_cells_parse_and_checked_in_output_matches_generator() -> None:
    notebook = builder.build_notebook()
    for index, cell in enumerate(notebook["cells"]):
        source = _source(notebook, index)
        if cell["cell_type"] != "code" or source.startswith("%%writefile"):
            continue
        ast.parse(source)
    subprocess.run([sys.executable, str(ROOT / "scripts" / Path(builder.__file__).name)], check=True)
    checked_in = json.loads(builder.OUTPUT_NOTEBOOK.read_text(encoding="utf-8"))
    assert checked_in == notebook


def test_v20_recovery_cells_have_stable_unique_ids() -> None:
    cells = builder.build_notebook()["cells"]
    ids = [cell.get("id") for cell in cells]
    assert all(isinstance(cell_id, str) and cell_id.startswith("arc-") for cell_id in ids)
    assert len(ids) == len(set(ids))
