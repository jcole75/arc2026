from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import create_opencode_qwen38_standalone_notebook as builder  # noqa: E402


def notebook_source(notebook: dict) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])


def test_standalone_notebook_is_task_grouped_progressive_and_offline():  # noqa: PLR0915
    notebook = builder.build_notebook()
    source = notebook_source(notebook)
    assert "standalone OpenCode Qwen3.8" in source
    assert "one shared transform(grid)" in source
    assert "empty_submission(challenges)" in source
    assert "run_nvarc_opencode_fallback.py" in source
    assert "atomic_write_json(output_path, merged)" in source
    assert 'ENSEMBLE_OPENCODE_SERVER_COUNT = 4' in source
    assert 'ENSEMBLE_OPENCODE_CONCURRENCY = 16' in source
    assert 'ENSEMBLE_OPENCODE_REQUIRE_L4X4 = True' in source
    assert 'ENSEMBLE_OPENCODE_AIRV_MODE = "progressive2"' in source
    assert '"--airv-mode"' in source
    assert '"--job-order"' in source
    assert 'def server_startup_diagnostics() -> str:' in source
    assert 'Only {len(endpoints)}/{server_count} Qwen3.8 OpenCode servers became ready.' in source
    assert 'raise RuntimeError(message)' in source
    assert 'ENSEMBLE_OPENCODE_SANDBOX_NETWORK_MODE = "auto"' in source
    assert '"--precommit-timeout"' in source
    assert '"--recovery-timeout"' in source
    assert '"--final-candidate-timeout"' in source
    assert '"--reconcile-valid-code-discrepancy"' in source
    assert '"--reconcile-after-failed-runtime-recovery"' in source
    assert '"--solver-tool-first"' in source
    assert 'command.append("--precommit-unrestricted-reasoning")' in source
    assert 'command.append("--no-precommit-format-repair")' in source
    assert 'command.append("--single-code-only")' in source
    assert 'command.append("--code-only-phase2-prompt")' in source
    assert 'command.append("--prompt-only-test-inputs")' in source
    assert 'command.append("--stop-on-training-pass")' in source
    assert 'command.append("--progressive-multiplex-endpoints")' in source
    assert '"identity_useful_barrier_complete"' in source
    assert '"progressive_rotation_blocked_by_useful_identity_barrier"' in source
    assert "no_nonplaceholder_noncopy_candidate" in source
    assert '"--opencode-variant"' in source
    assert '"--progressive-repair-opencode-variant"' in source
    assert '"ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE"' in source
    assert 'len(server_state["endpoints"]) * max(' in source
    assert "bounded direct task-level fallback" in source
    assert 'RUNTIME_REQUIRED_ASSETS' in source
    assert 'runtime-manifest.json' in source
    assert 'manifest.get("format_version") != 2' in source
    assert 'abi_contract.get("verified") is not True' in source
    assert '"GLIBCXX": "3.4.30"' in source
    assert 'RUNTIME_ABI_REQUIRED_ASSETS' in source
    required_assets = source[source.index("RUNTIME_REQUIRED_ASSETS") :]
    for asset in ("llama-server", "opencode", "bwrap", "proot"):
        assert f'"{asset}"' in required_assets
    assert 'required_abi_assets = set(RUNTIME_ABI_REQUIRED_ASSETS)' in source
    assert 'name not in abi_assets' in source
    assert 'abi_assets[name].get("source")' in source
    assert 'abi_assets[name].get("required_versions")' in source
    assert 'runtime library changed while copying' in source
    assert 'foreign_proc_fd_blocked' in source
    assert 'proot-foreign-proc-hardening.patch' in source
    assert 'PROOT_FOREIGN_PROC_FD_BLOCKED=true' in source
    assert 'PROOT_HIDDEN_PATHS_BLOCKED=true' in source
    assert 'PROOT_RUNTIME_WRITE_DENIED_MARKER' in source
    assert 'build_proot_python_runtime_probe_command' in source
    assert 'Path(sys.executable).resolve()' in source
    assert '"sandbox_python_bin": str(sandbox_python_bin)' in source
    assert "foreign proc fd was readable" in source
    assert 'LANDLOCK_FOREIGN_PATH_BLOCKED=true' in source
    assert 'LANDLOCK_LOOPBACK_ALLOWED=true' in source
    assert '"--proot-allow-bash"' in source
    assert '"--sandbox-python-bin", str(sandbox_python_bin)' in source
    assert 'command.extend(["--allowed-task-ids", ",".join(planned_task_ids)])' in source
    assert "OpenCode fallback plan has missing or duplicate task IDs" in source
    assert 'if proot_allow_bash:' in source
    assert 'attach_fallback_hardening_evidence' in source
    assert 'temporary.replace(records_path)' in source
    assert '["isolated", "host", "landlock", "proot"]' in source
    assert 'command.append("--no-opencode-sandbox")' not in source
    assert "DEFAULT_SOLUTIONS" not in source
    # The embedded cheat auditor intentionally contains generic denylist words
    # such as ``evaluation_solutions``.  Reject an actual local holdout-label
    # path instead of rejecting the protective denylist itself.
    assert "arc-agi-2_evaluation_holdout30_solutions.json" not in source
    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"
    assert notebook["metadata"]["kaggle"]["isInternetEnabled"] is False
    runtime_cells = [
        cell
        for cell in notebook["cells"]
        if "# --- OpenCode server startup ---" in "".join(cell.get("source", []))
    ]
    assert len(runtime_cells) == 1
    assert runtime_cells[0] is notebook["cells"][-1]
    runtime_source = "".join(runtime_cells[0]["source"])
    assert "Ready OpenCode servers:" in runtime_source
    assert "Starting label-free OpenCode fallback:" in runtime_source
    assert "Final submission:" in runtime_source
    assert "Visible OpenCode solves/hour:" in runtime_source
    assert "opencode_visible_throughput.json" in runtime_source
    assert runtime_source.index("Final submission:") < runtime_source.index(
        "Visible OpenCode solves/hour:"
    )


def test_standalone_settings_assign_each_main_knob_once():
    settings = "".join(builder.build_notebook()["cells"][1]["source"])
    names = (
        "NUM_GPUS",
        "TOTAL_RUN_SECONDS",
        "FINAL_BUFFER_SECONDS",
        "ENSEMBLE_OPENCODE_SERVER_COUNT",
        "ENSEMBLE_OPENCODE_CONCURRENCY",
        "ENSEMBLE_OPENCODE_CONTEXT_SIZE",
        "ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE",
        "ENSEMBLE_OPENCODE_AIRV_MODE",
        "ENSEMBLE_OPENCODE_JOB_ORDER",
        "ENSEMBLE_OPENCODE_REQUIRE_L4X4",
        "ENSEMBLE_OPENCODE_OUTPUT_LIMIT",
        "ENSEMBLE_OPENCODE_STAGE_TIMEOUT",
        "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT",
        "ENSEMBLE_OPENCODE_RECOVERY_TIMEOUT",
        "ENSEMBLE_OPENCODE_FINAL_CANDIDATE_TIMEOUT",
        "ENSEMBLE_OPENCODE_RECONCILE_OUTPUT_LIMIT",
        "ENSEMBLE_OPENCODE_RECONCILE_TIMEOUT",
        "ENSEMBLE_OPENCODE_RECONCILE_VALID_CODE_DISCREPANCY",
        "ENSEMBLE_OPENCODE_RECONCILE_AFTER_FAILED_RUNTIME_RECOVERY",
        "ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST",
        "ENSEMBLE_OPENCODE_SOLVER_USE_PRECOMMIT_REASONING",
        "ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET",
        "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING",
        "ENSEMBLE_OPENCODE_PRECOMMIT_FORMAT_REPAIR",
        "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT",
        "ENSEMBLE_OPENCODE_DIRECT_OUTPUT_LIMIT",
        "ENSEMBLE_OPENCODE_DIRECT_CANDIDATE_OUTPUT_LIMIT",
        "ENSEMBLE_OPENCODE_FINAL_CANDIDATE_REASONING_BUDGET",
        "ENSEMBLE_OPENCODE_VARIANT",
        "ENSEMBLE_OPENCODE_PROGRESSIVE_REPAIR_VARIANT",
        "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY",
        "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT",
        "ENSEMBLE_OPENCODE_PROMPT_ONLY_TEST_INPUTS",
        "ENSEMBLE_OPENCODE_STOP_ON_TRAINING_PASS",
        "ENSEMBLE_OPENCODE_PROGRESSIVE_MULTIPLEX_ENDPOINTS",
        "ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH",
        "ENSEMBLE_OPENCODE_SANDBOX_NETWORK_MODE",
    )
    for name in names:
        assert sum(line.startswith(name + " ") for line in settings.splitlines()) == 1, name
    assert "ENSEMBLE_OPENCODE_CONTEXT_SIZE = 16384" in settings
    assert "ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE = 65536" in settings
    assert "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 12288" in settings
    assert 'ENSEMBLE_OPENCODE_AIRV_MODE = "progressive2"' in settings
    assert 'ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"' in settings
    assert "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 3600" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 1" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET = 8192" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = True" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_FORMAT_REPAIR = False" in settings
    assert "ENSEMBLE_OPENCODE_RECONCILE_OUTPUT_LIMIT = 12288" in settings
    assert "ENSEMBLE_OPENCODE_RECONCILE_TIMEOUT = 900" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 1" in settings
    assert "ENSEMBLE_OPENCODE_RECOVERY_TIMEOUT = 1" in settings
    assert "ENSEMBLE_OPENCODE_FINAL_CANDIDATE_TIMEOUT = 5 * 60" in settings
    assert "ENSEMBLE_OPENCODE_RECONCILE_VALID_CODE_DISCREPANCY = False" in settings
    assert "ENSEMBLE_OPENCODE_RECONCILE_AFTER_FAILED_RUNTIME_RECOVERY = False" in settings
    assert "ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST = False" in settings
    assert "ENSEMBLE_OPENCODE_SOLVER_USE_PRECOMMIT_REASONING = False" in settings
    assert "ENSEMBLE_OPENCODE_DIRECT_CANDIDATE_OUTPUT_LIMIT = 12288" in settings
    assert "ENSEMBLE_OPENCODE_DIRECT_OUTPUT_LIMIT = 8192" in settings
    assert "ENSEMBLE_OPENCODE_FINAL_CANDIDATE_REASONING_BUDGET = 2048" in settings
    assert 'ENSEMBLE_OPENCODE_VARIANT = "xhigh"' in settings
    assert 'ENSEMBLE_OPENCODE_PROGRESSIVE_REPAIR_VARIANT = "xhigh"' in settings
    assert (
        "ENSEMBLE_OPENCODE_SERVER_REASONING_EFFORT = ENSEMBLE_OPENCODE_VARIANT"
        in settings
    )
    assert "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = False" in settings
    assert "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = False" in settings
    assert "ENSEMBLE_OPENCODE_PROMPT_ONLY_TEST_INPUTS = True" in settings
    assert "ENSEMBLE_OPENCODE_STOP_ON_TRAINING_PASS = True" in settings
    assert "ENSEMBLE_OPENCODE_SERVER_PARALLEL = 4" in settings
    assert "ENSEMBLE_OPENCODE_PROGRESSIVE_MULTIPLEX_ENDPOINTS = True" in settings
    assert "ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH = True" in settings
    assert "PRECOMMIT_FORMAT_REPAIR_REASONING_BUDGET" not in settings


def test_visible_run_uses_fixed_dev15_but_hidden_rerun_is_unrestricted():
    notebook = builder.build_notebook()
    settings = "".join(notebook["cells"][1]["source"])
    bootstrap = "".join(notebook["cells"][3]["source"])
    expected = (
        "16b78196", "16de56c4", "247ef758", "36a08778", "3dc255db",
        "409aa875", "4a21e3da", "4c416de3", "62593bfd", "7b3084d4",
        "9385bd28", "abc82100", "c7f57c3e", "d35bdbdc", "f560132c",
    )
    for task_id in expected:
        assert f'"{task_id}"' in settings
    assert settings.count('"') >= 2 * len(expected)
    assert "allowed = None if CFG.is_rerun() else CFG.EVAL_ONLY_KEYS" in bootstrap


def test_visible_throughput_scoring_is_post_inference_and_rerun_guarded():
    runtime = "".join(builder.build_notebook()["cells"][-1]["source"])
    assert '"standalone-opencode-label-free-coverage-v1"' in runtime
    assert '"projected_useful_tasks_at_12h"' in runtime
    assert '"projected_hours_for_120_useful_tasks"' in runtime
    assert runtime.index("OpenCode label-free coverage:") < runtime.index(
        "if not CFG.is_rerun():"
    )
    assert "if not CFG.is_rerun():" in runtime
    assert 'arc-agi_evaluation_solutions.json' in runtime
    assert runtime.index("Final submission:") < runtime.index(
        'arc-agi_evaluation_solutions.json'
    )
    assert '"fully_solved_top1_tasks_per_hour"' in runtime
    assert '"fractional_top1_task_points_per_hour"' in runtime
    assert '"completed_tasks_per_hour"' in runtime


def test_checked_in_standalone_notebook_matches_generator():
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/create_opencode_qwen38_standalone_notebook.py")],
        check=True,
    )
    generated = json.loads(builder.OUTPUT_NOTEBOOK.read_text(encoding="utf-8"))
    assert generated == builder.build_notebook()


def test_standalone_cells_have_stable_unique_ids():
    cells = builder.build_notebook()["cells"]
    ids = [cell.get("id") for cell in cells]
    assert all(isinstance(cell_id, str) and cell_id.startswith("arc-") for cell_id in ids)
    assert len(ids) == len(set(ids))
