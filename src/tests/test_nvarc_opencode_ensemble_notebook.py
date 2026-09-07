from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import create_nvarc_opencode_ensemble_notebook as builder  # noqa: E402


def notebook_source(notebook: dict) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])


def test_notebook_is_nvarc_then_opencode_without_drm_runtime():
    notebook = builder.build_notebook()
    source = notebook_source(notebook)
    assert "NVARC primary + OpenCode Qwen3.8 fallback" in source
    assert "Starting NVARC primary solver" in source
    assert "build_opencode_jobs" in source
    assert "atomic tasks, never as separate test queries" in source
    assert "one shared transform(grid)" in source
    assert "run_nvarc_opencode_fallback.py" in source
    assert "--base-urls" in source
    assert "--concurrency" in source
    assert "--airv-mode" in source
    assert '"--adaptive-first-variant"' in source
    assert '"--adaptive-second-variant"' in source
    assert '"--adaptive-first-max-agent-steps"' in source
    assert "--job-order" in source
    assert '"--reconcile-output-limit"' in source
    assert '"--reconcile-timeout"' in source
    assert '"--precommit-timeout"' in source
    assert '"--recovery-timeout"' in source
    assert '"--final-candidate-timeout"' in source
    assert '"--reconcile-valid-code-discrepancy"' in source
    assert '"--reconcile-after-failed-runtime-recovery"' in source
    assert '"--solver-tool-first"' in source
    assert "bounded xhigh code-only protocol" in source
    assert "visible-size LPT worker balancing" in source
    assert "no solutions or" in source
    assert "merge_nvarc_with_opencode" in source
    assert "kaggle_drm_runner" not in source
    assert "merge_qwen_with_drm" not in source
    assert "DEFAULT_SOLUTIONS" not in source
    assert "arc-agi-2_evaluation_holdout30_solutions" not in source
    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"
    assert notebook["metadata"]["kaggle"]["isInternetEnabled"] is False


def test_notebook_has_four_independent_q4_server_slots_and_progressive_output():
    notebook = builder.build_notebook()
    source = notebook_source(notebook)
    assert 'ENSEMBLE_OPENCODE_SERVER_COUNT = 4' in source
    assert 'ENSEMBLE_OPENCODE_CONCURRENCY = 4' in source
    assert 'ENSEMBLE_OPENCODE_REQUIRE_L4X4 = True' in source
    assert 'ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_VARIANT = "xhigh"' in source
    assert 'ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_VARIANT = "xhigh"' in source
    assert 'ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_MAX_AGENT_STEPS = 0' in source
    assert 'ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_MIN_REMAINING_SECONDS = 60' in source
    assert 'ENSEMBLE_OPENCODE_REQUIRE_L4X4 requires four configured OpenCode servers' in source
    assert 'server_count = min(int(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_COUNT", 4)), gpu_count)' in source
    assert 'Qwen server ready:' in source
    assert 'Waiting for Qwen servers:' in source
    assert 'all(process_handles[index].poll() is not None for index in unresolved)' in source
    assert 'def server_startup_diagnostics() -> str:' in source
    assert 'if bool(getattr(CFG, "ENSEMBLE_OPENCODE_REQUIRE_L4X4", True)):' in source
    assert 'raise RuntimeError(message)' in source
    assert 'Only {len(endpoints)}/{server_count} Qwen3.8 OpenCode servers became ready.' in source
    assert 'env["CUDA_VISIBLE_DEVICES"] = str(gpu)' in source
    assert 'ENSEMBLE_OPENCODE_SERVER_PARALLEL = 1' in source
    assert 'ENSEMBLE_OPENCODE_CONTEXT_SIZE = 65536' in source
    assert 'ENSEMBLE_OPENCODE_KV_CACHE_TYPE = "q8_0"' in source
    assert 'ENSEMBLE_OPENCODE_AGENT_REASONING_BUDGET = 8192' in source
    assert 'env["LD_LIBRARY_PATH"]' in source
    assert 'runtime_dir = working / "qwen38-runtime"' in source
    assert 'server_state.get("bwrap_bin")' in source
    assert 'server_state.get("proot_bin")' in source
    assert 'RUNTIME_REQUIRED_ASSETS' in source
    assert 'runtime-manifest.json' in source
    assert 'manifest.get("format_version") != 2' in source
    assert 'abi_contract.get("verified") is not True' in source
    assert '"GLIBCXX": "3.4.30"' in source
    assert 'RUNTIME_ABI_REQUIRED_ASSETS' in source
    for runtime_asset in ('"llama-server"', '"opencode"', '"bwrap"', '"proot"'):
        assert runtime_asset in source
    assert 'required_abi_assets = set(RUNTIME_ABI_REQUIRED_ASSETS)' in source
    assert 'name not in abi_assets' in source
    assert 'abi_assets[name].get("source")' in source
    assert 'abi_assets[name].get("required_versions")' in source
    assert 'sha256(path)' in source
    assert 'runtime library changed while copying' in source
    assert 'foreign_proc_fd_blocked' in source
    assert 'proot-foreign-proc-hardening.patch' in source
    assert 'PROOT_FOREIGN_PROC_FD_BLOCKED=true' in source
    assert 'PROOT_HIDDEN_PATHS_BLOCKED=true' in source
    assert 'PROOT_RUNTIME_WRITE_DENIED_MARKER' in source
    assert 'build_proot_python_runtime_probe_command' in source
    assert 'Path(sys.executable).resolve()' in source
    assert 'Path(sys.prefix).resolve()' in source
    assert '"sandbox_python_bin": str(sandbox_python_bin)' in source
    assert '"sandbox_python_prefix"' in source
    assert "foreign proc fd was readable" in source
    assert "'/kaggle/input','/home','/root','/media'" in source
    assert 'LANDLOCK_FOREIGN_PATH_BLOCKED=true' in source
    assert 'LANDLOCK_LOOPBACK_ALLOWED=true' in source
    assert 'build_landlock_sandbox_command' in source
    assert 'probe_errors["landlock"] = f"{type(exc).__name__}: {exc}"' in source
    assert 'probe_errors[f"proot:{proot}"] = f"{type(exc).__name__}: {exc}"' in source
    assert '"--proot-allow-bash"' in source
    assert 'if proot_allow_bash:' in source
    assert '"proot_allow_bash_effective"' in source
    assert 'attach_fallback_hardening_evidence' in source
    assert '"--proot-bin", str(proot)' in source
    assert '"--proot-lib-dir", str(proot_lib_dir)' in source
    assert '"--sandbox-python-bin", str(sandbox_python_bin)' in source
    assert '"--sandbox-python-prefix", str(sandbox_python_prefix)' in source
    assert 'command.extend(["--allowed-task-ids", ",".join(planned_task_ids)])' in source
    assert "OpenCode fallback plan has missing or duplicate task IDs" in source
    assert "atomic_write_json(output_path, merged)" in source
    assert "records_rejected_protocol" in source
    assert "timeout=fallback_timeout_seconds" in source
    assert "subprocess.Popen(command, start_new_session=True)" in source
    assert "os.killpg(process.pid, signal.SIGTERM)" in source
    assert "os.killpg(process.pid, signal.SIGKILL)" in source
    assert "keeping the last atomically checkpointed submission.json" in source
    assert 'temporary.replace(records_path)' in source
    assert 'command.append("--no-opencode-sandbox")' not in source
    assert '"--sandbox-network-mode", sandbox_network_mode' in source
    assert '["isolated", "host", "landlock", "proot"]' in source


def test_kaggle_runtime_chain_is_one_final_cell():
    notebook = builder.build_notebook()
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


def test_notebook_settings_are_single_source_of_truth():
    notebook = builder.build_notebook()
    settings = "".join(notebook["cells"][2]["source"])
    assignments = (
        "TOTAL_RUN_SECONDS",
        "TIMEOUT_SAFETY_SECONDS",
        "MAX_SECONDS_PER_KEY",
        "GROUP_SIZE",
        "TTT_GROUP_SIZE",
        "INFERENCE_GROUP_SIZE",
        "TRAIN_AUG_PERMUTE_N",
        "INFERENCE_AUG_PERMUTE_N",
        "RESCORE_AUG_PERMUTE_N",
        "KGMON_RESCORING_MODE",
        "SELECTION_ALGORITHM",
        "ENSEMBLE_OPENCODE_CONTEXT_SIZE",
        "ENSEMBLE_OPENCODE_AIRV_MODE",
        "ENSEMBLE_OPENCODE_VARIANT",
        "ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_VARIANT",
        "ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_VARIANT",
        "ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_STAGE_TIMEOUT",
        "ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_STAGE_TIMEOUT",
        "ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_MAX_AGENT_STEPS",
        "ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_MAX_AGENT_STEPS",
        "ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_REASONING_BUDGET",
        "ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_MIN_REMAINING_SECONDS",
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
        "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT",
        "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING",
        "ENSEMBLE_OPENCODE_PRECOMMIT_FORMAT_REPAIR",
        "ENSEMBLE_OPENCODE_DIRECT_OUTPUT_LIMIT",
        "ENSEMBLE_OPENCODE_DIRECT_CANDIDATE_OUTPUT_LIMIT",
        "ENSEMBLE_OPENCODE_FINAL_CANDIDATE_REASONING_BUDGET",
        "ENSEMBLE_OPENCODE_AGENT_REASONING_BUDGET",
        "ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH",
        "ENSEMBLE_OPENCODE_SANDBOX_NETWORK_MODE",
        "ENSEMBLE_OPENCODE_MAX_UNMODIFIED_SOLVER_STEPS",
        "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_TIMEOUT",
        "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_VARIANT",
        "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_MAX_STEPS",
        "ENSEMBLE_OPENCODE_STOP_ON_TRAINING_PASS",
        "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY",
        "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT",
        "ENSEMBLE_OPENCODE_PROMPT_ONLY_TEST_INPUTS",
    )
    for name in assignments:
        count = sum(
            line.startswith(name + " ") or line.startswith(name + ":")
            for line in settings.splitlines()
        )
        assert count == 1, name
    assert "8 * 4 = 32 training items" in settings
    assert "# With the defaults: 8 * 16 = 128" not in settings
    assert "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 32768" in settings
    assert 'ENSEMBLE_OPENCODE_AIRV_MODE = "single"' in settings
    assert 'ENSEMBLE_OPENCODE_VARIANT = "xhigh"' in settings
    assert 'ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_VARIANT = "xhigh"' in settings
    assert 'ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_VARIANT = "xhigh"' in settings
    assert "ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_STAGE_TIMEOUT = 1200" in settings
    assert "ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_STAGE_TIMEOUT = 1200" in settings
    assert "ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_MAX_AGENT_STEPS = 0" in settings
    assert "ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_MAX_AGENT_STEPS = 0" in settings
    assert "ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_REASONING_BUDGET = 8192" in settings
    assert "ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_MIN_REMAINING_SECONDS = 60" in settings
    assert 'ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"' in settings
    assert "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 1200" in settings
    assert "ENSEMBLE_OPENCODE_MAX_UNMODIFIED_SOLVER_STEPS = 6" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET = 0" in settings
    assert "ENSEMBLE_OPENCODE_RECONCILE_OUTPUT_LIMIT = 12288" in settings
    assert "ENSEMBLE_OPENCODE_RECONCILE_TIMEOUT = 900" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 1" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 1" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = False" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_FORMAT_REPAIR = False" in settings
    assert "ENSEMBLE_OPENCODE_AGENT_REASONING_BUDGET = 8192" in settings
    assert "ENSEMBLE_OPENCODE_DIRECT_OUTPUT_LIMIT = 8192" in settings
    assert "ENSEMBLE_OPENCODE_RECOVERY_TIMEOUT = 1" in settings
    assert "ENSEMBLE_OPENCODE_FINAL_CANDIDATE_TIMEOUT = 1" in settings
    assert "ENSEMBLE_OPENCODE_RECONCILE_VALID_CODE_DISCREPANCY = False" in settings
    assert "ENSEMBLE_OPENCODE_RECONCILE_AFTER_FAILED_RUNTIME_RECOVERY = False" in settings
    assert "ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST = False" in settings
    assert "ENSEMBLE_OPENCODE_SOLVER_USE_PRECOMMIT_REASONING = False" in settings
    assert "ENSEMBLE_OPENCODE_DIRECT_CANDIDATE_OUTPUT_LIMIT = 12288" in settings
    assert "ENSEMBLE_OPENCODE_FINAL_CANDIDATE_REASONING_BUDGET = 2048" in settings
    assert "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_TIMEOUT = 600" in settings
    assert 'ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_VARIANT = "xhigh"' in settings
    assert "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_MAX_STEPS = 8" in settings
    assert "ENSEMBLE_OPENCODE_STOP_ON_TRAINING_PASS = False" in settings
    assert "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = True" in settings
    assert "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = True" in settings
    assert "ENSEMBLE_OPENCODE_PROMPT_ONLY_TEST_INPUTS = True" in settings
    assert "ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH = True" in settings
    assert "PRECOMMIT_FORMAT_REPAIR_REASONING_BUDGET" not in settings
    assert "ENSEMBLE_VISIBLE_SMOKE_SECONDS = 55 * 60" in settings
    assert "ENSEMBLE_VISIBLE_OPENCODE_RESERVE_SECONDS = 40 * 60" in settings
    assert 'if os.getenv("KAGGLE_IS_COMPETITION_RERUN")' in settings
    assert 'else ENSEMBLE_VISIBLE_SMOKE_SECONDS' in settings
    assert 'else ENSEMBLE_VISIBLE_OPENCODE_RESERVE_SECONDS' in settings


def test_visible_smoke_clock_is_bounded_without_changing_hidden_rerun(monkeypatch):
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    visible = {"os": os}
    exec(builder.TIME_BLOCK, visible)
    assert visible["ENSEMBLE_EFFECTIVE_TOTAL_SECONDS"] == 55 * 60
    assert visible["ENSEMBLE_EFFECTIVE_OPENCODE_RESERVE_SECONDS"] == 40 * 60
    # The NVARC deadline subtracts its fixed 10-minute shutdown buffer, leaving
    # a five-minute interactive inference window before OpenCode starts.
    assert visible["TOTAL_RUN_SECONDS"] == 15 * 60

    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1")
    hidden = {"os": os}
    exec(builder.TIME_BLOCK, hidden)
    assert hidden["ENSEMBLE_EFFECTIVE_TOTAL_SECONDS"] == 12 * 3600
    assert hidden["ENSEMBLE_EFFECTIVE_OPENCODE_RESERVE_SECONDS"] == 5 * 3600 + 45 * 60
    assert hidden["TOTAL_RUN_SECONDS"] == 6 * 3600 + 15 * 60


def test_nvarc_launch_uses_and_validates_effective_clock():
    launch = "".join(builder._run_nvarc_cell()["source"])
    assert "if not CFG.is_rerun():" in launch
    assert "VISIBLE_FAST_COMPLETE" in launch
    assert 'Path("/kaggle/working/submission.json")' in launch
    assert '"attempt_1": [[0]], "attempt_2": [[0]]' in launch
    assert "else:\n    clock = CFG.persist_ensemble_clock()" in launch
    assert "clock = CFG.persist_ensemble_clock()" in launch
    assert "expected_total_seconds = int(CFG.ENSEMBLE_EFFECTIVE_TOTAL_SECONDS)" in launch
    assert 'int(clock.get("total_seconds", -1)) != expected_total_seconds' in launch
    assert "ensemble clock does not match the effective visible/hidden run budget" in launch
    assert '"total_seconds": 12 * 3600' not in launch
    assert '"hard_stop": now + 12 * 3600' not in launch


def test_visible_fast_path_skips_handoff_and_runtime_but_keeps_final_validation():
    handoff = "".join(builder._handoff_cell()["source"])
    runtime = "".join(builder._runtime_cell()["source"])
    assert handoff.startswith("import settings as CFG\n\nif CFG.is_rerun():")
    assert runtime.startswith("import settings as CFG\n\n\nif CFG.is_rerun():")
    assert "    # --- OpenCode server startup ---" in runtime
    assert "    # --- OpenCode sandbox and fallback ---" in runtime
    assert "\n# --- OpenCode server cleanup and submission validation ---" in runtime
    assert 'submission_path = working / "submission.json"' in runtime


def test_fallback_command_binds_the_measured_shortest120_protocol():
    fallback = "".join(builder._fallback_cell()["source"])
    for option in (
        '"--max-unmodified-solver-steps"',
        '"--no-write-rescue-timeout"',
        '"--no-write-rescue-variant"',
        '"--no-write-rescue-max-steps"',
    ):
        assert option in fallback
    assert 'getattr(CFG, "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY", False)' in fallback
    assert 'getattr(CFG, "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT", False)' in fallback
    assert 'getattr(CFG, "ENSEMBLE_OPENCODE_PROMPT_ONLY_TEST_INPUTS", False)' in fallback


def test_checked_in_notebook_matches_generator():
    subprocess.run([sys.executable, str(ROOT / "scripts/create_nvarc_opencode_ensemble_notebook.py")], check=True)
    generated = json.loads(builder.OUTPUT_NOTEBOOK.read_text(encoding="utf-8"))
    assert generated == builder.build_notebook()


def test_nvarc_architecture_and_visible_scope_preserve_rerun_semantics():
    source = json.loads(builder.SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    generated = builder.build_notebook()

    # Loader, decoder, solver, worker orchestration, submission builder, and
    # run-all architecture are byte-for-byte inherited from the proven NVARC
    # notebook. Only settings and the post-NVARC handoff are patched.
    for index in range(3, 9):
        assert "".join(generated["cells"][index]["source"]) == "".join(
            source["cells"][index]["source"]
        )

    starter = "".join(generated["cells"][6]["source"])
    handoff = "".join(generated["cells"][11]["source"])
    assert "if not CFG.is_rerun() and CFG.EVAL_ONLY_KEYS is not None:" in starter
    assert 'allowed = None if CFG.is_rerun() else getattr(CFG, "EVAL_ONLY_KEYS", None)' in handoff
    assert "jobs = build_opencode_jobs(slots, challenges, allowed_task_ids=allowed)" in handoff


def test_handoff_keeps_raw_nvarc_as_failure_safe_and_routes_explicit_holes_only():
    notebook = builder.build_notebook()
    handoff = "".join(notebook["cells"][11]["source"])
    assert "preserve_all_valid_candidates=True" in handoff
    assert "if fail_safe_submission != nvarc:" in handoff
    assert "holes-only routing changed the raw NVARC fail-safe submission" in handoff
    assert '"policy": "preserve-all-valid-nvarc-fill-explicit-holes-only"' in handoff
    assert "atomic_write_json(final_path, nvarc)" in handoff
    assert "atomic_write_json(final_path, filtered)" not in handoff


def test_notebook_cells_have_stable_unique_ids():
    cells = builder.build_notebook()["cells"]
    ids = [cell.get("id") for cell in cells]
    assert all(isinstance(cell_id, str) and cell_id.startswith("arc-") for cell_id in ids)
    assert len(ids) == len(set(ids))
