"""Focused offline checks for the staged first-candidate Kaggle artifact."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
GENERATOR_PATH = ROOT / "scripts/create_opencode_kaggle_first_candidate_thinking_repair_feasibility_v3_20260910.py"
NOTEBOOK = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-first-candidate-thinking-repair-feasibility-v3-20260910.ipynb"


def _load_generator():
    spec = importlib.util.spec_from_file_location("_first_candidate_generator_test", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source() -> tuple[dict, str]:
    notebook = json.loads(NOTEBOOK.read_text())
    return notebook, "".join(notebook["cells"][1]["source"])


def test_generated_notebook_has_provider_cap_and_frozen_inputs():
    notebook, source = _source()
    metadata = notebook["metadata"]["arc2026_standalone"]
    kaggle = notebook["metadata"]["kaggle"]
    assert metadata["run_id"] == "opencode_kaggle_first_candidate_thinking_repair_feasibility_v3_20260910"
    assert metadata["private_kernel_slug"] == "jcole75/opencode-first-candidate-l4-feasibility"
    assert kaggle["accelerator"] == "nvidiaL4"
    assert kaggle["kernelRunTimeout"] == 1800
    assert metadata["visible_max_seconds"] == 1800.0
    assert metadata["provider_timeout_seconds"] == 1800
    assert metadata["startup_inclusive"] is True
    assert metadata["public_panel_sha256"] == "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
    assert metadata["empty_baseline_sha256"] == "d79691ee29b4553c62fb626257f03fd46939df717d6bb08b88d236c91a6f9ef4"
    assert metadata["bridge_patch"]["solver_behavior_preserved"] is True
    assert metadata["bridge_patch"]["bridge_route"].startswith("PRoot loopback TCP bridge")
    assert "--proot-rlm-bridge" in source
    assert "PROOT_RLM_BRIDGE_CPU_SMOKE=true" in source
    assert "active runner challenge bytes drifted" in source
    assert "MODEL_ID = \"qwen38-nvfp4\"" in source
    assert "qwen38-l4-tp4-context262144-v2" not in source
    assert "WORKSPACE_ADMISSION_CPU.json" in source
    assert "infrastructure_failed_all_workers" in source
    assert source.count("def runner_command(") == 1
    assert source.count("def run_runner(") == 1
    compile(source, str(NOTEBOOK), "exec")


def test_frozen_argv_normalization_and_budget_formula():
    generator = _load_generator()
    bundle_raw, plan, commands, patch_report = generator.validate_frozen_bundle()
    assert hashlib.sha256(bundle_raw).hexdigest() != "844e80ac1630cfb6c70d41268648779963297c698b90f7a2d6376dfe47ff2509"
    assert patch_report["frozen_bundle_archive_sha256"] == "844e80ac1630cfb6c70d41268648779963297c698b90f7a2d6376dfe47ff2509"
    assert patch_report["solver_behavior_preserved"] is True
    assert "src/modules/landlock_rlm_relay_20260908.py" in patch_report["patched_files"]
    assert plan["external_budget_seconds"] == 990.0
    result = generator.validate_runner_contract(commands)
    assert result["frozen_behavior_flags_preserved"] is True
    assert result["exported_concurrency"] == "15"
    assert result["exported_base_url"] == "http://127.0.0.1:8042"
    _, source = _source()
    assert "phase_deadline = STARTED + MAX_SECONDS - ARCHIVE_RESERVE" in source
    assert 'MAX_SECONDS = float(META["visible_max_seconds"])' in source
    assert 'ARCHIVE_RESERVE = float(META["archive_reserve_seconds"])' in source


def test_exact_exported_argv_is_admitted_by_patched_frozen_parser():
    """The argv emitted for Kaggle must parse before any model process starts."""
    generator = _load_generator()
    bundle_raw, _plan, _commands, _report = generator.validate_frozen_bundle()
    with tempfile.TemporaryDirectory(prefix="arc2026_first_candidate_argv_smoke_") as directory:
        bundle = Path(directory) / "bundle"
        bundle.mkdir()
        import io
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(bundle_raw), mode="r:gz") as archive:
            archive.extractall(bundle)
        runner_ns = {
            "Path": Path,
            "STATE": {"bundle": {"path": str(bundle)}, "runtime": {"binaries": {
                "opencode": "/usr/bin/opencode", "bwrap": "/usr/bin/bwrap",
                "proot": "/usr/bin/proot",
            }}},
            "SERVER_PORT": 8042,
            "MODEL_ID": "qwen38-nvfp4",
            "sys": type("Sys", (), {"executable": "/usr/bin/python3"}),
        }
        exec(generator.runner_command_source(), runner_ns)
        argv = runner_ns["runner_command"](
            Path(directory) / "challenges.json",
            Path(directory) / "empty_baseline.json",
            Path(directory) / "public_random15",
            generator.PUBLIC_IDS, 15, 1200,
        )
        assert "--proot-rlm-bridge" in argv
        assert "--proot-allow-bash" in argv
        assert "--sandbox-network-mode" in argv
        module_path = bundle / "scripts/run_nvarc_opencode_fallback.py"
        spec = importlib.util.spec_from_file_location("patched_fallback_argv_smoke", module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        old_argv = sys.argv
        try:
            sys.argv = [str(module_path), *argv[3:]]
            parsed = module.parse_args()
        finally:
            sys.argv = old_argv
        assert parsed.proot_rlm_bridge is True
        assert parsed.sandbox_network_mode == "proot"
        assert parsed.proot_allow_bash is True
        parsed.stop_at_unix = time.time() + 30.0
        parsed.stage_timeout = 3600.0
        parsed.no_write_rescue_timeout = float("inf")
        worker = module._bounded_worker_args(parsed, "http://127.0.0.1:8042")
        assert worker.proot_rlm_bridge is True
        assert worker.scheduler_deadline_clamped is True
        assert worker.no_write_rescue_timeout == 0.0
        assert worker.stage_timeout < parsed.stage_timeout


def test_real_proot_loopback_bridge_cpu_smoke_before_model_startup():
    """Exercise the patched PRoot child -> TCP bridge -> Unix relay path locally."""
    generator = _load_generator()
    proot_candidates = [
        ROOT / "eval_out/vast_l4_replacement_27b_tp2_visual_20260907/runtime/proot",
        ROOT / "eval_out/opencode_v23_kaggle_submission_20260906/kernel_output/qwen38-runtime/proot",
    ]
    proot = next((path for path in proot_candidates if path.is_file() and os.access(path, os.X_OK)), None)
    if proot is None:
        import pytest
        pytest.skip("no saved PRoot runtime binary available for the CPU-only admission smoke")
    bundle_raw, _plan, _commands, _report = generator.validate_frozen_bundle()
    with tempfile.TemporaryDirectory(prefix="arc2026_first_candidate_bridge_smoke_") as directory:
        root = Path(directory) / "bundle"
        root.mkdir()
        import io
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(bundle_raw), mode="r:gz") as archive:
            archive.extractall(root)
        work = Path(directory) / "work"
        work.mkdir()
        result_files = {}
        namespace = {
            "Path": Path,
            "WORK": work,
            "STATE": {"runtime": {"binaries": {"proot": str(proot)}}},
            "write_json": lambda name, value: result_files.setdefault(name, value),
            "threading": __import__("threading"),
            "sys": sys,
            "subprocess": subprocess,
            "time": time,
        }
        old_path = list(sys.path)
        old_src_modules = {
            name: module for name, module in sys.modules.items()
            if name == "src" or name.startswith("src.")
        }
        for name in old_src_modules:
            sys.modules.pop(name, None)
        sys.path.insert(0, str(root))
        try:
            exec(generator.proot_bridge_cpu_probe_source(), namespace)
            namespace["proot_bridge_cpu_probe"](root)
        finally:
            sys.path[:] = old_path
            for name in list(sys.modules):
                if name == "src" or name.startswith("src."):
                    sys.modules.pop(name, None)
            sys.modules.update(old_src_modules)
        probe = result_files["PROOT_RLM_BRIDGE_CPU_PROBE.json"]
        assert probe["returncode"] == 0
        assert "PROOT_RLM_BRIDGE_CPU_SMOKE=true" in probe["stdout"]
        assert probe["query_labels_deployed"] is False


def test_hidden_rerun_refusal_is_executable():
    _, source = _source()
    start = source.index("_RERUN_ENV = os.getenv")
    end = source.index("\nSTATE = {", start)
    clock = source[start:end]
    namespace = {"os": os, "META": {"visible_max_seconds": 1800.0, "archive_reserve_seconds": 180.0}}
    old = os.environ.get("KAGGLE_IS_COMPETITION_RERUN")
    os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
    try:
        try:
            exec(clock, namespace)
        except RuntimeError as exc:
            assert "refuses hidden" in str(exc)
        else:
            raise AssertionError("hidden rerun did not fail closed")
    finally:
        if old is None:
            os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
        else:
            os.environ["KAGGLE_IS_COMPETITION_RERUN"] = old


def test_fake_partial_checkpoint_is_hash_bound_and_label_isolated():
    generator = _load_generator()
    submission = _load_generator().load_module(
        generator.SUBMISSION_PATH, "_first_candidate_submission_runtime_test"
    )
    dynamic = submission.DYNAMIC_RUNTIME.replace(
        "__PUBLIC_SCORE_WORKER_SOURCE__", repr("raise SystemExit('scorer child only')"),
    )
    dynamic = dynamic[:dynamic.index("def main():")]
    with tempfile.TemporaryDirectory(prefix="arc2026_first_candidate_fake_") as directory:
        work = Path(directory)
        namespace = {
            "__name__": "_fake_kaggle_runtime",
            "Path": Path,
            "os": os,
            "json": json,
            "hashlib": hashlib,
            "subprocess": subprocess,
            "sys": sys,
            "time": time,
            "random": random,
            "WORK": work,
            "STATE": {"public_scorer": {
                "public_scorer_query_labels_read": False,
                "solver_query_labels_available": False,
            }},
            "STARTED": time.time(),
            "HIDDEN_RERUN": False,
            "PUBLIC_SCORE_CONTEXT": None,
            "now": time.time,
        }
        exec(dynamic, namespace)
        namespace["WORK"] = work
        namespace["ROOT_SUBMISSION"] = work / "submission.json"
        namespace["STARTED"] = time.time() - 1.0
        namespace["PUBLIC_SCORE_CONTEXT"] = None
        challenge = {"task-a": {"train": [], "test": [{"input": [[0]]}]}}
        payload = {"task-a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
        phase = work / "public_random15"
        phase.mkdir()
        submission_path = phase / "submission.json"
        records_path = phase / "records.json"
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        checkpoint_sha = hashlib.sha256(raw).hexdigest()
        submission_path.write_text(json.dumps(payload))
        records_path.write_text(json.dumps({
            "metadata": {
                "last_checkpoint_submission_sha256": checkpoint_sha,
                "last_checkpoint_record_count": 1,
            },
            "records": [{"task_id": "task-a", "test_index": 0}],
        }))
        assert namespace["_mirror_submission"](submission_path, challenge) is True
        observation_dir = work / "score_observations"
        assert list(observation_dir.glob("*.submission.json"))
        assert list(observation_dir.glob("*.records.json"))
        assert namespace["STATE"]["submission_checkpoint"]["task_count"] == 1
        assert namespace["STATE"]["public_scorer"]["solver_query_labels_available"] is False
        source = _source()[1]
        assert 'sys.executable, "-I", "-c", PUBLIC_SCORE_WORKER_SOURCE' in source
        assert '"solutions_path_scope": "read only by isolated scorer child"' in source
        assert '"generation_query_labels_read": False' in source
        assert '"solver_query_labels_available": False' in source


def _extract_bundle(generator, directory):
    import io
    import tarfile

    bundle_raw, _plan, _commands, _report = generator.validate_frozen_bundle()
    bundle = Path(directory) / "bundle"
    bundle.mkdir()
    with tarfile.open(fileobj=io.BytesIO(bundle_raw), mode="r:gz") as archive:
        archive.extractall(bundle)
    return bundle


def _run_workspace_admission_probe(generator, bundle, work, model_id):
    result_files = {}
    namespace = {
        "Path": Path,
        "WORK": work,
        "MODEL_ID": model_id,
        "SERVER_PORT": 8042,
        "sys": sys,
        "write_json": lambda name, value: result_files.setdefault(name, value),
    }
    exec(generator.workspace_admission_cpu_probe_source(), namespace)
    return namespace["workspace_admission_cpu_probe"](bundle)


def test_workspace_admission_runs_real_synthetic_evaluator_setup_before_model():
    generator = _load_generator()
    with tempfile.TemporaryDirectory(prefix="arc2026_first_candidate_workspace_admission_") as directory:
        root = Path(directory)
        result = _run_workspace_admission_probe(
            generator,
            _extract_bundle(generator, root),
            root / "work",
            "qwen38-nvfp4",
        )
        assert result["passed"] is True
        assert result["model_started"] is False
        assert result["root_model_ref"] == "llama.cpp/qwen38-nvfp4"
        assert result["compaction_model_ref"] == "llama.cpp/qwen38-nvfp4-compact"
        assert result["provider_model_ids"] == {
            "qwen38-nvfp4": "qwen38-nvfp4",
            "qwen38-nvfp4-compact": "qwen38-nvfp4",
        }
        assert result["seed_audit"]["label_free_test_projection"] is True


def test_generated_notebook_workspace_admission_probe_is_the_exercised_source():
    generator = _load_generator()
    source = _source()[1]
    tree = ast.parse(source)
    node = next(
        item for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == "workspace_admission_cpu_probe"
    )
    with tempfile.TemporaryDirectory(prefix="arc2026_notebook_workspace_probe_") as work_directory:
        namespace = {
            "Path": Path,
            "WORK": Path(work_directory),
            "MODEL_ID": "qwen38-nvfp4",
            "SERVER_PORT": 8042,
            "sys": sys,
            "write_json": lambda _name, _value: None,
        }
        exec(compile(ast.Module(body=[node], type_ignores=[]), "generated-notebook-probe", "exec"), namespace)
        with tempfile.TemporaryDirectory(prefix="arc2026_notebook_workspace_bundle_") as directory:
            result = namespace["workspace_admission_cpu_probe"](
                _extract_bundle(generator, Path(directory))
            )
    assert result["passed"] is True
    assert result["model_started"] is False
    assert result["root_model_ref"] == "llama.cpp/qwen38-nvfp4"


def test_workspace_admission_rejects_old_notebook_alias_before_model():
    generator = _load_generator()
    with tempfile.TemporaryDirectory(prefix="arc2026_first_candidate_workspace_bad_alias_") as directory:
        root = Path(directory)
        bundle = _extract_bundle(generator, root)
        try:
            _run_workspace_admission_probe(
                generator,
                bundle,
                root / "work",
                "qwen38-l4-tp4-context262144-v2",
            )
        except ValueError as exc:
            assert "bound to 'qwen38-nvfp4'" in str(exc)
        else:
            raise AssertionError("old notebook-local model alias was admitted")


def test_all_worker_routing_errors_are_infrastructure_failure_even_on_zero_exit():
    generator = _load_generator()
    namespace = {"Path": Path, "json": json}
    exec(generator.fixed_main_source(), namespace)
    with tempfile.TemporaryDirectory(prefix="arc2026_first_candidate_infra_classification_") as directory:
        phase = Path(directory)
        rows = [
            {
                "task_id": "task-a",
                "test_index": 0,
                "error": "fallback worker failed: RoutingIdentityError: root alias is not bound",
                "source_written": False,
                "audit": {"protocol_clean": False},
            },
            {
                "task_id": "task-b",
                "test_index": 0,
                "error": "fallback worker failed: RoutingIdentityError: root alias is not bound",
                "source_written": False,
                "audit": {"protocol_clean": False},
            },
        ]
        (phase / "records.json").write_text(json.dumps({"records": rows}))
        result = namespace["_classify_all_worker_infrastructure_failure"](
            phase,
            {"task-a": {"test": [{"input": [[1]]}]}, "task-b": {"test": [{"input": [[2]]}]}},
        )
        assert result["all_workers_infrastructure_failed"] is True
        assert result["reason"] == "all_query_workers_failed_before_source_delivery"
