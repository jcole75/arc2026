"""Focused offline checks for the staged first-candidate Kaggle artifact."""

from __future__ import annotations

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
GENERATOR_PATH = ROOT / "scripts/create_opencode_kaggle_first_candidate_thinking_repair_feasibility_20260910.py"
NOTEBOOK = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-first-candidate-thinking-repair-feasibility-20260910.ipynb"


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
    assert kaggle["accelerator"] == "nvidiaL4"
    assert kaggle["kernelRunTimeout"] == 1800
    assert metadata["visible_max_seconds"] == 1800.0
    assert metadata["provider_timeout_seconds"] == 1800
    assert metadata["startup_inclusive"] is True
    assert metadata["public_panel_sha256"] == "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
    assert metadata["empty_baseline_sha256"] == "d79691ee29b4553c62fb626257f03fd46939df717d6bb08b88d236c91a6f9ef4"
    assert source.count("def runner_command(") == 1
    assert source.count("def run_runner(") == 1
    compile(source, str(NOTEBOOK), "exec")


def test_frozen_argv_normalization_and_budget_formula():
    generator = _load_generator()
    bundle_raw, plan, commands = generator.validate_frozen_bundle()
    assert hashlib.sha256(bundle_raw).hexdigest() == "844e80ac1630cfb6c70d41268648779963297c698b90f7a2d6376dfe47ff2509"
    assert plan["external_budget_seconds"] == 990.0
    result = generator.validate_runner_contract(commands)
    assert result["frozen_behavior_flags_preserved"] is True
    assert result["exported_concurrency"] == "15"
    assert result["exported_base_url"] == "http://127.0.0.1:8042"
    _, source = _source()
    assert "phase_deadline = STARTED + MAX_SECONDS - ARCHIVE_RESERVE" in source
    assert 'MAX_SECONDS = float(META["visible_max_seconds"])' in source
    assert 'ARCHIVE_RESERVE = float(META["archive_reserve_seconds"])' in source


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
