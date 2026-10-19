"""Unit tests for standalone OpenCode multi-test-first Kaggle notebook generator."""
from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks/arc2026-opencode-l4x4-multitest-first-20260917.ipynb"
DIST_NOTEBOOK_PATH = ROOT / "dist/kaggle-kernels/opencode-rlm-l4x4-matched-c8-eval30-hour/opencode-rlm-l4x4-matched-c8-eval30-hour.ipynb"
DIST_META_PATH = ROOT / "dist/kaggle-kernels/opencode-rlm-l4x4-matched-c8-eval30-hour/kernel-metadata.json"


@pytest.fixture(scope="module")
def notebook_payload():
    assert NOTEBOOK_PATH.is_file(), f"Notebook missing: {NOTEBOOK_PATH}"
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def notebook_code(notebook_payload):
    code_cells = [c for c in notebook_payload["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 1, f"Expected 1 code cell, found {len(code_cells)}"
    return "".join(code_cells[0]["source"])


def test_notebook_json_structure(notebook_payload):
    assert notebook_payload["nbformat"] == 4
    assert len(notebook_payload["cells"]) == 2
    assert notebook_payload["cells"][0]["cell_type"] == "markdown"
    assert notebook_payload["cells"][1]["cell_type"] == "code"
    meta = notebook_payload["metadata"]
    assert "arc2026_opencode_multitest_first" in meta
    kaggle_meta = meta["kaggle"]
    assert kaggle_meta["accelerator"] == "nvidiaL4"
    assert kaggle_meta["isGpuEnabled"] is True
    assert kaggle_meta["isInternetEnabled"] is False


def test_notebook_syntax(notebook_code):
    tree = ast.parse(notebook_code)
    assert tree is not None
    compile(notebook_code, "<opencode-multitest-first>", "exec")


def test_rerun_gate_and_time_budgets(notebook_code):
    assert 'os.getenv("KAGGLE_IS_COMPETITION_RERUN"' in notebook_code
    assert 'raise RuntimeError("private diagnostic refuses competition rerun")' not in notebook_code
    assert 'len(attached) != 120' not in notebook_code
    assert 'len(attached) == 120' not in notebook_code
    assert 'attached evaluation prefix differs from frozen panel' not in notebook_code
    assert 'frozen panel digest changed inside Kaggle' not in notebook_code
    assert 'unknown KAGGLE_IS_COMPETITION_RERUN value' not in notebook_code
    assert 'competition mode gate disagrees' not in notebook_code
    assert 'competition attachment filename failed the split gate' not in notebook_code
    assert 'test pair contains a label or extra field' not in notebook_code
    assert 'HIDDEN_RERUN = _RERUN_ENV not in {"", "0", "false", "no", "off"}' in notebook_code
    assert 'MAX_SECONDS = float(META["hidden_max_seconds"] if HIDDEN_RERUN else META["visible_max_seconds"])' in notebook_code

    # Extract metadata dictionary from CONSTANTS
    constants_start = notebook_code.index("CONSTANTS = {")
    constants_end = notebook_code.index("\nMETA = CONSTANTS")
    constants_dict = eval(notebook_code[constants_start + len("CONSTANTS = "):constants_end])
    meta = constants_dict["METADATA"]
    assert meta["hidden_max_seconds"] == 42300.0  # 11h 45m
    assert meta["hidden_archive_reserve_seconds"] == 600.0  # 10m
    assert meta["visible_max_seconds"] == 3480.0  # 58m
    assert meta["visible_archive_reserve_seconds"] == 180.0  # 3m
    assert meta["hidden_rerun_enabled"] is True
    assert meta["concurrency"] == 8
    assert meta["task_order_policy"] == "multi-test-first"


def test_multi_test_first_task_ordering(notebook_code):
    assert "def task_sort_key(task_id):" in notebook_code
    assert "num_tests = len(challenges[task_id].get(\"test\", []))" in notebook_code
    assert "return (-num_tests, task_id)" in notebook_code

    # Verify task sorting behavior on synthetic challenge dict
    challenges = {
        "single_a": {"test": [{"input": [[1]]}]},
        "multi_3": {"test": [{"input": [[1]]}, {"input": [[2]]}, {"input": [[3]]}]},
        "single_b": {"test": [{"input": [[1]]}]},
        "multi_2": {"test": [{"input": [[1]]}, {"input": [[2]]}]},
    }
    def task_sort_key(task_id):
        num_tests = len(challenges[task_id].get("test", []))
        return (-num_tests, task_id)

    ordered = sorted(challenges.keys(), key=task_sort_key)
    assert ordered == ["multi_3", "multi_2", "single_a", "single_b"]


def test_runner_command_and_concurrency(notebook_code):
    assert '"--job-order", "multi-test-first"' in notebook_code
    assert 'set_after("--concurrency", concurrency)' in notebook_code
    assert '"--proot-rlm-bridge"' in notebook_code
    assert '"--proot-allow-bash"' in notebook_code
    assert '"--model-id", MODEL_ID' in notebook_code
    assert 'start_capture_proxy()' in notebook_code


def test_vllm_server_dynamic_kv_cache(notebook_code):
    assert '"--gpu-memory-utilization", "0.90"' in notebook_code
    assert '"--kv-cache-memory-bytes"' not in notebook_code
    assert '"--max-num-batched-tokens", "8192"' in notebook_code
    assert '"--tensor-parallel-size", "4"' in notebook_code


def test_bundle_integrity(notebook_code):
    constants_start = notebook_code.index("CONSTANTS = {")
    constants_end = notebook_code.index("\nMETA = CONSTANTS")
    constants_dict = eval(notebook_code[constants_start + len("CONSTANTS = "):constants_end])
    bundle_b64 = constants_dict["BUNDLE_B64"]
    raw = gzip.decompress(base64.b64decode(bundle_b64))

    # Read tar archive in memory and verify SHA256SUMS
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        members = {m.name: m for m in tar.getmembers()}
        assert "SHA256SUMS" in members
        assert "scripts/run_nvarc_opencode_fallback.py" in members

        sums_content = tar.extractfile(members["SHA256SUMS"]).read().decode("utf-8")
        for line in sums_content.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            expected_sha, name = parts
            assert name in members, f"File {name} listed in SHA256SUMS missing from tar"
            file_bytes = tar.extractfile(members[name]).read()
            actual_sha = hashlib.sha256(file_bytes).hexdigest()
            assert actual_sha == expected_sha, f"Hash mismatch for {name}: {actual_sha} != {expected_sha}"

        # Verify fallback script has multi-test-first support
        fallback_bytes = tar.extractfile(members["scripts/run_nvarc_opencode_fallback.py"]).read().decode("utf-8")
        assert 'if policy == "multi-test-first":' in fallback_bytes
        assert 'choices=("challenge", "visible-sjf", "multi-test-first")' in fallback_bytes


def test_dist_metadata_and_sync():
    assert DIST_META_PATH.is_file()
    assert DIST_NOTEBOOK_PATH.is_file()

    meta = json.loads(DIST_META_PATH.read_text(encoding="utf-8"))
    assert meta["id"] == "jcole75/opencode-rlm-l4x4-matched-c8-eval30-hour"
    assert meta["code_file"] == DIST_NOTEBOOK_PATH.name
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is False
    assert meta["machine_shape"] == "NvidiaL4"
    assert "jcole75/qwen38-27b-nvfp4-hf-snapshot" in meta["dataset_sources"]
    assert "jcole75/qwen38-vllm0271-cu130-packs-20260822bm" in meta["dataset_sources"]
    assert "jcole75/arc2026-qwen38-opencode-runtime" in meta["dataset_sources"]
    assert "arc-prize-2026-arc-agi-2" in meta["competition_sources"]

    # Check that dist notebook matches generated notebook
    assert hashlib.sha256(NOTEBOOK_PATH.read_bytes()).hexdigest() == hashlib.sha256(DIST_NOTEBOOK_PATH.read_bytes()).hexdigest()
