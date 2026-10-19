from __future__ import annotations

import ast
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import textwrap

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from arcsmith_nvarc_inference_receipts_20260926 import (  # noqa: E402
    _RECEIPT_HELPERS,
    RECEIPT_SCHEMA,
    patch_arc_solver_source,
)


MINI_FROZEN_SOLVER = '''
import os
import time
from collections import defaultdict

class CFG:
    INFERENCE_HEALTH_DIR = os.environ["NVARC_INFERENCE_HEALTH_DIR"]

def process_group(rank, group_keys, arc_test_set, model, tokenizer, default_weights,
                  collator, formatter, max_new_tokens, max_score, end_time):
    group_label = ",".join(group_keys)
    decoded_by_subkey = defaultdict(list)
    batches = [["task_0.permute0"]]
    def group_timed_out():
        return bool(model.get("timeout"))
    for batch_index, subkeys in enumerate(batches):
        if group_timed_out():
            break
        dfs_result = inference_turbo_dfs(model, subkeys, max_new_tokens, max_score, end_time)
        for subkey_id, scored_beams in dfs_result:
            subkey = subkeys[subkey_id]
            for beam_score, beam_tokens in scored_beams:
                if not isinstance(beam_tokens, list) or not beam_tokens:
                    continue
                decoded_by_subkey[subkey].append({
                    "beam_score": beam_score,
                    "solution": beam_tokens,
                })
    return decoded_by_subkey
'''


def _run_patched(tmp_path, *, dfs, timeout=False):
    source = patch_arc_solver_source(MINI_FROZEN_SOLVER)
    namespace = {"inference_turbo_dfs": dfs}
    exec(compile(source, "mini_frozen_arc_solver.py", "exec"), namespace)
    result = namespace["process_group"](
        2, ["task_0"], None, {"timeout": timeout}, None, None, None, None, 8, 1.6, time_now()
    )
    receipts = sorted(tmp_path.glob("*.json"))
    assert len(receipts) == 1
    return result, json.loads(receipts[0].read_text())


def time_now():
    # The frozen function only carries this through; the fake process does not
    # consult it.  Keeping it explicit avoids mocking the receipt clock.
    import time
    return time.time() + 60


def test_patch_is_ast_selected_idempotent_and_compiles():
    patched = patch_arc_solver_source(MINI_FROZEN_SOLVER)
    assert patched.count("_NvarcInferenceBatchReceipt") == 2
    assert "_nvarc_batch_receipt.mark_inference_started(max_score, end_time)" in patched
    assert patch_arc_solver_source(patched) == patched
    compile(patched, "patched_arc_solver.py", "exec")


def test_empty_dfs_is_completed_zero_candidate_not_missing_or_error(tmp_path, monkeypatch):
    monkeypatch.setenv("NVARC_INFERENCE_HEALTH_DIR", str(tmp_path))

    def empty_dfs(*args):
        return []

    result, receipt = _run_patched(tmp_path, dfs=empty_dfs)
    assert result == defaultdict(list)
    assert receipt["schema"] == RECEIPT_SCHEMA
    assert receipt["status"] == "completed"
    assert receipt["inference_started"] is True
    assert receipt["planned_count"] == 1
    assert receipt["completed_count"] == 1
    assert receipt["with_candidates_count"] == 0
    assert receipt["query_results"] == [{
        "subkey": "task_0.permute0",
        "base_key": "task_0",
        "beam_count": 0,
        "decoded_candidate_count": 0,
        "valid_grid_count": 0,
        "empty_reason": "no_complete_sequence_returned",
    }]
    assert receipt["max_score"] == 1.6
    assert receipt["error"] is None


def test_timeout_before_dfs_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("NVARC_INFERENCE_HEALTH_DIR", str(tmp_path))

    def should_not_run(*args):
        raise AssertionError("DFS must not run after timeout")

    result, receipt = _run_patched(tmp_path, dfs=should_not_run, timeout=True)
    assert result == defaultdict(list)
    assert receipt["status"] == "skipped"
    assert receipt["inference_started"] is False
    assert receipt["completed_count"] == 0
    assert receipt["with_candidates_count"] == 0
    assert receipt["error"] is None


def test_dfs_exception_is_error_and_is_not_completed(tmp_path, monkeypatch):
    monkeypatch.setenv("NVARC_INFERENCE_HEALTH_DIR", str(tmp_path))

    def failing_dfs(*args):
        raise RuntimeError("synthetic decoder failure")

    with pytest.raises(RuntimeError, match="synthetic decoder failure"):
        _run_patched(tmp_path, dfs=failing_dfs)
    receipts = list(tmp_path.glob("*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt["status"] == "error"
    assert receipt["inference_started"] is True
    assert receipt["completed_count"] == 0
    assert receipt["error"] == "RuntimeError: synthetic decoder failure"


def test_successful_grid_reports_beam_and_valid_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("NVARC_INFERENCE_HEALTH_DIR", str(tmp_path))

    def one_grid(*args):
        return [(0, [(0.25, [[1, 2], [3, 4]])])]

    result, receipt = _run_patched(tmp_path, dfs=one_grid)
    assert result["task_0.permute0"][0]["solution"] == [[1, 2], [3, 4]]
    assert receipt["status"] == "completed"
    assert receipt["completed_count"] == 1
    assert receipt["query_results"][0]["beam_count"] == 1
    assert receipt["query_results"][0]["decoded_candidate_count"] == 1
    assert receipt["query_results"][0]["valid_grid_count"] == 1
    assert receipt["query_results"][0]["empty_reason"] is None


def test_raw_beam_rejected_by_formatter_is_still_completed_and_visible(tmp_path, monkeypatch):
    monkeypatch.setenv("NVARC_INFERENCE_HEALTH_DIR", str(tmp_path))

    def malformed_grid(*args):
        return [(0, [(0.25, "not-a-grid")])]

    result, receipt = _run_patched(tmp_path, dfs=malformed_grid)
    assert result == defaultdict(list)
    assert receipt["status"] == "completed"
    assert receipt["completed_count"] == 1
    assert receipt["with_candidates_count"] == 0
    assert receipt["query_results"][0]["beam_count"] == 1
    assert receipt["query_results"][0]["decoded_candidate_count"] == 0
    assert receipt["query_results"][0]["valid_grid_count"] == 0
    assert receipt["query_results"][0]["empty_reason"] == "no_valid_grid"


def _load_exact_frozen_solver_source():
    frozen = ROOT / "work/arcsmith_score625_audit_20260925/execution_v12_output/frozen_nvarc/arc_solver.py"
    if frozen.is_file():
        return frozen.read_text(encoding="utf-8")
    notebook = ROOT / "notebooks/arc2026-nvarc-arcsmith-execution-clock-repair-20260926.ipynb"
    if not notebook.is_file():
        pytest.skip("immutable v12 NVARC source is unavailable")
    payload = json.loads(notebook.read_text(encoding="utf-8"))
    for cell in payload["cells"]:
        lines = cell.get("source", [])
        text = "".join(lines) if isinstance(lines, list) else str(lines)
        if text.startswith("%%writefile ") and text.splitlines()[0].endswith("arc_solver.py"):
            return text.split("\n", 1)[1]
    raise AssertionError("exact frozen NVARC arc_solver.py cell was not found")


def _extract_inference_batch_block(source):
    patched = patch_arc_solver_source(source)
    tree = ast.parse(patched)
    process_group = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "process_group"
    )
    loop = next(
        node for node in ast.walk(process_group)
        if isinstance(node, ast.For)
        and isinstance(node.iter, ast.Call)
        and isinstance(node.iter.func, ast.Name)
        and node.iter.func.id == "enumerate"
        and len(node.iter.args) == 1
        and isinstance(node.iter.args[0], ast.Name)
        and node.iter.args[0].id == "batches"
    )
    return textwrap.dedent(ast.get_source_segment(patched, loop))


class _ExactFakeInferenceMode:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _ExactFakeTorch:
    @staticmethod
    def inference_mode():
        return _ExactFakeInferenceMode()


class _ExactFakeDataset:
    def get(self, subkey, formatter):
        return {"input": "grid"}


class _ExactFakeTokenizer:
    @staticmethod
    def encode(value):
        return [1, 2]


class _ExactFakeFormatter:
    def __init__(self, *, valid):
        self.valid = valid

    def convert_tokens_to_array(self, tokens):
        return [[1, 2], [3, 4]] if self.valid else None


class _ExactFakePuzzle:
    @staticmethod
    def invert_mod(array, subkey, inv_perm=True):
        return array


def _run_exact_frozen_batch(
    tmp_path,
    dfs_result,
    *,
    formatter_valid=False,
    timeout=False,
    deadline_seconds=60,
    dfs_delay=0,
):
    source = _load_exact_frozen_solver_source()
    batch_block = _extract_inference_batch_block(source)
    wrapper = """
def _run_exact_batch(dfs_result, formatter_valid, timeout, deadline_seconds, dfs_delay):
    rank = 0
    group_keys = ["task_0"]
    group_label = "task_0"
    group_start = time.time()
    group_end_time = time.time() + deadline_seconds
    end_time = group_end_time
    max_new_tokens = 8
    max_score = 1.6
    batches = [["task_0.permute0"]]
    decoded_by_subkey = defaultdict(list)
    model_scores_cache = {}
    inference_score_bank = defaultdict(list)
    model = {"timeout": timeout}
    tokenizer = _ExactFakeTokenizer()
    eval_ds = _ExactFakeDataset()
    formatter = _ExactFakeFormatter(valid=formatter_valid)
    puzzle_ds_multi = _ExactFakePuzzle()
    CFG.KGMON_RESCORING_MODE = "inference"
    def group_timed_out():
        return bool(model["timeout"])
    def inference_turbo_dfs(*args):
        if dfs_delay:
            time.sleep(dfs_delay)
        return dfs_result
    def flush_decoded(*args):
        return None
    with torch.inference_mode():
""" + textwrap.indent(batch_block, "        ") + "\n    return decoded_by_subkey\n"
    namespace = {
        "CFG": type("Config", (), {"INFERENCE_HEALTH_DIR": str(tmp_path)})(),
        "defaultdict": defaultdict,
        "os": os,
        "time": __import__("time"),
        "torch": _ExactFakeTorch(),
        "_ExactFakeTokenizer": _ExactFakeTokenizer,
        "_ExactFakeDataset": _ExactFakeDataset,
        "_ExactFakeFormatter": _ExactFakeFormatter,
        "_ExactFakePuzzle": _ExactFakePuzzle,
    }
    exec(compile(_RECEIPT_HELPERS, "receipts.py", "exec"), namespace)
    exec(compile(wrapper, "exact_frozen_batch.py", "exec"), namespace)
    return namespace["_run_exact_batch"](
        dfs_result, formatter_valid, timeout, deadline_seconds, dfs_delay
    )


def test_exact_frozen_v12_batch_block_records_empty_completion(tmp_path):
    result = _run_exact_frozen_batch(tmp_path, [], formatter_valid=False)
    assert result == defaultdict(list)
    receipt = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert receipt["status"] == "completed"
    assert receipt["completed_count"] == 1
    assert receipt["query_results"][0]["beam_count"] == 0
    assert receipt["query_results"][0]["valid_grid_count"] == 0


def test_exact_frozen_v12_batch_block_separates_invalid_grid(tmp_path):
    result = _run_exact_frozen_batch(
        tmp_path, [(0, [(0.25, ["malformed"])])], formatter_valid=False
    )
    assert result == defaultdict(list)
    receipt = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert receipt["status"] == "completed"
    assert receipt["completed_count"] == 1
    assert receipt["query_results"][0]["beam_count"] == 1
    assert receipt["query_results"][0]["decoded_candidate_count"] == 0
    assert receipt["query_results"][0]["valid_grid_count"] == 0


def test_exact_frozen_v12_batch_block_marks_timeout_skip(tmp_path):
    _run_exact_frozen_batch(tmp_path, [], timeout=True)
    receipt = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert receipt["status"] == "skipped"
    assert receipt["completed_count"] == 0


def test_exact_frozen_v12_batch_block_marks_inference_deadline_timeout(tmp_path):
    _run_exact_frozen_batch(
        tmp_path, [], deadline_seconds=0.01, dfs_delay=0.03
    )
    receipt = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert receipt["status"] == "timed_out"
    assert receipt["partial"] is True
    assert receipt["inference_started"] is True
    assert receipt["completed_count"] == 0
    assert receipt["deadline_reached"] is True
    assert receipt["dfs_hard_cap_possible"] is False
    assert receipt["timeout_reason"] == "group_deadline"


def test_long_call_flags_possible_dfs_cap_without_claiming_a_timeout(tmp_path):
    # Whole-call time includes prefill and cannot prove the DFS-only cap fired.
    # Scale the diagnostic threshold, leaving inference and its cutoff intact.
    source = _load_exact_frozen_solver_source()
    batch_block = _extract_inference_batch_block(source)
    wrapper = """
def _run_exact_batch():
    rank = 0
    group_keys = ["task_0"]
    group_label = "task_0"
    group_end_time = time.time() + 60
    max_new_tokens = 8
    max_score = 1.6
    batches = [["task_0.permute0"]]
    decoded_by_subkey = defaultdict(list)
    model_scores_cache = {}
    inference_score_bank = defaultdict(list)
    model = {"timeout": False}
    tokenizer = _ExactFakeTokenizer()
    eval_ds = _ExactFakeDataset()
    formatter = _ExactFakeFormatter(valid=False)
    puzzle_ds_multi = _ExactFakePuzzle()
    CFG.KGMON_RESCORING_MODE = "inference"
    def group_timed_out():
        return False
    def inference_turbo_dfs(*args):
        time.sleep(0.03)
        return []
    def flush_decoded(*args):
        return None
    with torch.inference_mode():
""" + textwrap.indent(batch_block, "        ") + "\n    return decoded_by_subkey\n"
    namespace = {
        "CFG": type("Config", (), {"INFERENCE_HEALTH_DIR": str(tmp_path)})(),
        "defaultdict": defaultdict,
        "os": os,
        "time": __import__("time"),
        "torch": _ExactFakeTorch(),
        "_ExactFakeTokenizer": _ExactFakeTokenizer,
        "_ExactFakeDataset": _ExactFakeDataset,
        "_ExactFakeFormatter": _ExactFakeFormatter,
        "_ExactFakePuzzle": _ExactFakePuzzle,
    }
    exec(compile(_RECEIPT_HELPERS, "receipts.py", "exec"), namespace)
    namespace["_NvarcInferenceBatchReceipt"].DFS_HARD_TIMEOUT_SECONDS = 0.01
    exec(compile(wrapper, "exact_frozen_hard_cap.py", "exec"), namespace)
    namespace["_run_exact_batch"]()
    receipt = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert receipt["status"] == "completed"
    assert receipt["partial"] is False
    assert receipt["inference_started"] is True
    assert receipt["completed_count"] == 1
    assert receipt["deadline_reached"] is False
    assert receipt["dfs_hard_cap_possible"] is True
    assert receipt["timeout_reason"] is None
