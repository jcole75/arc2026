from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import nbformat


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import create_nvarc93k_nvfp4_multitest_first_notebook as builder  # noqa: E402


def source(notebook: dict, index: int) -> str:
    return "".join(notebook["cells"][index].get("source", []))


def test_policy_is_multi_test_first_and_clock_is_bounded():
    notebook = builder.build_notebook()
    cell3 = source(notebook, 3)
    runtime = source(notebook, 17)
    guard = source(notebook, 11)
    constants, _ = builder._literal_assignment(runtime, "CONSTANTS")
    metadata = constants["METADATA"]

    assert "TOTAL_RUN_SECONDS = ENSEMBLE_TOTAL_SECONDS - ENSEMBLE_OPENCODE_RESERVE_SECONDS" in cell3
    assert "'TOTAL_RUN_SECONDS': 22500" in guard
    assert metadata["run_id"] == builder.RUN_ID
    assert metadata["hidden_max_seconds"] == 11 * 3600 + 45 * 60
    assert metadata["task_order_policy"]["query_labels_read"] is False
    assert "def is_unattempted(task_id):" in runtime
    assert "def task_priority_key(task_id):" in runtime
    assert "original_hole_order[task_id]" in runtime
    assert "random.Random(20260909).shuffle(hole_ids)" not in runtime
    assert '"task_order_policy": "unattempted-multi-test-count-descending"' in runtime
    assert '"--tensor-parallel-size", "4"' in runtime
    assert "Path(CFG.challenges_path())" in guard
    assert "VISIBLE_FAST_COMPLETE" not in guard
    assert (
        'Path("/kaggle/input/arc-prize-2026-arc-agi-2/'
        'arc-agi_evaluation_challenges.json").read_text()'
        not in guard
    )

    # Public smoke test execution assertions
    cell2 = source(notebook, 2)
    assert 'if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):' not in cell2
    assert "if _EARLY_CLOCK_PATH.is_file():" in cell2

    assert "TRAIN_AUG_EXACT_COUNT: Optional[int] = None if is_rerun() else 1" in cell3
    assert "INFERENCE_AUG_EXACT_COUNT: Optional[int] = None if is_rerun() else 1" in cell3
    assert "RESCORE_AUG_EXACT_COUNT: Optional[int] = None if is_rerun() else 1" in cell3

    cell12 = source(notebook, 12)
    assert "if not CFG.is_rerun():" not in cell12
    assert "nvarc_primary_process_receipt.json" in cell12

    cell13 = source(notebook, 13)
    assert "if CFG.is_rerun():" not in cell13
    assert "canonical_nvarc_primary_receipt.json" in cell13

    cell15 = source(notebook, 15)
    assert "if CFG.is_rerun():" not in cell15
    assert "allowed = None if CFG.is_rerun() else getattr(CFG, \"EVAL_ONLY_KEYS\", None)" in cell15

    cell16 = source(notebook, 16)
    assert "if CFG.is_rerun():" not in cell16
    assert "allowed = None if CFG.is_rerun() else getattr(CFG, \"EVAL_ONLY_KEYS\", None)" in cell16
    assert "expected_job_ids &= set(allowed)" in cell16

    assert "residual_threshold = 4200 if HIDDEN_RERUN else 180" in runtime
    assert 'STATE["status"] = "visible_structural_preflight_only"' not in runtime

    # MTP verification
    spec_config = metadata["server_protocol"]["speculative_config"]
    assert spec_config["method"] == "mtp"
    assert spec_config["num_speculative_tokens"] == 2
    assert '"method": "mtp"' in runtime or '"method":"mtp"' in runtime

    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"
    assert notebook["metadata"]["kaggle"]["isInternetEnabled"] is False



def test_all_python_cells_remain_parseable():
    notebook = builder.build_notebook()
    nbformat.validate(nbformat.from_dict(notebook))
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        text = source(notebook, index)
        if text.startswith("%%writefile "):
            text = text.split("\n", 1)[1]
        ast.parse(text, filename=f"cell-{index}")


def test_checked_in_notebook_matches_generator():
    subprocess.run([sys.executable, str(Path(builder.__file__))], check=True)
    assert json.loads(builder.OUTPUT.read_text()) == builder.build_notebook()


def test_unattempted_multi_test_priority_order():
    notebook = builder.build_notebook()
    runtime = source(notebook, 17)
    assert "def is_unattempted(task_id):" in runtime
    assert "def task_priority_key(task_id):" in runtime

    # Test the ordering logic directly
    challenges = {
        "unatt_3test": {"test": [{}, {}, {}]},
        "unatt_2test": {"test": [{}, {}]},
        "unatt_1test": {"test": [{}]},
        "att_2test": {"test": [{}, {}]},
        "att_1test_a": {"test": [{}]},
        "att_1test_b": {"test": [{}]},
    }
    slot_payload = {
        "slots": {
            # Unattempted tasks have no kept candidates and 0 occurrences
            "unatt_3test": [{"kept": [], "attempt_1": {"occurrences": 0}, "attempt_2": {"occurrences": 0}}],
            "unatt_2test": [{"kept": [], "attempt_1": {"occurrences": 0}, "attempt_2": {"occurrences": 0}}],
            "unatt_1test": [{"kept": [], "attempt_1": {"occurrences": 0}, "attempt_2": {"occurrences": 0}}],
            # Attempted tasks have kept candidates or occurrences > 0
            "att_2test": [{"kept": [[[1]]], "attempt_1": {"occurrences": 5}, "attempt_2": {"occurrences": 0}}],
            "att_1test_a": [{"kept": [], "attempt_1": {"occurrences": 3}, "attempt_2": {"occurrences": 0}}],
            "att_1test_b": [{"kept": [[[2]]], "attempt_1": {"occurrences": 1}, "attempt_2": {"occurrences": 1}}],
        }
    }
    hole_ids = ["att_1test_a", "unatt_1test", "att_2test", "unatt_3test", "att_1test_b", "unatt_2test"]
    original_hole_order = {task_id: index for index, task_id in enumerate(hole_ids)}

    def is_unattempted(task_id):
        task_rows = slot_payload.get("slots", {}).get(task_id, [])
        if not task_rows:
            return True
        return all(
            len(row.get("kept", [])) == 0
            and all(row.get(att, {}).get("occurrences", 0) == 0 for att in ("attempt_1", "attempt_2"))
            for row in task_rows
            if isinstance(row, dict)
        )

    def task_priority_key(task_id):
        unattempted = is_unattempted(task_id)
        num_tests = len(challenges[task_id].get("test", []))
        if unattempted and num_tests > 1:
            tier = 0
        elif unattempted:
            tier = 1
        elif num_tests > 1:
            tier = 2
        else:
            tier = 3
        return (
            tier,
            -num_tests,
            original_hole_order[task_id],
            task_id,
        )

    sorted_holes = sorted(hole_ids, key=task_priority_key)
    assert sorted_holes == [
        "unatt_3test",   # Tier 0, 3 tests
        "unatt_2test",   # Tier 0, 2 tests
        "unatt_1test",   # Tier 1, 1 test
        "att_2test",     # Tier 2, 2 tests
        "att_1test_a",   # Tier 3, 1 test (came first in original_hole_order)
        "att_1test_b",   # Tier 3, 1 test (came second in original_hole_order)
    ]

