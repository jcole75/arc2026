from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import nbformat
import pytest
import torch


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

    assert "TOTAL_RUN_SECONDS = 12 * 3600" in cell3
    assert "'TOTAL_RUN_SECONDS': 43200" in guard
    assert metadata["run_id"] == builder.RUN_ID
    assert metadata["hidden_max_seconds"] == 11 * 3600 + 45 * 60
    assert metadata["visible_max_seconds"] == 7200.0
    assert metadata["task_order_policy"]["query_labels_read"] is False
    assert "def is_unattempted(task_id):" in runtime
    assert "def task_priority_key(task_id):" in runtime
    assert "original_hole_order[task_id]" in runtime
    assert "random.Random(20260909).shuffle(hole_ids)" not in runtime
    assert '"task_order_policy": "unattempted-multi-test-count-descending"' in runtime
    assert '"--tensor-parallel-size", "4"' in runtime
    assert "VISIBLE_FAST_COMPLETE" in guard

    # Fast visible preflight assertions (protecting Kaggle weekly GPU quota)
    cell2 = source(notebook, 2)
    assert 'if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):' in cell2
    assert "if _EARLY_CLOCK_PATH.is_file():" in cell2

    assert "TRAIN_AUG_EXACT_COUNT: Optional[int] = None" in cell3
    assert "INFERENCE_AUG_EXACT_COUNT: Optional[int] = None" in cell3
    assert "RESCORE_AUG_EXACT_COUNT: Optional[int] = None" in cell3

    cell12 = source(notebook, 12)
    assert "if not CFG.is_rerun():" in cell12
    assert "nvarc_primary_process_receipt.json" in cell12

    cell13 = source(notebook, 13)
    assert "if CFG.is_rerun():" in cell13

    cell15 = source(notebook, 15)
    assert "if CFG.is_rerun():" in cell15

    cell16 = source(notebook, 16)
    assert "if CFG.is_rerun():" in cell16

    assert "if remaining() < 4200:" in runtime
    assert 'STATE["status"] = "visible_structural_preflight_only"' in runtime

    # MTP verification
    spec_config = metadata["server_protocol"]["speculative_config"]
    assert spec_config["method"] == "mtp"
    assert spec_config["num_speculative_tokens"] == 2
    assert '"method": "mtp"' in runtime or '"method":"mtp"' in runtime

    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"
    assert notebook["metadata"]["kaggle"]["isInternetEnabled"] is False


def test_python312_sorokin_sanitization_is_present_across_all_entry_points():
    notebook = builder.build_notebook()
    cell2 = source(notebook, 2)
    cell3 = source(notebook, 3)
    cell7 = source(notebook, 7)
    cell9 = source(notebook, 9)
    cell11 = source(notebook, 11)
    cell12 = source(notebook, 12)

    # All entry points must sanitize against sorokin cp311 c-extensions shadowing cp312 torch/numpy
    for text, name in [(cell2, "cell2"), (cell3, "cell3"), (cell7, "cell7"), (cell9, "cell9"), (cell12, "cell12")]:
        assert "pip_install_unsloth_flash_patch" in text, f"sanitization missing in {name}"
        assert "sys.path[:] = _other + _sorokin" in text or "sys.path[:] = _system + _sorokin" in text, f"sys.path reordering missing in {name}"
        assert "builtins.__import__" not in text, f"hooked import present in {name}"
        assert "torchao" in text, f"torchao suppression missing in {name}"
        assert "import peft" not in text, f"premature peft import present in {name}"

    # Cell 11 must check settings.py, starter.py, and run_all.py hashes
    for name in ["settings.py", "starter.py", "run_all.py"]:
        assert f"'{name}':" in cell11, f"runtime hash check missing for {name}"

    # Ensure starter.py sets CUDA_VISIBLE_DEVICES before apply_runtime_environment in local_worker
    idx_dev = cell7.index('os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)')
    idx_env = cell7.index("CFG.apply_runtime_environment()")
    assert idx_dev < idx_env, "CUDA_VISIBLE_DEVICES must be set before apply_runtime_environment in starter.py"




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


def test_training_arguments_and_arc_solver_patches_present():
    notebook = builder.build_notebook()
    cell7 = source(notebook, 7)
    cell11 = source(notebook, 11)

    assert "arc_solver.make_train_args = _clean_mta" in cell7
    assert 'd.pop("half_precision_backend", None)' in cell7
    assert 'd.pop("no_cuda", None)' in cell7
    assert "trl.SFTConfig.__init__ = _clean_sft_init" in cell7
    assert "transformers.TrainingArguments.__init__ = _clean_ta_init" in cell7

    # Ensure canonical arc_solver.py hash is preserved in cell 11
    assert "'arc_solver.py': ['a1908497aca673ad77681c96fff1e515c866e0429104cdf41bcb0a9e0a05345e', 'b095238093c13e7f424d82bfb618549d526fa737807f91255aad427ec37923bc']" in cell11


def test_compat_attention_fallback_accepts_flash_kwargs_and_fails_closed_on_bad_slots():
    notebook = builder.build_notebook()
    cell2 = source(notebook, 2)
    cell7 = source(notebook, 7)
    runtime = source(notebook, 17)

    for text in (cell2, cell7):
        assert "softmax_scale=None, dropout_p=0.0, **kwargs" in text
        assert "GQA head count is not divisible by KV head count" in text
        assert "attention_kwargs[\"scale\"]" in text or "attention_kwargs['scale']" in text
        assert "q_pos = torch.arange(q_len, device=q.device) + (kv_len - q_len)" in text
        assert "attention_kwargs[\"attn_mask\"] = allowed" in text or "attention_kwargs['attn_mask'] = allowed" in text
        assert "elif causal and q_len == 1 and left < 0 and right < 0:" in text
        assert "use_native_gqa = gqa_repeat is not None" in text
        assert "enable_gqa" in text
    assert 'locals().get("_uq3")' in cell7
    assert 'locals().get("_ul")' in cell7
    assert '_STARTER_FALLBACK_FLASH_ATTN = globals().get' in cell7
    assert '"shim_copy_max_abs_error"' in cell7
    assert '"all_false_row_max_abs_error"' in cell7
    assert '_worker_out[:, : _q_len - _kv_len].abs()' in cell7

    # A malformed worker row must be treated as attempted/unsafe instead of
    # being dropped by a filtered generator expression (which would make
    # all-malformed rows vacuously unattempted).
    assert "if not isinstance(task_rows, list) or any(not isinstance(row, dict) for row in task_rows):" in runtime
    task_rows = [{"kept": [], "attempt_1": {"occurrences": 0}, "attempt_2": {"occurrences": 0}}]

    def is_unattempted(rows):
        if not rows:
            return True
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            return False
        return all(
            len(row.get("kept", [])) == 0
            and all(row.get(att, {}).get("occurrences", 0) == 0 for att in ("attempt_1", "attempt_2"))
            for row in rows
        )

    assert is_unattempted(task_rows) is True
    assert is_unattempted(["malformed"]) is False


def test_compat_attention_fallback_matches_bottom_right_sdpa_for_decode_and_window():
    notebook = builder.build_notebook()
    tree = ast.parse(source(notebook, 2))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_fallback_flash_attn_func"
    )
    namespace = {"torch": torch, "_F": torch.nn.functional}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "fallback_flash_attn", "exec"), namespace)
    fallback = namespace["_fallback_flash_attn_func"]

    def reference(q, k, v, *, causal, window_size=(-1, -1)):
        q_sdpa = q.transpose(1, 2)
        k_sdpa = k.transpose(1, 2).repeat_interleave(2, dim=1)
        v_sdpa = v.transpose(1, 2).repeat_interleave(2, dim=1)
        q_len, kv_len = q_sdpa.shape[-2], k_sdpa.shape[-2]
        left, right = window_size
        kwargs = {"dropout_p": 0.0}
        if causal and q_len == kv_len and left < 0 and right < 0:
            kwargs["is_causal"] = True
        elif causal or left >= 0 or right >= 0:
            q_pos = torch.arange(q_len) + (kv_len - q_len)
            k_pos = torch.arange(kv_len)
            allowed = torch.ones((q_len, kv_len), dtype=torch.bool)
            if causal:
                allowed &= k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
            if left >= 0:
                allowed &= k_pos.unsqueeze(0) >= (q_pos - left).unsqueeze(1)
            if right >= 0:
                allowed &= k_pos.unsqueeze(0) <= (q_pos + right).unsqueeze(1)
            kwargs.update(attn_mask=allowed, is_causal=False)
        return torch.nn.functional.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa, **kwargs
        ).transpose(1, 2)

    torch.manual_seed(7)
    for q_len, kv_len, window_size, causal in (
        (1, 4, (-1, -1), True),  # cached single-token decode, bottom-right causal
        (2, 5, (-1, -1), True),  # chunked decode
        (4, 1, (-1, -1), True),  # bottom-right mask has leading zero rows
        (2, 5, (1, 0), True),    # causal local window
        (2, 5, (-1, -1), False),  # non-causal cross attention
    ):
        q = torch.randn(1, q_len, 4, 8)
        k = torch.randn(1, kv_len, 2, 8)
        v = torch.randn(1, kv_len, 2, 8)
        actual = fallback(q, k, v, causal=causal, window_size=window_size, dropout_p=0.0)
        expected = reference(q, k, v, causal=causal, window_size=window_size)
        assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)

    calls = []
    original_sdpa = torch.nn.functional.scaled_dot_product_attention

    def recording_sdpa(*args, **kwargs):
        calls.append(kwargs.copy())
        return original_sdpa(*args, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = recording_sdpa
    try:
        fallback(
            torch.randn(1, 1, 4, 8),
            torch.randn(1, 4, 2, 8),
            torch.randn(1, 4, 2, 8),
            causal=True,
            window_size=(-1, -1),
            dropout_p=0.0,
        )
    finally:
        torch.nn.functional.scaled_dot_product_attention = original_sdpa
    assert calls[-1].get("is_causal") is False
    assert "attn_mask" not in calls[-1]
    assert calls[-1].get("enable_gqa") is True

    q = torch.randn(1, 1, 3, 8)
    k = torch.randn(1, 4, 2, 8)
    v = torch.randn(1, 4, 2, 8)
    with pytest.raises(ValueError, match="GQA head count"):
        fallback(q, k, v, causal=True)


def test_visible_runner_resolves_challenges_and_writes_valid_submission(tmp_path):
    notebook = builder.build_notebook()
    cell11 = source(notebook, 11)
    assert "VISIBLE_FAST_COMPLETE" in cell11
    assert "p = Path(CFG.challenges_path())" in cell11

    # Extract the runner code written by Cell 11
    marker = "Path(\"run_all.py\").write_text('"
    start_idx = cell11.index(marker) + len(marker)
    end_idx = cell11.index("')", start_idx)
    raw_code_escaped = cell11[start_idx:end_idx]
    runner_code = ast.literal_eval("'" + raw_code_escaped + "'")

    # Set up dummy environment to test execution of the runner
    challenges = {
        "task_abc": {"test": [{"input": [[1]], "output": [[2]]}]},
        "task_def": {"test": [{"input": [[3]], "output": [[4]]}, {"input": [[5]], "output": [[6]]}]},
    }
    comp_dir = tmp_path / "competitions/arc-prize-2026-arc-agi-2"
    comp_dir.mkdir(parents=True)
    chal_file = comp_dir / "arc-agi_evaluation_challenges.json"
    chal_file.write_text(json.dumps(challenges))

    settings_file = tmp_path / "settings.py"
    settings_file.write_text(
        f'SUBMISSION_PATH = "submission.json"\n'
        f'def challenges_path(): return {str(chal_file)!r}\n'
    )

    run_all_file = tmp_path / "run_all.py"
    run_all_file.write_text(runner_code)

    res = subprocess.run(
        [sys.executable, str(run_all_file)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"run_all failed: {res.stderr}"
    assert "VISIBLE_FAST_COMPLETE" in res.stdout

    sub_file = tmp_path / "submission.json"
    assert sub_file.is_file()
    sub = json.loads(sub_file.read_text())
    assert set(sub.keys()) == {"task_abc", "task_def"}
    assert len(sub["task_abc"]) == 1
    assert len(sub["task_def"]) == 2
    assert sub["task_abc"][0] == {"attempt_1": [[0]], "attempt_2": [[0]]}
