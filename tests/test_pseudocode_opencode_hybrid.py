import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_20260906"
RUNTIME_V2 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v2_20260906"
RUNTIME_V3 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v3_20260906"
RUNTIME_V4 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v4_20260906"
RUNTIME_V31 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v31_20260906"
RUNTIME_V34 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v34_20260906"
RUNTIME_V35 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v35_mixed_20260906"
RUNTIME_V38 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v38_9b_promptfix_20260906"
RUNTIME_V39 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v39_9b_directonly_20260906"
RUNTIME_V40 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v40_9b_outer_airv_20260906"
RUNTIME_V41 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v41_9b_outer_airv_no_failed_fallback_20260906"
RUNTIME_V42 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v42_9b_outer_airv_unbounded_20260906"
RUNTIME_V43 = ROOT / "eval_out/opencode_pseudocode_opencode_runtime_v43_9b_outer_airv_unverified_focus_20260906"
RUNTIME_V45 = ROOT / "eval_out/opencode_pseudocode_joint_runtime_v45_9b_distill_20260906"
RUNTIME_V51 = ROOT / "eval_out/opencode_pseudocode_joint_runtime_v51_bounded_outer_airv_20260907"
QWEN9B_BUNDLE = ROOT / "eval_out/opencode_qwen35_9b_comparison_20260906"


def load_protocol():
    path = RUNTIME / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME))
    spec = importlib.util.spec_from_file_location("hybrid_protocol_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pseudocode_handoff_prompts_are_short_and_format_safely():
    protocol = load_protocol()
    assert protocol.PSEUDOCODE_PREPASS_PROMPT.startswith("Figure out the transformation")
    assert "explorer-definer-refiner" not in protocol.PSEUDOCODE_PREPASS_PROMPT
    rendered = protocol.PSEUDOCODE_GUIDED_SOLVER_PROMPT.format(pseudocode="COPY EACH ROW")
    assert "COPY EACH ROW" in rendered
    assert '{"training_verified": true}' in rendered
    assert "fallible proposal" in rendered
    source = (RUNTIME / "scripts/eval_opencode_precommit_reconcile_arc2.py").read_text()
    assert "pseudocode prepass produced no visible pseudocode" in source


def test_runner_exposes_pseudocode_prepass_flag():
    result = subprocess.run(
        [sys.executable, str(RUNTIME / "scripts/run_nvarc_opencode_fallback.py"), "--help"],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--pseudocode-prepass" in result.stdout


def test_v38_pseudocode_prompt_has_query_inputs_without_answer_slots():
    path = RUNTIME_V38 / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V38))
    spec = importlib.util.spec_from_file_location("hybrid_protocol_v38_test", path)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]]}],
    }
    prompt = protocol.build_pseudocode_user_prompt(task, board_encoding="lowercase")
    assert "Example 1 output" in prompt
    assert "Query input 0" in prompt
    assert "Test output" not in prompt
    assert "Query output" not in prompt


def test_v39_exposes_direct_seed_only_mode():
    result = subprocess.run(
        [sys.executable, str(RUNTIME_V39 / "scripts/run_nvarc_opencode_fallback.py"), "--help"],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--pseudocode-seed-only" in result.stdout
    source = (RUNTIME_V39 / "scripts/eval_opencode_precommit_reconcile_arc2.py").read_text()
    assert '"reason": "pseudocode_seed_only"' in source
    assert "if not pseudocode_seed_only and not complete_valid_code_result" in source


def test_v41_failed_seed_suppresses_discarded_direct_answer_calls():
    path = RUNTIME_V41 / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V41))
    spec = importlib.util.spec_from_file_location("hybrid_protocol_v41_test", path)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    task = {"test": [{"input": [[1]]}]}
    with patch.object(protocol, "run_direct_primary_candidate", side_effect=AssertionError("must not run")), \
         patch.object(protocol, "run_direct_second_candidate", side_effect=AssertionError("must not run")):
        first, second, _, _, finalization = protocol._finalize_submission_attempts(
            task=task, code_candidates=None, precommits=None, code_error="training failed",
            args=SimpleNamespace(), stages=[], require_two_candidates=False,
            allow_direct_fallback=False,
        )
    assert first == [None]
    assert second == [None]
    assert finalization["direct_fallback_suppressed"] is True
    assert finalization["primary_guess_request_ran"] is False
    assert finalization["replacement_request_ran"] is False


def test_v40_outer_airv_requires_training_verified_candidate():
    path = RUNTIME_V40 / "scripts/run_nvarc_opencode_fallback.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V40))
    spec = importlib.util.spec_from_file_location("outer_airv_v40_test", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    query_specs = [{"test_index": 0}]
    base = {
        "task_id": "abc",
        "test_index": 0,
        "attempt_1": [[1]],
        "audit": {
            "protocol_clean": True,
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
        },
    }
    assert runner._outer_airv_view_is_verified(
        "abc", query_specs, [{**base, "training_ok_final": True}]
    )
    assert not runner._outer_airv_view_is_verified(
        "abc", query_specs, [{**base, "training_ok_final": False}]
    )
    result = subprocess.run(
        [sys.executable, str(path), "--help"], text=True, capture_output=True, check=True
    )
    assert "outer_airv" in result.stdout


def test_v40_outer_airv_reuses_slots_and_publishes_verified_views(tmp_path, monkeypatch):
    path = RUNTIME_V40 / "scripts/run_nvarc_opencode_fallback.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V40))
    spec = importlib.util.spec_from_file_location("outer_airv_v40_scheduler_test", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    def evaluate(item, challenges, args, endpoint):
        task_id, view = item["task_id"], item["view"]
        verified = (task_id == "a" and view == "identity") or (
            task_id == "b" and view == "rot90"
        )
        return [{
            "task_id": task_id,
            "test_index": 0,
            "attempt_1": [[1]] if verified else None,
            "attempt_2": None,
            "attempt_1_source": "final_code" if verified else None,
            "training_ok_final": verified,
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }]

    monkeypatch.setattr(runner, "_evaluate_progressive_view", evaluate)
    monkeypatch.setattr(runner, "publish_progress", lambda **kwargs: {"remaining_empty_slots": 0})
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[0]]}]}
    jobs = [
        {"task_id": task_id, "priority": 0, "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}]}
        for task_id in ("a", "b")
    ]
    metadata = {"resume_manifest": {"settings": {}}}
    records, _ = runner._run_outer_airv(
        args=SimpleNamespace(
            scratch_root=tmp_path,
            progressive_repair_opencode_variant=None,
            opencode_variant="xhigh",
            allow_unclean_protocol=False,
        ),
        challenges={"a": task, "b": task},
        jobs=jobs,
        endpoints=["http://one", "http://two"],
        records=[],
        nvarc_submission={},
        slot_report={},
        output_path=tmp_path / "submission.json",
        records_path=tmp_path / "records.json",
        metadata=metadata,
        stop_at=float("inf"),
    )
    assert len(metadata["outer_airv_attempts"]) == 16
    assert metadata["outer_airv_completion"]["tasks_with_verified_candidate"] == ["a", "b"]
    assert {row["task_id"] for row in records} == {"a", "b"}
    assert all(row["training_ok_final"] for row in records)


def test_v42_outer_airv_repeats_views_until_cutoff(tmp_path, monkeypatch):
    path = RUNTIME_V42 / "scripts/run_nvarc_opencode_fallback.py"
    sys.modules.pop("src.modules.nvarc_opencode_ensemble", None)
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V42))
    spec = importlib.util.spec_from_file_location("outer_airv_v42_scheduler_test", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    ensemble_path = RUNTIME_V42 / "src/modules/nvarc_opencode_ensemble.py"
    ensemble_spec = importlib.util.spec_from_file_location("outer_airv_v42_ensemble_test", ensemble_path)
    ensemble = importlib.util.module_from_spec(ensemble_spec)
    sys.modules[ensemble_spec.name] = ensemble
    ensemble_spec.loader.exec_module(ensemble)
    runner.aggregate_airv_view_records = ensemble.aggregate_airv_view_records
    completed = []

    def evaluate(item, challenges, args, endpoint):
        completed.append((item["task_id"], item["sample_index"], item["sample_key"]))
        verified = item["task_id"] == "a"
        return [{
            "task_id": item["task_id"], "test_index": 0,
            "attempt_1": [[1]] if verified else None, "attempt_2": None,
            "attempt_1_source": "final_code" if verified else None,
            "training_ok_final": verified,
            "audit": {"protocol_clean": True, "task_grouped": True,
                      "shared_solver_across_test_inputs": True},
        }]

    monkeypatch.setattr(runner, "_evaluate_progressive_view", evaluate)
    monkeypatch.setattr(runner, "publish_progress", lambda **kwargs: {"remaining_empty_slots": 2})
    monkeypatch.setattr(runner.time, "time", lambda: 0.0 if len(completed) < 20 else 2.0)
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[0]]}]}
    jobs = [{"task_id": task_id, "priority": 0,
             "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}]}
            for task_id in ("a", "b")]
    metadata = {"resume_manifest": {"settings": {}}}
    runner._run_outer_airv(
        args=SimpleNamespace(scratch_root=tmp_path,
                             progressive_repair_opencode_variant=None,
                             opencode_variant="xhigh", allow_unclean_protocol=False),
        challenges={"a": task, "b": task}, jobs=jobs,
        endpoints=["http://one", "http://two"], records=[],
        nvarc_submission={}, slot_report={},
        output_path=tmp_path / "submission.json",
        records_path=tmp_path / "records.json", metadata=metadata, stop_at=1.0,
    )
    assert len(completed) >= 20
    assert max(sample_index for _, sample_index, _ in completed) >= 8
    assert len({(task_id, sample_key) for task_id, _, sample_key in completed}) == len(completed)
    assert metadata["outer_airv_completion"]["terminal_state"] == "cutoff"


def test_v43_outer_airv_redirects_verified_capacity_to_unverified_tasks(tmp_path, monkeypatch):
    path = RUNTIME_V43 / "scripts/run_nvarc_opencode_fallback.py"
    sys.path.insert(0, str(RUNTIME_V43))
    spec = importlib.util.spec_from_file_location("outer_airv_v43_scheduler_test", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    ensemble_path = RUNTIME_V43 / "src/modules/nvarc_opencode_ensemble.py"
    ensemble_spec = importlib.util.spec_from_file_location("outer_airv_v43_ensemble_test", ensemble_path)
    ensemble = importlib.util.module_from_spec(ensemble_spec)
    sys.modules[ensemble_spec.name] = ensemble
    ensemble_spec.loader.exec_module(ensemble)
    runner.aggregate_airv_view_records = ensemble.aggregate_airv_view_records
    completed = []

    def evaluate(item, challenges, args, endpoint):
        completed.append((item["task_id"], item["sample_index"]))
        verified = item["task_id"] == "a"
        return [{"task_id": item["task_id"], "test_index": 0,
                 "attempt_1": [[1]] if verified else None,
                 "attempt_1_source": "final_code" if verified else None,
                 "training_ok_final": verified,
                 "audit": {"protocol_clean": True, "task_grouped": True,
                           "shared_solver_across_test_inputs": True}}]

    monkeypatch.setattr(runner, "_evaluate_progressive_view", evaluate)
    monkeypatch.setattr(runner, "publish_progress", lambda **kwargs: {"remaining_empty_slots": 2})
    monkeypatch.setattr(runner.time, "time", lambda: 0.0 if len(completed) < 20 else 2.0)
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[0]]}]}
    jobs = [{"task_id": task_id, "priority": 0,
             "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}]}
            for task_id in ("a", "b")]
    runner._run_outer_airv(
        args=SimpleNamespace(scratch_root=tmp_path,
                             progressive_repair_opencode_variant=None,
                             opencode_variant="xhigh", allow_unclean_protocol=False),
        challenges={"a": task, "b": task}, jobs=jobs,
        endpoints=["http://one", "http://two"], records=[],
        nvarc_submission={}, slot_report={}, output_path=tmp_path / "submission.json",
        records_path=tmp_path / "records.json",
        metadata={"resume_manifest": {"settings": {}}}, stop_at=1.0,
    )
    assert [sample for task_id, sample in completed if task_id == "a"] == [0]
    assert max(sample for task_id, sample in completed if task_id == "b") >= 8


def test_v45_joint_pseudocode_code_uses_one_reasoning_response():
    path = RUNTIME_V45 / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V45))
    spec = importlib.util.spec_from_file_location("joint_pseudocode_v45_test", path)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)

    response = (
        "PSEUDOCODE\nCopy every cell.\n\n"
        "PYTHON\n```python\ndef transform(grid):\n"
        "    return [row[:] for row in grid]\n```"
    )
    assert "pseudocode followed by" in protocol.JOINT_PSEUDOCODE_CODE_PROMPT
    assert protocol._extract_seed_python(response).startswith("def transform(grid):")

    result = subprocess.run(
        [sys.executable, str(RUNTIME_V45 / "scripts/run_nvarc_opencode_fallback.py"), "--help"],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--joint-pseudocode-code" in result.stdout

    source = path.read_text()
    joint_branch = source.split("if joint_pseudocode_code:", 1)[1].split("else:", 1)[0]
    assert "pseudocode_code_seed_stage = pseudocode_stage" in joint_branch
    assert "_direct_chat_stage" not in joint_branch


def test_v45_outer_airv_prefills_more_workers_than_tasks(tmp_path, monkeypatch):
    path = RUNTIME_V45 / "scripts/run_nvarc_opencode_fallback.py"
    sys.path.insert(0, str(RUNTIME_V45))
    spec = importlib.util.spec_from_file_location("outer_airv_v45_prefill_test", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    ensemble_path = RUNTIME_V45 / "src/modules/nvarc_opencode_ensemble.py"
    ensemble_spec = importlib.util.spec_from_file_location("outer_airv_v45_ensemble_test", ensemble_path)
    ensemble = importlib.util.module_from_spec(ensemble_spec)
    sys.modules[ensemble_spec.name] = ensemble
    ensemble_spec.loader.exec_module(ensemble)
    runner.aggregate_airv_view_records = ensemble.aggregate_airv_view_records

    started = []
    barrier = threading.Barrier(5)

    def evaluate(item, challenges, args, endpoint):
        started.append((item["task_id"], item["sample_index"]))
        barrier.wait(timeout=2)
        return [{
            "task_id": item["task_id"], "test_index": 0,
            "attempt_1": None, "attempt_2": None,
            "training_ok_final": False,
            "audit": {"protocol_clean": True, "task_grouped": True,
                      "shared_solver_across_test_inputs": True},
        }]

    monkeypatch.setattr(runner, "_evaluate_progressive_view", evaluate)
    monkeypatch.setattr(runner, "publish_progress", lambda **kwargs: {"remaining_empty_slots": 2})
    monkeypatch.setattr(runner.time, "time", lambda: 0.0 if len(started) < 5 else 2.0)
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[0]]}]}
    jobs = [{"task_id": task_id, "priority": 0,
             "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}]}
            for task_id in ("a", "b")]
    runner._run_outer_airv(
        args=SimpleNamespace(scratch_root=tmp_path,
                             progressive_repair_opencode_variant=None,
                             opencode_variant="xhigh", allow_unclean_protocol=False),
        challenges={"a": task, "b": task}, jobs=jobs,
        endpoints=[f"http://worker-{i}" for i in range(5)], records=[],
        nvarc_submission={}, slot_report={}, output_path=tmp_path / "submission.json",
        records_path=tmp_path / "records.json",
        metadata={"resume_manifest": {"settings": {}}}, stop_at=1.0,
    )
    assert len(started) == 5
    assert {task_id for task_id, _ in started} == {"a", "b"}
    assert max(sample_index for _, sample_index in started) >= 2


def test_v51_outer_airv_stops_at_per_task_sample_limit(tmp_path, monkeypatch):
    path = RUNTIME_V51 / "scripts/run_nvarc_opencode_fallback.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V51))
    spec = importlib.util.spec_from_file_location("outer_airv_v51_bounded_test", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    completed = []

    def evaluate(item, challenges, args, endpoint):
        completed.append((item["task_id"], item["sample_index"]))
        return [{
            "task_id": item["task_id"], "test_index": 0,
            "attempt_1": None, "attempt_2": None, "training_ok_final": False,
            "audit": {"protocol_clean": True, "task_grouped": True,
                      "shared_solver_across_test_inputs": True},
        }]

    monkeypatch.setattr(runner, "_evaluate_progressive_view", evaluate)
    monkeypatch.setattr(runner, "publish_progress", lambda **kwargs: {"remaining_empty_slots": 2})
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[0]]}]}
    jobs = [{"task_id": task_id, "priority": 0,
             "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}]}
            for task_id in ("a", "b")]
    metadata = {"resume_manifest": {"settings": {}}}
    runner._run_outer_airv(
        args=SimpleNamespace(scratch_root=tmp_path,
                             progressive_repair_opencode_variant=None,
                             opencode_variant="xhigh", allow_unclean_protocol=False,
                             outer_airv_max_samples_per_task=2),
        challenges={"a": task, "b": task}, jobs=jobs,
        endpoints=[f"http://worker-{i}" for i in range(5)], records=[],
        nvarc_submission={}, slot_report={}, output_path=tmp_path / "submission.json",
        records_path=tmp_path / "records.json", metadata=metadata, stop_at=float("inf"),
    )
    assert sorted(completed) == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    assert len(metadata["outer_airv_attempts"]) == 4
    assert metadata["outer_airv_completion"]["terminal_state"] == "queue_exhausted"


def test_v2_requires_writing_solver_before_analysis():
    source = (RUNTIME_V2 / "scripts/eval_opencode_precommit_reconcile_arc2.py").read_text()
    assert "Make writing solver.py your first action" in source
    assert "Do not spend the initial turn rereading files" in source


def test_v3_seeds_real_code_before_opencode_verification():
    path = RUNTIME_V3 / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V3))
    spec = importlib.util.spec_from_file_location("hybrid_protocol_v3_test", path)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)

    fenced = "explanation\n```python\ndef transform(grid):\n    return [row[:] for row in grid]\n```"
    assert protocol._extract_seed_python(fenced).startswith("def transform(grid):")
    assert protocol._extract_seed_python("def wrong(grid):\n return grid\n") == ""
    assert "Run python3 tests.py immediately" in protocol.SEEDED_PSEUDOCODE_SOLVER_PROMPT
    source = path.read_text()
    assert 'name="pseudocode_code_seed"' in source
    assert '(scratch_dir / "solver.py").write_text(seed_source)' in source


def test_v4_accepts_unclosed_code_fence_and_supplies_label_safe_geometry():
    path = RUNTIME_V4 / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V4))
    spec = importlib.util.spec_from_file_location("hybrid_protocol_v4_test", path)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)

    unclosed = "```python\ndef transform(grid):\n    return [row[:] for row in grid]\n"
    assert protocol._extract_seed_python(unclosed).startswith("def transform(grid):")

    challenges = json.loads((ROOT / "data/arc-agi-2_training_challenges.json").read_text())
    task = challenges["445eab21"]
    inventory = json.loads(protocol._visible_structural_inventory(task))
    assert inventory["train_0_input"]["colors"]["6"]["bbox_shape"] == [4, 5]
    assert inventory["train_0_input"]["colors"]["7"]["bbox_shape"] == [4, 6]
    assert inventory["test_0_input"]["colors"]["3"]["bbox_shape"] == [9, 5]
    assert inventory["test_0_input"]["colors"]["9"]["bbox_shape"] == [10, 4]
    assert "test_0_output" not in inventory


def test_v31_accepts_unclosed_fence_without_structural_inventory():
    path = RUNTIME_V31 / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V31))
    spec = importlib.util.spec_from_file_location("hybrid_protocol_v31_test", path)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)

    unclosed = "```python\ndef transform(grid):\n    return [row[:] for row in grid]\n"
    assert protocol._extract_seed_python(unclosed).startswith("def transform(grid):")
    assert not hasattr(protocol, "_visible_structural_inventory")


def test_v34_selectively_rewrites_failed_seed_with_training_only_feedback():
    path = RUNTIME_V34 / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V34))
    spec = importlib.util.spec_from_file_location("hybrid_protocol_v34_test", path)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)

    prompt = protocol.PSEUDOCODE_REASONING_CODE_REWRITE_PROMPT.format(
        pseudocode="COPY ROWS",
        draft="def transform(grid): return grid",
        feedback="training pair 0 mismatch",
    )
    assert "COPY ROWS" in prompt
    assert "training pair 0 mismatch" in prompt
    assert "Do not produce or execute outputs for the query inputs" in prompt

    source = path.read_text()
    assert 'name="pseudocode_reasoning_code_rewrite"' in source
    assert "test_inputs=[]" in source
    assert "No valid draft was recovered" in source
    assert "if pseudocode_code_seeded" in source
    assert "pseudocode_code_seeded = True" in source
    result = subprocess.run(
        [
            sys.executable,
            str(RUNTIME_V34 / "scripts/run_nvarc_opencode_fallback.py"),
            "--help",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--pseudocode-reasoning-code-rewrite" in result.stdout


def test_v35_can_route_only_the_pseudocode_stage_to_a_second_model():
    path = RUNTIME_V35 / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(RUNTIME_V35))
    spec = importlib.util.spec_from_file_location("hybrid_protocol_v35_test", path)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)

    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [{"message": {"content": "COPY"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                }
            ).encode()

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["payload"] = json.loads(request.data)
        return Response()

    args = SimpleNamespace(
        base_url="http://code-model:8000",
        model_id="qwen35-9b",
        direct_reasoning_effort="xhigh",
        stage_timeout=10,
    )
    with patch.object(protocol.urllib_request, "urlopen", fake_urlopen):
        result = protocol._direct_chat_stage(
            name="pseudocode_prepass",
            prompt="infer",
            args=args,
            thinking_budget=8,
            max_tokens=16,
            base_url="http://reasoner:8002",
            model_id="qwen38-27b",
        )

    assert seen["url"] == "http://reasoner:8002/v1/chat/completions"
    assert seen["payload"]["model"] == "qwen38-27b"
    assert result["model_result"]["model_id"] == "qwen38-27b"
    assert args.base_url == "http://code-model:8000"


def test_qwen9b_comparison_has_three_label_safe_model_routes():
    challenges = json.loads((QWEN9B_BUNDLE / "challenges.json").read_text())
    assert len(challenges) == 16
    assert all(set(query) == {"input"} for task in challenges.values() for query in task["test"])
    source = (QWEN9B_BUNDLE / "run_arm.sh").read_text()
    assert "original9b, best9b, or mixed27to9" in source
    assert "--model-id qwen35-9b" in source
    assert "--pseudocode-model-id qwen38-27b-pseudocode" in source
    assert '"$mode" == mixed27to9' in source
    assert "--prompt-only-test-inputs" in source
    assert 'int(990-(time.time()-float(sys.argv[1])))' in source


def test_holdout_launchers_accept_the_frozen_holdout_manifest_key():
    for batch in (1, 2):
        bundle = (
            ROOT
            / f"eval_out/opencode_pseudocode_opencode_v31_holdout15_batch{batch}_20260906"
        )
        split = json.loads((bundle / "split_manifest.json").read_text())
        source = (bundle / "run_pseudocode_opencode.sh").read_text()
        assert len(split["holdout_task_ids"]) == 15
        assert "split.get('holdout_task_ids')" in source
        subprocess.run(
            ["bash", "-n", str(bundle / "run_pseudocode_opencode.sh")],
            check=True,
        )
