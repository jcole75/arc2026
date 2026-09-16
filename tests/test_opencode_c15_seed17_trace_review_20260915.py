import importlib.util
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_frozen_draw_reproduces_without_outcomes():
    receipt = json.loads(
        (ROOT / "docs/experiments/opencode_c15_task_allocation_seed17_trace_selection_20260915.json").read_text()
    )
    draw = receipt["outcome_independent_draw"]
    assert random.Random(draw["seed"]).sample(draw["pool"], 2) == draw["selected_task_ids"]
    assert draw["scores_or_query_labels_used"] is False
    assert draw["trace_content_used"] is False


def test_source_findings_exclude_host_results_and_declare_gaps():
    findings = json.loads(
        (ROOT / "docs/experiments/opencode_c15_task_allocation_seed17_trace_source_findings_20260915.json").read_text()
    )
    assert findings["host_scores_or_query_labels_used"] is False
    assert findings["available_unique_trajectories"] == 6
    assert len(findings["missing_arm_task_trajectories"]) == 6
    serialized = json.dumps(findings)
    assert '"top1_hits"' not in serialized
    assert '"top2_hits"' not in serialized


def test_repair_test_detection_is_before_first_mutation_only():
    module = load_module(
        "seed17_trace_analysis",
        ROOT / "scripts/analyze_opencode_c15_seed17_trace_review_20260915.py",
    )
    tools = [
        {"name": "bash", "arguments": {"command": "python3 tests.py"}},
        {"name": "write", "arguments": {"filePath": "/workspace/solver.py"}},
        {"name": "bash", "arguments": {"command": "python3 tests.py"}},
    ]
    mutation = module.first_mutation_index(tools)
    assert mutation == 1
    assert sum(module.is_tests_call(tool) for tool in tools[:mutation]) == 1
