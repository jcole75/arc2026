"""Verify timing receipts cannot turn truncated/failed requests into speed wins."""

import ast
import importlib.util
import json
from pathlib import Path
import time
import types
import hashlib

import pytest

ROOT = Path(__file__).resolve().parents[1]


def stream_function(events):
    tree = ast.parse((ROOT / "scripts/opencode_l4_speed_benchmark.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stream_completion")

    class Response:
        def __enter__(self):
            return iter(("data: " + json.dumps(event) + "\n").encode() for event in events)

        def __exit__(self, *args):
            return False

    request = types.SimpleNamespace(Request=lambda *a, **k: k, urlopen=lambda *a, **k: Response())
    scope = {"json": json, "time": time, "hashlib": hashlib, "urllib": types.SimpleNamespace(request=request), "remaining": lambda: 500}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "benchmark", "exec"), scope)
    return scope["stream_completion"]


def test_stream_counts_final_usage_and_first_content():
    run = stream_function([
        {"choices": [{"text": ""}]},
        {"choices": [{"text": "answer", "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 8192, "completion_tokens": 256}},
    ])
    result = run(123, [1, 2])
    assert result["usage"]["completion_tokens"] == 256
    assert result["response_sha256"] == hashlib.sha256(b"answer").hexdigest()
    assert 0 <= result["ttft_seconds"] <= result["elapsed_seconds"]


@pytest.mark.parametrize("events", [
    [{"choices": [{"text": "truncated"}]}],
    [{"usage": {"completion_tokens": 10}, "choices": []}],
    [{"error": {"message": "out of memory"}}],
])
def test_truncated_or_error_response_fails(events):
    with pytest.raises(RuntimeError):
        stream_function(events)(123, [1])


def test_generated_notebook_is_bounded_and_has_no_solver_or_query_labels():
    spec = importlib.util.spec_from_file_location("l4_builder", ROOT / "scripts/create_opencode_l4_speed_benchmark_20260922.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    notebook = module.build_notebook()
    source = "".join(notebook["cells"][1]["source"])
    compile(source, "notebook", "exec")
    assert "MAX_SECONDS = 4500" in source
    assert "Serving diagnostic refuses hidden reruns" in source
    assert "BUNDLE_B64" not in source
    assert "PUBLIC_B64" not in source
    assert "arc-agi_evaluation_solutions" not in source
    assert notebook["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"
    assert source.count('"--no-compile"') == 1
    assert "def _extract_wheel_pack(pack, wheel_dir):" in source
    assert "_extract_wheel_pack(pack, wheel_dir)" in source
    assert "tar.extractall(wheel_dir)" not in source


def test_incomplete_wave_is_not_ranked_as_faster(tmp_path):
    spec = importlib.util.spec_from_file_location("l4_analyzer", ROOT / "scripts/analyze_opencode_l4_speed_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    common = {"cache_round": "cold", "wall_seconds": 1, "median_ttft_seconds": 0.2,
              "completion_tokens_per_second": 9999, "requested": 8,
              "complete_requests": 7, "requests": [{"response_sha256": "x"}] * 7}
    result = module.summarize([{"arm": {"name": "tp4_mtp2_b8192"}, "status": "request_errors",
        "cases": [{"prompt_tokens": 8192, "concurrency": 8, "rounds": [common]}]}], tmp_path)
    assert result["rows"][0]["tokens_per_second"] is None
    assert "speed_ratio_vs_baseline" not in result["rows"][0]


def test_prometheus_metrics_sum_replicas_and_labels(tmp_path):
    spec = importlib.util.spec_from_file_location("l4_metrics", ROOT / "scripts/analyze_opencode_l4_speed_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for port in (8042, 8043):
        (tmp_path / f"arm_before_{port}.prom").write_text('vllm:prefix_cache_hits_total{model_name="x"} 10\n')
        (tmp_path / f"arm_after_{port}.prom").write_text('vllm:prefix_cache_hits_total{model_name="x"} 30\n')
    assert module.metric_delta(tmp_path, "arm")["vllm:prefix_cache_hits_total"] == 40


def test_prefix_reset_requires_success_and_retries_scheduler_cleanup():
    tree = ast.parse((ROOT / "scripts/opencode_l4_speed_benchmark.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "reset_prefix_cache")
    replies = iter([{"success": False}, {"success": True}])
    scope = {"time": types.SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None),
             "api": lambda *args, **kwargs: next(replies), "remaining": lambda: 500}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "cache_reset", "exec"), scope)
    receipt = scope["reset_prefix_cache"](42)
    assert receipt["success"] is True
    assert receipt["attempts"] == 2
    with pytest.raises(RuntimeError, match="did not succeed"):
        scope["reset_prefix_cache"](42, timeout=0)
