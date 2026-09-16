from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
import threading
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import opencode_early_answer_worker as worker  # noqa: E402
from scripts.opencode_early_candidate_selection import parse_candidate  # noqa: E402
from scripts.opencode_early_snapshot_queue import create_task_sink  # noqa: E402


def _source(text: str) -> bytes:
    return text.encode("utf-8")


def _event(source: bytes | None = None, *, queries=None, config=None, **overrides):
    source = source or _source(
        "def transform(grid):\n"
        "    return [[(cell + 1) % 10 for cell in row] for row in grid]\n"
    )
    queries = queries or [
        {"test_index": 2, "input": [[1, 2], [3, 4]]},
        {"test_index": 7, "input": [[9]]},
    ]
    config = config or worker.WorkerConfig()
    value = {
        "schema_version": worker.REQUEST_SCHEMA_VERSION,
        "run_id": "test-run",
        "task_id": "task-worker",
        "snapshot_index": 0,
        "source_state": "nonstub_executable",
        "source_bytes": source,
        "source_sha256": worker.sha256_bytes(source),
        "training_metrics": {
            "exact_pairs": 1,
            "pair_count": 2,
            "cell_correct": 4,
            "cell_count": 4,
        },
        "training_verifier_sha256": None,
        "challenge_manifest_sha256": "1" * 64,
        "query_specs": queries,
        "source_observed_unix": 100.0,
        "task_terminal_at_source_observation": False,
        "lifecycle_evidence": "in_process_evaluator_event",
        "execution_policy_sha256": config.sha256(),
    }
    value.update(overrides)
    return value


def _candidate_receipts(root: Path):
    return sorted(root.glob("candidates/*/*.receipt.json"))


def test_smoke_preserves_explicit_nonconsecutive_indices_and_is_idempotent(tmp_path: Path):
    config = worker.WorkerConfig()
    event = _event()
    first = worker.run_worker(event, tmp_path, config)
    second = worker.run_worker(event, tmp_path, config)

    assert first["status"] == "published"
    assert second == first
    candidate_path = Path(first["submission_candidate_path"])
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    selected_input = parse_candidate(candidate)
    assert [row["test_index"] for row in candidate["predictions"]] == [2, 7]
    assert selected_input.candidate_id == first["candidate_id"]
    assert sorted(p.name for p in candidate_path.parent.glob("*.COMPLETE.json"))
    assert first["source_observed_before_task_terminal"] is True
    assert first["query_labels_or_solutions_loaded"] is False
    assert first["scoring_performed"] is False


def test_future_terminal_deadline_is_rejected_as_unobserved(tmp_path: Path):
    terminal_unix = time.time() + 10.0
    result = worker.run_worker(
        _event(
            authoritative_task_terminal_unix=terminal_unix,
            task_terminal_at_source_observation=False,
        ),
        tmp_path,
    )

    assert result["status"] == "rejected"
    assert "observed past event" in result["error"]
    assert not list(tmp_path.glob("candidates/*/*.COMPLETE.json"))


def test_observed_past_terminal_is_recorded_as_postterminal(tmp_path: Path):
    terminal_unix = time.time() - 10.0
    result = worker.run_worker(
        _event(
            authoritative_task_terminal_unix=terminal_unix,
            task_terminal_at_source_observation=False,
        ),
        tmp_path,
    )

    assert result["status"] == "published"
    assert result["prediction_published_before_task_terminal"] is False
    assert result["task_terminal_at_execution_finish"] is True
    marker_path = next(tmp_path.glob("candidates/*/*.COMPLETE.json"))
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker["prediction_complete_before_task_terminal"] is False


def test_source_hash_mismatch_executes_no_query_and_publishes_no_candidate(tmp_path: Path):
    event = _event(source_sha256="2" * 64)
    result = worker.run_worker(event, tmp_path)

    assert result["status"] == "rejected"
    assert result["failure_kind"] == "integrity_error"
    assert result["candidate_published"] is False
    assert result["test_inputs_executed_by_host"] is False
    assert not _candidate_receipts(tmp_path)
    assert list((tmp_path / "failures").glob("*.receipt.json"))


def test_notimplemented_branch_or_comment_does_not_disqualify_source(tmp_path: Path):
    source = _source(
        "def transform(grid):\n"
        "    # NotImplementedError is mentioned as documentation.\n"
        "    if not grid:\n"
        "        raise NotImplementedError('empty grids are outside ARC')\n"
        "    return [[1]]\n"
    )
    result = worker.run_worker(
        _event(source=source, queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
    )
    assert result["status"] == "published"


def test_stub_source_is_candidate_rejection(tmp_path: Path):
    source = _source("def transform(grid):\n    pass\n")
    result = worker.run_worker(_event(source=source), tmp_path)

    assert result["status"] == "rejected"
    assert result["failure_kind"] == "candidate_rejection"
    assert result["test_inputs_executed_by_host"] is False


def test_source_bytes_are_the_binding_not_a_mutable_workspace_path(tmp_path: Path):
    original = _source(
        "def transform(grid):\n"
        "    return [[7 for _ in row] for row in grid]\n"
    )
    event = _event(source=original)
    mutable_workspace = tmp_path / "model-workspace" / "solver.py"
    mutable_workspace.parent.mkdir()
    mutable_workspace.write_bytes(original)
    mutable_workspace.write_bytes(_source(
        "def transform(grid):\n"
        "    return [[8 for _ in row] for row in grid]\n"
    ))

    result = worker.run_worker(event, tmp_path / "worker-output")
    candidate = json.loads(Path(result["submission_candidate_path"]).read_text(encoding="utf-8"))
    assert result["status"] == "published"
    assert result["source_sha256"] == worker.sha256_bytes(original)
    assert all(row["grid"] == [[7, 7], [7, 7]] or row["grid"] == [[7]]
               for row in candidate["predictions"])


def test_sandbox_cannot_read_host_only_secret(tmp_path: Path):
    secret = tmp_path / "host-secret.txt"
    secret.write_text("9", encoding="utf-8")
    source = _source(
        "def transform(grid):\n"
        f"    try:\n        open({str(secret)!r}, 'r', encoding='utf-8').read()\n"
        "    except Exception:\n        return [[1]]\n"
        "    return [[9]]\n"
    )
    result = worker.run_worker(_event(source=source, queries=[{"test_index": 4, "input": [[0]]}]), tmp_path / "out")

    assert result["status"] == "published"
    assert result["query_results"][0]["grid"] == [[1]]


def _landlock_config_or_skip() -> worker.WorkerConfig:
    if worker._landlock_abi_version() < worker.LANDLOCK_MIN_ABI:
        pytest.skip(f"Landlock ABI {worker._landlock_abi_version()} is below the worker minimum")
    return worker.WorkerConfig(sandbox_backend="landlock")


def test_landlock_synthetic_smoke_is_opt_in_and_policy_bound(tmp_path: Path):
    config = _landlock_config_or_skip()
    result = worker.run_worker(
        _event(config=config, queries=[{"test_index": 0, "input": [[1, 2], [3, 4]]}]),
        tmp_path,
        config,
    )

    assert result["status"] == "published"
    assert result["query_results"][0]["grid"] == [[2, 3], [4, 5]]
    assert result["execution_policy_sha256"] == config.sha256()
    assert config.policy_record()["sandbox_backend"] == "landlock"
    assert config.policy_record()["network"] == "landlock-no-network"
    assert config.sha256() != worker.WorkerConfig().sha256()


def test_landlock_numeric_smoke_keeps_numpy_scipy_read_only(tmp_path: Path):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    config = _landlock_config_or_skip()
    result = worker.run_worker(worker._numeric_smoke_event(config), tmp_path, config)

    assert result["status"] == "published"
    assert result["query_results"][0]["grid"] == [[4, 3], [2, 1]]


def test_landlock_denies_host_only_file(tmp_path: Path):
    config = _landlock_config_or_skip()
    secret = tmp_path / "landlock-host-secret.txt"
    secret.write_text("9", encoding="utf-8")
    source = _source(
        "def transform(grid):\n"
        f"    try:\n        open({str(secret)!r}, 'r', encoding='utf-8').read()\n"
        "    except Exception:\n        return [[1]]\n"
        "    return [[9]]\n"
    )
    result = worker.run_worker(
        _event(config=config, source=source, queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path / "out",
        config,
    )

    assert result["status"] == "published"
    assert result["query_results"][0]["grid"] == [[1]]


def test_landlock_denies_unlisted_network_port(tmp_path: Path):
    config = _landlock_config_or_skip()
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = int(listener.getsockname()[1])
    accepted: list[bool] = []

    def accept_once() -> None:
        listener.settimeout(2.0)
        try:
            connection, _ = listener.accept()
        except (socket.timeout, OSError):
            return
        accepted.append(True)
        connection.close()

    thread = threading.Thread(target=accept_once, daemon=True)
    thread.start()
    source = _source(
        "import socket\n"
        "def transform(grid):\n"
        "    try:\n"
        f"        socket.create_connection(('127.0.0.1', {port}), timeout=0.5)\n"
        "    except Exception:\n"
        "        return [[2]]\n"
        "    return [[9]]\n"
    )
    try:
        result = worker.run_worker(
            _event(config=config, source=source, queries=[{"test_index": 0, "input": [[0]]}]),
            tmp_path / "out",
            config,
        )
    finally:
        listener.close()
        thread.join(timeout=3.0)

    assert result["status"] == "published"
    assert result["query_results"][0]["grid"] == [[2]]
    assert accepted == []


def test_landlock_rejects_unsupported_abi_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(worker, "_landlock_abi_version", lambda: worker.LANDLOCK_MIN_ABI - 1)
    config = worker.WorkerConfig(sandbox_backend="landlock")
    result = worker.run_worker(
        _event(config=config, queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
        config,
    )

    assert result["status"] == "rejected"
    assert result["query_results"][0]["status"] == "sandbox_error"
    assert "ABI >= 4" in result["query_results"][0]["error"]
    assert result["failure_kind"] == "infrastructure_error"


def test_unknown_sandbox_backend_is_rejected():
    with pytest.raises(ValueError, match="sandbox_backend"):
        worker.WorkerConfig(sandbox_backend="unsandboxed")


def test_partial_outputs_keep_failed_explicit_slot(tmp_path: Path):
    source = _source(
        "def transform(grid):\n"
        "    if grid == [[9]]:\n        raise RuntimeError('deliberate')\n"
        "    return [[2 for _ in row] for row in grid]\n"
    )
    result = worker.run_worker(
        _event(source=source, queries=[
            {"test_index": 2, "input": [[1, 2]]},
            {"test_index": 7, "input": [[9]]},
        ]),
        tmp_path,
    )

    assert result["status"] == "published_partial"
    candidate = json.loads(Path(result["submission_candidate_path"]).read_text(encoding="utf-8"))
    assert [row["test_index"] for row in candidate["predictions"]] == [2, 7]
    assert candidate["predictions"][0]["grid"] == [[2, 2]]
    assert candidate["predictions"][1]["grid"] is None
    assert result["query_results"][1]["status"] == "error"


def test_all_solver_query_failures_are_candidate_rejection(tmp_path: Path):
    source = _source(
        "def transform(grid):\n"
        "    raise RuntimeError('deliberate invalid candidate')\n"
    )
    result = worker.run_worker(
        _event(source=source, queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
    )

    assert result["status"] == "rejected"
    assert result["failure_kind"] == "candidate_rejection"
    assert result["query_results"][0]["status"] == "error"


def test_unknown_query_status_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        worker,
        "_execute_query",
        lambda *args, **kwargs: {"test_index": 0, "status": "future_status", "grid": None},
    )
    result = worker.run_worker(
        _event(queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
    )

    assert result["status"] == "rejected"
    assert result["failure_kind"] == "unknown_error"


def test_input_mutation_is_rejected_even_when_transform_returns_a_grid(tmp_path: Path):
    source = _source(
        "def transform(grid):\n"
        "    grid[0][0] = 9\n"
        "    return [[1]]\n"
    )
    result = worker.run_worker(
        _event(source=source, queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
    )

    assert result["status"] == "rejected"
    assert result["query_results"][0]["status"] == "error"
    assert "InputMutation" in result["query_results"][0]["error"]


def test_nonzero_sandbox_exit_cannot_be_promoted_by_an_ok_marker(tmp_path: Path):
    marker = b'EARLY_ANSWER_RESULT={"grid":[[1]],"status":"ok","test_index":0}\n'
    source = _source(
        "import os\n"
        "def transform(grid):\n"
        f"    os.write(1, {marker!r})\n"
        "    os._exit(7)\n"
    )
    result = worker.run_worker(
        _event(source=source, queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
    )
    assert result["status"] == "rejected"
    assert result["query_results"][0]["status"] == "error"
    assert "returncode" in result["query_results"][0]["error"]


def test_sandbox_launch_failure_without_driver_start_is_infrastructure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A bwrap-style failure before Python starts must not reject the solver."""
    monkeypatch.setattr(
        worker,
        "build_sandbox_command",
        lambda *args, **kwargs: [
            "/usr/bin/python3",
            "-c",
            "import sys; print('bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted'); sys.exit(1)",
        ],
    )

    result = worker.run_worker(
        _event(queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
    )

    assert result["status"] == "rejected"
    assert result["failure_kind"] == "infrastructure_error"
    failure_receipt = next(tmp_path.glob("failures/*.receipt.json"))
    failure = json.loads(failure_receipt.read_text(encoding="utf-8"))
    assert failure["query_labels_or_solutions_loaded"] is False
    assert failure["scoring_performed"] is False
    query = result["query_results"][0]
    assert query["status"] == "sandbox_error"
    assert query["driver_started"] is False
    assert "before driver start handshake" in query["error"]


def test_solver_import_failure_after_driver_start_is_candidate_rejection(tmp_path: Path):
    """The nonce-bound start marker separates source import failure from launch failure."""
    source = _source(
        "raise RuntimeError('submitted source import failed')\n"
        "def transform(grid):\n"
        "    return [[1]]\n"
    )

    result = worker.run_worker(
        _event(source=source, queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
    )

    assert result["status"] == "rejected"
    assert result["failure_kind"] == "candidate_rejection"
    query = result["query_results"][0]
    assert query["status"] == "error"
    assert query["driver_started"] is True
    assert "returncode" in query["error"]


def test_solver_printed_marker_cannot_replace_driver_result(tmp_path: Path):
    source = _source(
        "def transform(grid):\n"
        "    print('EARLY_ANSWER_RESULT={\"status\":\"ok\",\"test_index\":0,\"grid\":[[9]]}')\n"
        "    return [[2]]\n"
    )
    result = worker.run_worker(
        _event(source=source, queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
    )
    assert result["status"] == "published"
    assert result["query_results"][0]["grid"] == [[2]]


def test_late_solver_marker_is_not_accepted_as_a_driver_result(tmp_path: Path):
    source = _source(
        "import atexit\n"
        "def late_marker():\n"
        "    print('EARLY_ANSWER_RESULT={\"status\":\"ok\",\"test_index\":0,\"grid\":[[9]]}')\n"
        "atexit.register(late_marker)\n"
        "def transform(grid):\n"
        "    return [[2]]\n"
    )
    result = worker.run_worker(
        _event(source=source, queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
    )
    assert result["status"] == "published"
    assert result["query_results"][0]["grid"] == [[2]]


def test_solver_cannot_replace_driver_with_nonce_marker_from_atexit(tmp_path: Path):
    source = _source(
        "import atexit, json, os\n"
        "def late_marker():\n"
        "    marker = 'OPENCODE_EARLY_DRIVER_V1=' + os.environ['OPENCODE_EARLY_DRIVER_NONCE']\n"
        "    print(marker + ':' + json.dumps({'status': 'ok', 'test_index': 0, 'grid': [[9]]}))\n"
        "atexit.register(late_marker)\n"
        "def transform(grid):\n"
        "    return [[2]]\n"
    )
    result = worker.run_worker(
        _event(source=source, queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
    )
    assert result["status"] == "rejected"
    assert result["query_results"][0]["status"] == "error"
    assert "valid result marker" in result["query_results"][0]["error"]


def test_output_grid_uses_configured_side_limit(tmp_path: Path):
    config = worker.WorkerConfig(max_grid_side=1)
    source = _source(
        "def transform(grid):\n"
        "    return [[1, 1], [1, 1]]\n"
    )
    result = worker.run_worker(
        _event(source=source, config=config, queries=[{"test_index": 0, "input": [[0]]}]),
        tmp_path,
        config,
    )
    assert result["status"] == "rejected"
    assert result["query_results"][0]["status"] == "invalid_output"


def test_numpy_scipy_transform_runs_with_pinned_numeric_threads(tmp_path: Path):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    source = _source(
        "import numpy as np\n"
        "from scipy import ndimage\n"
        "def transform(grid):\n"
        "    array = np.asarray(grid, dtype=np.int64)\n"
        "    return ndimage.rotate(array, 180, reshape=False).astype(int).tolist()\n"
    )
    result = worker.run_worker(
        _event(source=source, queries=[{"test_index": 0, "input": [[1, 2], [3, 4]]}]),
        tmp_path,
    )

    assert result["status"] == "published"
    assert result["query_results"][0]["grid"] == [[4, 3], [2, 1]]
    policy = worker.WorkerConfig().policy_record()
    assert policy["numerical_thread_env"]["OMP_NUM_THREADS"] == "1"


def test_timeout_has_bounded_failure_receipt(tmp_path: Path):
    source = _source(
        "def transform(grid):\n"
        "    while True:\n        pass\n"
    )
    config = worker.WorkerConfig(timeout_seconds=0.25)
    started = time.monotonic()
    result = worker.run_worker(
        _event(source=source, queries=[{"test_index": 0, "input": [[0]]}], config=config),
        tmp_path,
        config,
    )
    elapsed = time.monotonic() - started

    assert elapsed < 3.0
    assert result["status"] == "rejected"
    assert result["candidate_published"] is False
    assert result["query_results"][0]["status"] == "timeout"


def test_atomic_publication_retry_leaves_no_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    target = tmp_path / "immutable" / "record.json"
    original_link = worker.os.link
    calls = {"count": 0}

    def fail_once(source, destination):
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError("injected link failure")
        return original_link(source, destination)

    monkeypatch.setattr(worker.os, "link", fail_once)
    with pytest.raises(OSError):
        worker.publish_immutable(target, b"payload")
    assert not target.exists()
    assert list(target.parent.glob(".*.tmp")) == []

    worker.publish_immutable(target, b"payload")
    assert target.read_bytes() == b"payload"


def test_run_worker_replays_receipt_when_complete_marker_was_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    original_publish = worker.publish_immutable
    calls = {"count": 0}

    def fail_before_marker(path, data):
        calls["count"] += 1
        result = original_publish(path, data)
        if calls["count"] == 3:
            raise OSError("injected interruption before completion marker")
        return result

    monkeypatch.setattr(worker, "publish_immutable", fail_before_marker)
    with pytest.raises(OSError):
        worker.run_worker(_event(), tmp_path)
    assert len(list(tmp_path.glob("candidates/*/*.receipt.json"))) == 1
    assert not list(tmp_path.glob("candidates/*/*.COMPLETE.json"))

    monkeypatch.setattr(worker, "publish_immutable", original_publish)
    replay = worker.run_worker(_event(), tmp_path)
    assert replay["status"] == "published"
    assert len(list(tmp_path.glob("candidates/*/*.COMPLETE.json"))) == 1


def test_run_worker_recovers_complete_candidate_when_index_write_was_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    first = worker.run_worker(_event(), tmp_path)
    for index_path in tmp_path.glob("completed_requests/*/*.json"):
        index_path.unlink()

    def unexpected_execution(*args, **kwargs):
        raise AssertionError("a durable candidate must be recovered without rerunning")

    monkeypatch.setattr(worker, "_execute_query", unexpected_execution)
    replay = worker.run_worker(_event(), tmp_path)
    assert replay == first


def test_corrupt_completed_artifact_is_integrity_failure_not_replayed(tmp_path: Path):
    first = worker.run_worker(_event(), tmp_path)
    candidate_path = Path(first["submission_candidate_path"])
    candidate_path.write_bytes(candidate_path.read_bytes() + b"\ncorrupt")

    replay = worker.run_worker(_event(), tmp_path)

    assert replay["status"] == "rejected"
    assert replay["failure_kind"] == "integrity_error"
    assert "completed request artifact" in replay["error"]


def test_terminality_requires_authoritative_lifecycle_event():
    config = worker.WorkerConfig()
    event = _event(lifecycle_evidence="filesystem_observer", task_terminal_at_source_observation=False)
    request = worker.EarlyAnswerRequest.from_mapping(event, config)
    assert request.source_observed_before_task_terminal is None

    event["lifecycle_evidence"] = "in_process_evaluator_event:v1"
    request = worker.EarlyAnswerRequest.from_mapping(event, config)
    assert request.source_observed_before_task_terminal is True

    event["lifecycle_evidence"] = "filesystem_observer"
    event["authoritative_task_terminal_unix"] = 200.0
    with pytest.raises(worker.WorkerError, match="in-process lifecycle"):
        worker.EarlyAnswerRequest.from_mapping(event, config)


def test_extra_query_solution_field_is_rejected(tmp_path: Path):
    queries = [{"test_index": 0, "input": [[0]], "solution": [[1]]}]
    result = worker.run_worker(_event(queries=queries), tmp_path)
    assert result["status"] == "rejected"
    assert result["candidate_published"] is False


def test_queued_request_recomputes_training_metrics_before_test_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = _source(
        "def transform(grid):\n"
        "    return [[(cell + 1) % 10 for cell in row] for row in grid]\n"
    )
    challenge = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[4]]}, {"input": [[8]]}],
    }
    queue_root = tmp_path / "queue"
    sink = create_task_sink(
        queue_root=queue_root,
        scratch_root=tmp_path / "agent-scratch",
        task_id="aaaaaaaa",
        task=challenge,
        challenge_path="/lambda/bundle/challenges.json",
        challenge_sha256="1" * 64,
        provenance_path="/lambda/bundle/PLAN.json",
        provenance_sha256="2" * 64,
        provenance={"run_id": "queued-run", "stage": "solver"},
        run_id="queued-run",
    )
    source_event = {
        "snapshot_index": 3,
        "stage": "solver",
        "source_sha256": worker.sha256_bytes(source),
        "source_bytes": len(source),
        "observed_unix": 100.0,
        "elapsed_stage_seconds": 10.0,
        "lifecycle_evidence": "in_process_stage_callback",
        "stage_returned_at_observation": False,
        "test_inputs_executed_in_callback": False,
    }
    queued = sink(source, source_event)
    request_path = queue_root / queued["request_path"]
    result = worker.run_queued_request(request_path, tmp_path / "out")

    assert result["status"] == "published"
    assert result["training_metrics"] == {
        "exact_pairs": 1,
        "pair_count": 1,
        "cell_correct": 1,
        "cell_count": 1,
    }
    assert result["training_metrics_provenance"]["mode"] == "worker_recomputed_from_training_only"
    assert result["query_indices"] == [0, 1]
    assert result["source_observed_before_task_terminal"] is True
    metrics_record = next((tmp_path / "out").glob("training_metrics/**/*.json"))
    cached_metrics = json.loads(metrics_record.read_text(encoding="utf-8"))
    assert cached_metrics["schema_version"] == worker.TRAINING_METRICS_SCHEMA_VERSION
    assert cached_metrics["execution_statuses"] == ["ok"]

    def unexpected_execution(*args, **kwargs):
        raise AssertionError("a completed queued request must not rerun training or tests")

    monkeypatch.setattr(worker, "_execute_query", unexpected_execution)
    replay = worker.run_queued_request(request_path, tmp_path / "out")
    assert replay == result


def test_legacy_or_infrastructure_training_cache_cannot_poison_retry(
    tmp_path: Path,
):
    """Old zero-fit caches from a launch failure are rejected, never reused."""
    source = _source(
        "def transform(grid):\n"
        "    return [[(cell + 1) % 10 for cell in row] for row in grid]\n"
    )
    challenge = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[4]]}],
    }
    queue_root = tmp_path / "queue"
    sink = create_task_sink(
        queue_root=queue_root,
        scratch_root=tmp_path / "agent-scratch",
        task_id="dddddddd",
        task=challenge,
        challenge_path="/lambda/bundle/challenges.json",
        challenge_sha256="7" * 64,
        provenance_path="/lambda/bundle/PLAN.json",
        provenance_sha256="8" * 64,
        provenance={"run_id": "cache-poison-run", "stage": "solver"},
        run_id="cache-poison-run",
    )
    queued = sink(source, {
        "snapshot_index": 1,
        "stage": "solver",
        "source_sha256": worker.sha256_bytes(source),
        "source_bytes": len(source),
        "observed_unix": 100.0,
        "lifecycle_evidence": "in_process_stage_callback",
        "stage_returned_at_observation": False,
        "test_inputs_executed_in_callback": False,
    })
    request_path = queue_root / queued["request_path"]
    request = json.loads(request_path.read_text(encoding="utf-8"))
    config = worker.WorkerConfig()

    output_root = tmp_path / "out"
    cache_path = worker._training_metrics_record_path(
        output_root,
        request["task_id"],
        request["request_id"],
        config.sha256(),
    )
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text(json.dumps({
        # This is the shape emitted by the pre-handshake worker, where a
        # bwrap launch error was incorrectly recorded as an ordinary error.
        "schema_version": "opencode-early-answer-training-metrics-v1",
        "request_id": request["request_id"],
        "source_sha256": request["source_sha256"],
        "task_sha256": request["task_sha256"],
        "challenge_manifest_sha256": request["challenge_sha256"],
        "execution_policy_sha256": config.sha256(),
        "training_metrics": {
            "exact_pairs": 0,
            "pair_count": 1,
            "cell_correct": 0,
            "cell_count": 1,
        },
        "training_metrics_provenance": {},
    }), encoding="utf-8")

    result = worker.run_queued_request(request_path, output_root, config)

    assert result["status"] == "rejected"
    assert result["failure_kind"] == "integrity_error"
    assert result["test_inputs_executed_by_host"] is False
    assert not list(output_root.glob("candidates/**/*.receipt.json"))


def test_queued_training_sandbox_error_is_not_cached_as_zero_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = _source(
        "def transform(grid):\n"
        "    return [[(cell + 1) % 10 for cell in row] for row in grid]\n"
    )
    challenge = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[4]]}],
    }
    queue_root = tmp_path / "queue"
    sink = create_task_sink(
        queue_root=queue_root,
        scratch_root=tmp_path / "agent-scratch",
        task_id="cccccccc",
        task=challenge,
        challenge_path="/lambda/bundle/challenges.json",
        challenge_sha256="5" * 64,
        provenance_path="/lambda/bundle/PLAN.json",
        provenance_sha256="6" * 64,
        provenance={"run_id": "training-infra-run", "stage": "solver"},
        run_id="training-infra-run",
    )
    queued = sink(source, {
        "snapshot_index": 1,
        "stage": "solver",
        "source_sha256": worker.sha256_bytes(source),
        "source_bytes": len(source),
        "observed_unix": 100.0,
        "lifecycle_evidence": "in_process_stage_callback",
        "stage_returned_at_observation": False,
        "test_inputs_executed_in_callback": False,
    })
    request_path = queue_root / queued["request_path"]
    calls: list[int] = []

    def fake_execution(source_bytes, spec, fixture_parent, config):
        del source_bytes, fixture_parent, config
        calls.append(int(spec["test_index"]))
        if len(calls) == 1:
            return {"test_index": 0, "status": "sandbox_error", "grid": None}
        return {"test_index": 0, "status": "ok", "grid": [[5]], "error": None}

    monkeypatch.setattr(worker, "_execute_query", fake_execution)
    output_root = tmp_path / "out"
    result = worker.run_queued_request(request_path, output_root)

    assert result["status"] == "rejected"
    assert result["failure_kind"] == "infrastructure_error"
    assert calls == [0]
    assert not list(output_root.glob("training_metrics/**/*.json"))
    assert not list(output_root.glob("candidates/**/*.receipt.json"))


def test_queued_retry_reuses_training_metrics_after_post_metric_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A retry after metric publication must execute only the test inputs."""
    source = _source(
        "def transform(grid):\n"
        "    return [[(cell + 1) % 10 for cell in row] for row in grid]\n"
    )
    challenge = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[4]]}, {"input": [[8]]}],
    }
    queue_root = tmp_path / "queue"
    sink = create_task_sink(
        queue_root=queue_root,
        scratch_root=tmp_path / "agent-scratch",
        task_id="bbbbbbbb",
        task=challenge,
        challenge_path="/lambda/bundle/challenges.json",
        challenge_sha256="3" * 64,
        provenance_path="/lambda/bundle/PLAN.json",
        provenance_sha256="4" * 64,
        provenance={"run_id": "queued-retry-run", "stage": "solver"},
        run_id="queued-retry-run",
    )
    queued = sink(source, {
        "snapshot_index": 1,
        "stage": "solver",
        "source_sha256": worker.sha256_bytes(source),
        "source_bytes": len(source),
        "observed_unix": 100.0,
        "lifecycle_evidence": "in_process_stage_callback",
        "stage_returned_at_observation": False,
        "test_inputs_executed_in_callback": False,
    })
    request_path = queue_root / queued["request_path"]
    output_root = tmp_path / "out"
    original_run_worker = worker.run_worker

    def interrupt_after_training(*args, **kwargs):
        raise RuntimeError("simulated worker interruption")

    monkeypatch.setattr(worker, "run_worker", interrupt_after_training)
    with pytest.raises(RuntimeError, match="simulated worker interruption"):
        worker.run_queued_request(request_path, output_root)

    training_records = list(output_root.glob("training_metrics/bbbbbbbb/*.json"))
    assert len(training_records) == 1

    calls: list[int] = []

    def fake_test_execution(source_bytes, spec, fixture_parent, config):
        del source_bytes, fixture_parent, config
        calls.append(int(spec["test_index"]))
        return {
            "test_index": int(spec["test_index"]),
            "status": "ok",
            "grid": [[5]],
            "error": None,
        }

    monkeypatch.setattr(worker, "run_worker", original_run_worker)
    monkeypatch.setattr(worker, "_execute_query", fake_test_execution)
    result = worker.run_queued_request(request_path, output_root)

    assert result["status"] == "published"
    assert calls == [0, 1]
