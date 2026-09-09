import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import time as real_time

import pytest


PREPARER = Path(__file__).resolve().parents[1] / (
    "scripts/prepare_opencode_task_triage_solver_measurement_20260909.py"
)
PREPARER_SPEC = importlib.util.spec_from_file_location("triage_task_clock_preparer", PREPARER)
preparer = importlib.util.module_from_spec(PREPARER_SPEC)
assert PREPARER_SPEC.loader is not None
PREPARER_SPEC.loader.exec_module(preparer)


SYNTHETIC_FALLBACK = """\
import math
from pathlib import Path

def _evaluate_job(
):
    task_id = str(job[\"task_id\"])
    return task_id

def publish_progress(
    *, records, nvarc_submission, challenges, slot_report, output_path,
    records_path, metadata, require_clean_protocol,
):
    merged, merge_stats = merge_nvarc_with_opencode(
        nvarc_submission, records, challenges, slot_report,
        require_clean_protocol=require_clean_protocol,
    )
    payload = {\"records\": records}
    metadata[\"checkpoint_sequence\"] = int(metadata.get(\"checkpoint_sequence\", 0)) + 1
    metadata[\"last_checkpoint_unix\"] = time.time()
    metadata[\"last_checkpoint_record_count\"] = len(records)
    metadata[\"last_checkpoint_submission_sha256\"] = _canonical_sha256(merged)
    pending_path = _checkpoint_journal_path(records_path)
    journal = {\"payload\": payload}
    atomic_write_json(pending_path, journal)
    atomic_write_json(output_path, merged)
    atomic_write_json(records_path, payload)
    pending_path.unlink(missing_ok=True)
    return merge_stats
"""


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _injected_functions(tmp_path: Path):
    bundle = tmp_path / "bundle"
    source = bundle / "scripts" / "run_nvarc_opencode_fallback.py"
    source.parent.mkdir(parents=True)
    source.write_text(SYNTHETIC_FALLBACK, encoding="utf-8")
    receipt = preparer._inject_task_clock_adapter(bundle)
    assert receipt["schema"] == "opencode-task-triage-admission-publication-adapter-v1"

    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    wanted = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in {
            "_durable_telemetry_json",
            "_write_task_admission_marker",
            "publish_progress",
        }
    }
    assert set(wanted) == {
        "_durable_telemetry_json",
        "_write_task_admission_marker",
        "publish_progress",
    }
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            *wanted.values(),
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace = {
        "Any": object,
        "Path": Path,
        "json": json,
        "os": __import__("os"),
        "time": real_time,
        "_load_json": lambda path: json.loads(Path(path).read_text(encoding="utf-8")),
        "_canonical_sha256": lambda value: hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "_checkpoint_journal_path": lambda records_path: Path(records_path).with_name(
            f"{Path(records_path).name}.pending"
        ),
    }
    exec(compile(module, str(source), "exec"), namespace)
    return namespace, source


def _atomic_write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _install_publish_stubs(namespace, events):
    def merge_stub(nvarc_submission, records, challenges, slot_report, *, require_clean_protocol):
        return {"submission_value": nvarc_submission["value"]}, {"merged": True}

    def atomic_write(path, value):
        events.append(("atomic", Path(path).name))
        _atomic_write_json(Path(path), value)

    real_durable = namespace["_durable_telemetry_json"]

    def durable(path, value):
        events.append(("durable_start", Path(path).name))
        real_durable(path, value)
        events.append(("durable_done", Path(path).name))

    class FakeClock:
        values = iter((10.0, 20.0, 30.0, 40.0))

        @classmethod
        def time(cls):
            value = next(cls.values)
            events.append(("time", value))
            return value

    namespace.update(
        {
            "merge_nvarc_with_opencode": merge_stub,
            "atomic_write_json": atomic_write,
            "_durable_telemetry_json": durable,
            "time": FakeClock,
        }
    )


def test_injected_publish_snapshots_are_durable_and_immutable_across_checkpoints(tmp_path):
    namespace, _source = _injected_functions(tmp_path)
    events = []
    _install_publish_stubs(namespace, events)
    publish_progress = namespace["publish_progress"]
    output_path = tmp_path / "output" / "submission.json"
    records_path = tmp_path / "output" / "records.json"
    metadata = {
        "checkpoint_sequence": 0,
        "last_completed_task_checkpoint": {"task_id": "task-a"},
    }
    rows = [{"task_id": "task-a", "test_index": 0, "attempt_1": [[1]]}]

    publish_progress(
        records=rows,
        nvarc_submission={"value": "first"},
        challenges={"task-a": {}},
        slot_report={},
        output_path=output_path,
        records_path=records_path,
        metadata=metadata,
        require_clean_protocol=True,
    )
    first_root = tmp_path / "output" / "host_checkpoints" / "task-a-00000001"
    first_submission = first_root / "submission.json"
    first_records = first_root / "task_records.json"
    first_marker = tmp_path / "output" / "host_checkpoints" / "task-a-00000001.json"
    first_bytes = {
        path: path.read_bytes() for path in (first_submission, first_records, first_marker)
    }

    # The publication clock is the second clock read (20.0), after both
    # immutable snapshot files have completed their durable writes.
    publication_time_index = events.index(("time", 20.0))
    assert events.index(("durable_done", "submission.json")) < publication_time_index
    assert events.index(("durable_done", "task_records.json")) < publication_time_index
    marker = json.loads(first_marker.read_text(encoding="utf-8"))
    assert marker["published_unix"] == 20.0
    assert marker["timestamp_basis"].startswith("after_immutable_snapshot")

    publish_progress(
        records=rows + [{"task_id": "task-a", "test_index": 1, "attempt_1": [[2]]}],
        nvarc_submission={"value": "second"},
        challenges={"task-a": {}},
        slot_report={},
        output_path=output_path,
        records_path=records_path,
        metadata=metadata,
        require_clean_protocol=True,
    )
    second_root = tmp_path / "output" / "host_checkpoints" / "task-a-00000002"
    assert (second_root / "submission.json").is_file()
    assert {path: path.read_bytes() for path in first_bytes} == first_bytes

    with pytest.raises(RuntimeError, match="refusing telemetry overwrite"):
        namespace["_durable_telemetry_json"](first_submission, {"changed": True})


def test_injected_admission_marker_is_stable_and_refuses_indirect_overwrite(tmp_path, monkeypatch):
    namespace, _source = _injected_functions(tmp_path)
    monkeypatch.setenv("ARC_OPENCODE_SAMPLING_SEED", "20260909")
    args = SimpleNamespace(scratch_root=str(tmp_path / "scratch" / "task-a"))
    write_marker = namespace["_write_task_admission_marker"]
    write_marker(args, "task-a", "http://synthetic")
    marker_path = tmp_path / "scratch" / "host_admissions" / "task-a.json"
    first_bytes = marker_path.read_bytes()
    write_marker(args, "task-a", "http://changed")
    assert marker_path.read_bytes() == first_bytes
    marker = json.loads(first_bytes)
    assert marker["schema"] == "opencode-task-triage-admission-adapter-v1"
    assert marker["seed"] == "20260909"
