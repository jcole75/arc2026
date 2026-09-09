from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import pytest

from scripts import acknowledge_arc_early_snapshot_remote_clock as ack


def _write(path: Path, value: object) -> bytes:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _snapshot(tmp_path: Path) -> tuple[Path, Path]:
    directory = tmp_path / "snapshots" / "snapshot-1"
    directory.mkdir(parents=True)
    submission = {"abcdef12": [{"attempt_1": [[1]], "attempt_2": []}]}
    submission_path = directory / "submission.json"
    submission_bytes = _write(submission_path, submission)
    manifest = {
        "schema_version": "opencode-early-submission-v1",
        "run_id": "run-1",
        "selection_uses_query_labels": False,
        "expected_tasks": 1,
        "expected_queries": 1,
        "submission_sha256": hashlib.sha256(submission_bytes).hexdigest(),
    }
    manifest_path = directory / "manifest.json"
    manifest_bytes = _write(manifest_path, manifest)
    receipt = {
        "schema_version": "opencode-early-submission-receipt-v1",
        "snapshot_id": "snapshot-1",
        "run_id": "run-1",
        "submission_path": str(submission_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "scoring_performed": False,
    }
    receipt_path = directory / "receipt.json"
    receipt_bytes = _write(receipt_path, receipt)
    complete = {
        "schema_version": "opencode-early-submission-complete-v1",
        "status": "complete",
        "snapshot_id": "snapshot-1",
        "submission_sha256": hashlib.sha256(submission_bytes).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
    }
    complete_path = directory / "COMPLETE.json"
    _write(complete_path, complete)
    key = tmp_path / "id_ed25519"
    key.write_text("test key placeholder\n", encoding="utf-8")
    return complete_path, key


def _clock(**overrides):
    result = {
        "ssh_host": "ubuntu@192.0.2.1",
        "host_sent_unix": 100.0,
        "host_received_unix": 100.25,
        "host_monotonic_sent": 10.0,
        "host_monotonic_received": 10.25,
        "round_trip_seconds": 0.25,
        "monotonic_elapsed_seconds": 0.25,
        "remote_ack_unix": 200.0,
        "remote_time_read_completed": True,
        "remote_writes": False,
    }
    result.update(overrides)
    return result


def test_acknowledgement_binds_complete_and_artifact_hashes_without_labels(tmp_path):
    complete, key = _snapshot(tmp_path)
    output = tmp_path / "ack.json"
    calls = []

    def reader(host, ssh_key):
        calls.append((host, ssh_key))
        return _clock()

    result = ack.acknowledge_snapshot(
        complete_path=complete, output_path=output,
        host="ubuntu@192.0.2.1", key=key, clock_reader=reader,
    )
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert calls == [("ubuntu@192.0.2.1", key)]
    assert result == {**saved, "output_path": str(output.resolve())}
    assert saved["schema_version"] == ack.SCHEMA
    assert saved["input_snapshot"]["complete_sha256"] == hashlib.sha256(
        complete.read_bytes()
    ).hexdigest()
    assert saved["remote_clock_sample"]["remote_ack_unix"] == 200.0
    assert saved["availability"]["snapshot_available_by_remote_unix"] == 200.0
    assert saved["availability"]["bound"] == "upper_bound"
    assert saved["availability"]["wallclock_offset_assumed"] is False
    assert saved["availability"]["exact_snapshot_publication_time"] is False
    assert saved["query_labels_read"] is False
    assert saved["model_requests"] == 0
    assert saved["remote_writes"] is False


@pytest.mark.parametrize("bad_artifact", ["manifest.json", "receipt.json", "submission.json"])
def test_missing_or_hash_mismatched_artifact_fails_closed(tmp_path, bad_artifact):
    complete, key = _snapshot(tmp_path)
    artifact = complete.parent / bad_artifact
    artifact.unlink()
    with pytest.raises(ack.AcknowledgementError):
        ack.acknowledge_snapshot(
            complete_path=complete, output_path=tmp_path / "ack.json",
            host="ubuntu@192.0.2.1", key=key, clock_reader=lambda *_: _clock(),
        )
    assert not (tmp_path / "ack.json").exists()


def test_hash_mismatched_artifact_fails_closed(tmp_path):
    complete, key = _snapshot(tmp_path)
    complete.parent.joinpath("submission.json").write_text(
        '{"abcdef12":[{"attempt_1":[[9]],"attempt_2":[]}]}'
        "\n",
        encoding="utf-8",
    )
    with pytest.raises(ack.AcknowledgementError, match="hash does not match"):
        ack.acknowledge_snapshot(
            complete_path=complete, output_path=tmp_path / "ack.json",
            host="ubuntu@192.0.2.1", key=key, clock_reader=lambda *_: _clock(),
        )
    assert not (tmp_path / "ack.json").exists()


def test_existing_ack_is_never_overwritten_or_remotely_queried(tmp_path):
    complete, key = _snapshot(tmp_path)
    output = tmp_path / "ack.json"
    output.write_text("original\n", encoding="utf-8")
    called = False

    def reader(*_):
        nonlocal called
        called = True
        return _clock()

    with pytest.raises(ack.AcknowledgementError, match="overwrite"):
        ack.acknowledge_snapshot(
            complete_path=complete, output_path=output,
            host="ubuntu@192.0.2.1", key=key, clock_reader=reader,
        )
    assert called is False
    assert output.read_text(encoding="utf-8") == "original\n"


@pytest.mark.parametrize(
    ("sent", "received", "mono_sent", "mono_received"),
    [(100.0, 99.0, 10.0, 11.0), (100.0, 101.0, 11.0, 10.0)],
)
def test_reversed_host_wall_or_monotonic_clock_is_rejected(
    sent, received, mono_sent, mono_received,
):
    with pytest.raises(ack.AcknowledgementError, match="backwards"):
        ack.bound_remote_ack(
            host_sent_unix=sent, host_received_unix=received,
            host_monotonic_sent=mono_sent,
            host_monotonic_received=mono_received,
            remote_unix=200.0,
        )


def test_ssh_command_is_fixed_and_quotes_the_remote_shell_command(tmp_path):
    key = tmp_path / "id_ed25519"
    key.write_text("key\n", encoding="utf-8")
    argv = ack.build_ssh_argv("ubuntu@192.0.2.1", key)
    assert argv[:2] == ["ssh", "-i"]
    assert "BatchMode=yes" in argv
    assert "IdentitiesOnly=yes" in argv
    assert "ubuntu@192.0.2.1" in argv
    assert argv[-1] == shlex.join(["python3", "-c", ack.REMOTE_TIME_CODE])
    assert argv[-1] != ack.REMOTE_TIME_CODE
    assert "sh" not in argv
    assert "solutions" not in ack.REMOTE_TIME_CODE
    assert "model" not in ack.REMOTE_TIME_CODE
    # This is the same remote-shell reconstruction performed by ssh.  It must
    # execute the fixed command as one Python -c payload and return JSON.
    local_remote_shell = subprocess.run(
        ["sh", "-c", argv[-1]], capture_output=True, text=True,
        check=True,
    )
    parsed = json.loads(local_remote_shell.stdout)
    assert set(parsed) == {"remote_unix"}
    assert isinstance(parsed["remote_unix"], (int, float))
    with pytest.raises(ack.AcknowledgementError):
        ack.build_ssh_argv("-oProxyCommand=bad", key)


def test_read_remote_clock_records_host_bounds_and_remote_timestamp(tmp_path):
    key = tmp_path / "id_ed25519"
    key.write_text("key\n", encoding="utf-8")
    seen = {}

    def runner(argv, **kwargs):
        seen["argv"] = argv
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(argv, 0, '{"remote_unix":200.5}\n', "")

    wall = iter([100.0, 100.125])
    monotonic = iter([50.0, 50.125])
    result = ack.read_remote_clock(
        "ubuntu@192.0.2.1", key, runner=runner,
        wall_clock=lambda: next(wall), monotonic_clock=lambda: next(monotonic),
    )
    assert result["remote_ack_unix"] == 200.5
    assert result["host_sent_unix"] == 100.0
    assert result["host_received_unix"] == 100.125
    assert result["round_trip_seconds"] == pytest.approx(0.125)
    assert seen["kwargs"]["check"] is True
    assert seen["kwargs"]["capture_output"] is True
    assert seen["kwargs"]["timeout"] == 20.0


def test_snapshot_mutation_during_remote_read_is_rejected(tmp_path):
    complete, key = _snapshot(tmp_path)

    def reader(*_):
        complete.parent.joinpath("manifest.json").write_text(
            complete.parent.joinpath("manifest.json").read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
        )
        return _clock()

    with pytest.raises(ack.AcknowledgementError, match="hash does not match|changed"):
        ack.acknowledge_snapshot(
            complete_path=complete, output_path=tmp_path / "ack.json",
            host="ubuntu@192.0.2.1", key=key, clock_reader=reader,
        )
    assert not (tmp_path / "ack.json").exists()
