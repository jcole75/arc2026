#!/usr/bin/env python3

import os
import pathlib
import signal
import sys

import pytest


project_root_path = os.path.join(os.path.dirname(__file__), "..", "..")
if project_root_path not in sys.path:
    sys.path.insert(0, project_root_path)


from src.modules import distributed_executor as de  # noqa: E402 - repository path bootstrap
from src.modules.distributed_executor import (  # noqa: E402 - repository path bootstrap
    _single_process_cuda_visible_devices,
    _unique_train_data_disk_path,
    _use_accelerate_launcher_for_training,
)


def test_single_process_cuda_visible_devices_masks_multi_gpu_host():
    assert _single_process_cuda_visible_devices(
        num_processes=1,
        detected_gpu_count=2,
        current_visible_devices=None,
    ) == "0"


def test_single_process_cuda_visible_devices_respects_existing_mask():
    assert _single_process_cuda_visible_devices(
        num_processes=1,
        detected_gpu_count=2,
        current_visible_devices="1,0",
    ) == "1"


def test_single_process_cuda_visible_devices_noop_for_multi_process():
    assert _single_process_cuda_visible_devices(
        num_processes=2,
        detected_gpu_count=2,
        current_visible_devices="0,1",
    ) is None


def test_single_process_training_bypasses_accelerate_by_default(monkeypatch):
    monkeypatch.delenv("ARC_USE_ACCELERATE_FOR_SINGLE_PROCESS_TRAINING", raising=False)

    assert _use_accelerate_launcher_for_training(1, {}) is False


def test_single_process_training_can_opt_into_accelerate(monkeypatch):
    monkeypatch.setenv("ARC_USE_ACCELERATE_FOR_SINGLE_PROCESS_TRAINING", "1")

    assert _use_accelerate_launcher_for_training(1, {}) is True
    assert _use_accelerate_launcher_for_training(1, {"use_accelerate_for_single_process": False}) is False


def test_multi_process_training_uses_accelerate(monkeypatch):
    monkeypatch.delenv("ARC_USE_ACCELERATE_FOR_SINGLE_PROCESS_TRAINING", raising=False)

    assert _use_accelerate_launcher_for_training(2, {}) is True


def test_unique_train_data_disk_path_is_sibling_of_reload_path():
    path = _unique_train_data_disk_path("/tmp/model_fine_tuned_giotto/run_1/abc123", {})
    assert path.startswith("/tmp/model_fine_tuned_giotto/run_1/")
    assert "abc123__train_dataset_prepared__pid" in path


def test_unique_train_data_disk_path_allows_explicit_override():
    assert _unique_train_data_disk_path(
        "/tmp/model_fine_tuned_giotto/run_1/abc123",
        {"train_data_disk_path": "/tmp/custom_train_ds"},
    ) == "/tmp/custom_train_ds"


def test_persistent_lora_train_cleans_partial_dataset_without_killing_worker(monkeypatch, tmp_path):
    prepared_path = tmp_path / "prepared"

    class _ResidentWorker:
        stdin = None

        @staticmethod
        def poll():
            return None

    class _PartialDataset:
        @staticmethod
        def save_to_disk(path):
            os.makedirs(path, exist_ok=True)
            (pathlib.Path(path) / "partial.arrow").write_text("partial", encoding="utf-8")
            raise OSError("No space left on device")

    resident_worker = _ResidentWorker()
    session = de.PersistentLoraTrainingSession()
    session.process = resident_worker
    kill_calls = []

    monkeypatch.setattr(de, "torch", None)
    monkeypatch.setattr(de, "get_torch_cuda_runtime_issue", lambda: None)
    monkeypatch.setattr(de.config, "get_model_type", lambda _path: "seq2seq")
    monkeypatch.setattr(de.config, "PRESERVE_FINETUNED_MODEL", False, raising=False)
    monkeypatch.setattr(de, "_compute_subprocess_timeout", lambda **_kwargs: 300)
    monkeypatch.setattr(de, "_apply_timeout_caps", lambda timeout, *_limits: timeout)
    monkeypatch.setattr(session, "_kill", lambda: kill_calls.append("killed"))

    try:
        with pytest.raises(OSError, match="No space left on device"):
            session.train(
                "/model",
                _PartialDataset(),
                str(tmp_path / "reload"),
                {"train_data_disk_path": str(prepared_path)},
            )

        assert not prepared_path.exists()
        assert session.process is resident_worker
        assert kill_calls == []
    finally:
        session._closed = True
        session.process = None


def test_persistent_lora_train_cleans_dataset_when_argv_setup_fails_without_killing_worker(monkeypatch, tmp_path):
    prepared_path = tmp_path / "prepared"

    class _ResidentWorker:
        stdin = None

        @staticmethod
        def poll():
            return None

    class _Dataset:
        @staticmethod
        def save_to_disk(path):
            os.makedirs(path, exist_ok=True)
            (pathlib.Path(path) / "prepared.arrow").write_text("prepared", encoding="utf-8")

    resident_worker = _ResidentWorker()
    session = de.PersistentLoraTrainingSession()
    session.process = resident_worker
    kill_calls = []

    def fail_to_build_argv(*_args, **_kwargs):
        raise RuntimeError("argv setup failed")

    monkeypatch.setattr(de, "torch", None)
    monkeypatch.setattr(de, "get_torch_cuda_runtime_issue", lambda: None)
    monkeypatch.setattr(de.config, "get_model_type", lambda _path: "seq2seq")
    monkeypatch.setattr(de.config, "PRESERVE_FINETUNED_MODEL", False, raising=False)
    monkeypatch.setattr(de, "_compute_subprocess_timeout", lambda **_kwargs: 300)
    monkeypatch.setattr(de, "_apply_timeout_caps", lambda timeout, *_limits: timeout)
    monkeypatch.setattr(de, "_training_worker_argv", fail_to_build_argv)
    monkeypatch.setattr(session, "_kill", lambda: kill_calls.append("killed"))

    try:
        with pytest.raises(RuntimeError, match="argv setup failed"):
            session.train(
                "/model",
                _Dataset(),
                str(tmp_path / "reload"),
                {"train_data_disk_path": str(prepared_path)},
            )

        assert not prepared_path.exists()
        assert session.process is resident_worker
        assert kill_calls == []
    finally:
        session._closed = True
        session.process = None


def test_training_process_spawn_starts_an_owned_posix_session(monkeypatch):
    calls = []

    class _FakeProcess:
        pid = 4321

    monkeypatch.setattr(de.os, "name", "posix")
    monkeypatch.setattr(
        de.subprocess,
        "Popen",
        lambda *args, **kwargs: calls.append((args, kwargs)) or _FakeProcess(),
    )

    process, process_group_id = de._spawn_training_process(["worker"])

    assert process.pid == 4321
    assert process_group_id == 4321
    assert calls[0][1]["start_new_session"] is True


def test_training_process_group_stops_descendants_before_return(monkeypatch):
    delivered = []
    waits = []

    class _FakeProcess:
        def wait(self, timeout=None):
            waits.append(timeout)

    monkeypatch.setattr(
        de.os,
        "killpg",
        lambda process_group_id, sig: delivered.append((process_group_id, sig)),
    )
    monkeypatch.setattr(de, "_training_process_group_exists", lambda _process_group_id: False)

    de._stop_training_process_group(_FakeProcess(), 4321, grace_seconds=1.0)

    assert delivered == [(4321, signal.SIGTERM)]
    assert waits


def test_training_process_group_escalates_after_grace_period(monkeypatch):
    delivered = []
    group_checks = iter([True, False])

    class _FakeProcess:
        def wait(self, timeout=None):
            return None

    monkeypatch.setattr(
        de.os,
        "killpg",
        lambda process_group_id, sig: delivered.append((process_group_id, sig)),
    )
    monkeypatch.setattr(de, "_training_process_group_exists", lambda _process_group_id: next(group_checks))

    de._stop_training_process_group(_FakeProcess(), 4321, grace_seconds=0.0)

    assert delivered == [(4321, signal.SIGTERM), (4321, signal.SIGKILL)]


def test_training_process_group_fallback_stops_only_launcher(monkeypatch):
    events = []

    class _FakeProcess:
        def poll(self):
            return None

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout=None):
            events.append(("wait", timeout))

    monkeypatch.setattr(de.os, "name", "nt")

    de._stop_training_process_group(_FakeProcess(), None, grace_seconds=1.0)

    assert events[0] == "terminate"
    assert events[1][0] == "wait"


def test_train_distributed_gpu_kills_owned_group_on_launcher_error(monkeypatch, tmp_path):
    class _FakeCuda:
        @staticmethod
        def device_count():
            return 1

    class _FakeTorch:
        cuda = _FakeCuda()

    class _FakeDataset:
        @staticmethod
        def save_to_disk(path):
            os.makedirs(path, exist_ok=True)

    class _FakeStdout:
        closed = False

        @staticmethod
        def readline():
            return ""

        def close(self):
            self.closed = True

    class _FakeProcess:
        pid = 9876
        returncode = 7

        def __init__(self):
            self.stdout = _FakeStdout()
            self.wait_calls = []

        def wait(self, timeout=None):
            self.wait_calls.append(timeout)

    process = _FakeProcess()
    popen_calls = []
    delivered = []

    monkeypatch.setattr(de, "torch", _FakeTorch())
    monkeypatch.setattr(de, "get_torch_cuda_runtime_issue", lambda: None)
    monkeypatch.setattr(de.config, "PRESERVE_FINETUNED_MODEL", False, raising=False)
    monkeypatch.setattr(de.config, "get_model_type", lambda _path: "seq2seq")
    monkeypatch.setattr(de, "_compute_subprocess_timeout", lambda **_kwargs: 300)
    monkeypatch.setattr(de, "_apply_timeout_caps", lambda timeout, *_limits: timeout)
    monkeypatch.setattr(
        de.subprocess,
        "Popen",
        lambda *args, **kwargs: popen_calls.append((args, kwargs)) or process,
    )
    monkeypatch.setattr(
        de.os,
        "killpg",
        lambda process_group_id, sig: delivered.append((process_group_id, sig))
        if sig != 0
        else (_ for _ in ()).throw(ProcessLookupError()),
    )

    with pytest.raises(RuntimeError, match="Training failed with code 7"):
        de.train_distributed_gpu(
            "/model",
            _FakeDataset(),
            str(tmp_path / "reload"),
            {},
        )

    assert popen_calls[0][1]["start_new_session"] is True
    assert delivered == [(9876, signal.SIGTERM)]
