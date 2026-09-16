from __future__ import annotations

from pathlib import Path
import subprocess

from scripts import check_opencode_capture_sandbox_context_20260909 as checker


def test_profile_gate_fails_before_bubblewrap(monkeypatch):
    called = False

    def unexpected(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("Bubblewrap must not start under the wrong profile")

    monkeypatch.setattr(checker.worker, "build_sandbox_command", unexpected)
    result = checker.run_canary(
        profile_reader=lambda: "unconfined",
        command_builder=unexpected,
    )

    assert result["status"] == "failed"
    assert "profile mismatch" in result["error"]
    assert result["observed_apparmor_profile"] == "unconfined"
    assert called is False


def test_canary_uses_existing_isolated_builder_and_success_marker(tmp_path: Path):
    calls = {}

    def build(fixture, command, config):
        calls["fixture"] = Path(fixture)
        calls["command"] = command
        calls["config"] = config
        return ["/usr/bin/bwrap", "--unshare-net", "--", *command]

    def run(command, **kwargs):
        calls["run_command"] = command
        calls["run_kwargs"] = kwargs
        return subprocess.CompletedProcess(
            command, 0, stdout=f"{checker.CANARY_MARKER}\n", stderr=""
        )

    result = checker.run_canary(
        profile_reader=lambda: "chatgpt (unconfined)",
        command_builder=build,
        command_runner=run,
        temp_directory=lambda **_kwargs: _OneTempDirectory(tmp_path),
    )

    assert result["status"] == "passed"
    assert result["query_labels_or_solutions_loaded"] is False
    assert result["scoring_performed"] is False
    assert "--unshare-net" in calls["run_command"]
    assert calls["config"].sandbox_backend == "bubblewrap"
    assert calls["run_kwargs"]["env"]["PATH"] == "/usr/bin:/bin"


class _OneTempDirectory:
    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        return str(self.path)

    def __exit__(self, *_args):
        return False
